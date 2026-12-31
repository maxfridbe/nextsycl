// gemm.cpp: the qwen4nvfp4 silo's products of the row-scaled matrices for a prompt pass (q4n.h): int8 and E4M3 rows go into the
// matrix unit as half, widened in registers, so there is no expansion of the matrix through memory; a row's one scale
// multiplies its finished sum. A thread takes up to 32 activation rows x 32 outputs (64 of its 128 registers are sums).
#include "q4n.hpp"

namespace q4n {
struct GmArgs {
    ns_q4n_seg seg[4];
    int first[5];   // the first block of 32 outputs of each matrix
    int nseg;
    const half* xa;
    int cols, t;
};

template <int FORM, int M>
Q4N_FN void gm_body(const GmArgs& a, const ns_q4n_seg& sg, int rb, int c) {
    constexpr int B = Step<FORM>::BYTES;
    const int64_t gb = group_bytes(FORM, a.cols);
    const int rows = sg.rows, c0 = 32 * c, c16 = a.cols / 16;
    const bool two = c0 + 16 < rows;   // (a last odd group of 16: read twice, written once)
    const uint8_t* w = static_cast<const uint8_t*>(sg.w) + int64_t(2 * c) * gb;
    const uint8_t* v = two ? w + gb : w;
    const half* xt = a.xa + int64_t(rb) * 4 * c16 * 128;
    V<float, 128 * M> a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < a.cols; k += 16) {
        // a tile of 16 inputs of each group
        V<half, 256> b0 = tile_at<FORM>(w + int64_t(k / 16) * (B / 4)), b1 = tile_at<FORM>(v + int64_t(k / 16) * (B / 4));
#pragma unroll
        for (int i = 0; i < M; ++i) {
            V<half, 128> x = es::block_load<half, 128>(xt + (int64_t(i) * c16 + k / 16) * 128, A64);
            V<float, 128> t = a0.template select<128, 1>(128 * i);
            a0.template select<128, 1>(128 * i) = xmx::dpas<8, 8, float, float, half, half>(t, b0, x);
            V<float, 128> u = a1.template select<128, 1>(128 * i);
            a1.template select<128, 1>(128 * i) = xmx::dpas<8, 8, float, float, half, half>(u, b1, x);
        }
    }
    V<float, 32> sc = 0.0f;
    sc.template select<16, 1>(0) = es::block_load<float, 16>(sg.s + c0, A4);
    if (two) sc.template select<16, 1>(16) = es::block_load<float, 16>(sg.s + c0 + 16, A4);
    sc = sc * post_of(FORM);
    const int n = rows - c0;
#pragma unroll
    for (int i = 0; i < M; ++i) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = rb * 32 + 8 * i + r;
            if (row >= a.t) break;
            V<float, 32> o;
            o.template select<16, 1>(0) = a0.template select<16, 1>(128 * i + 16 * r);
            o.template select<16, 1>(16) = a1.template select<16, 1>(128 * i + 16 * r);
            o = o * sc;
            float* y = sg.y + int64_t(row) * sg.ys + c0;
            if (n >= 32) {
                es::block_store<float, 32>(y, o, A4);
            } else {
                // (rows a multiple of 4)
                for (int j = 0; j < n; j += 4) es::block_store<float, 4>(y + j, V<float, 4>(o.template select<4, 1>(j)), A4);
            }
        }
    }
}

template <int FORM>
Q4N_FN void gm_rows(const GmArgs& a, const ns_q4n_seg& sg, int rb, int c) {
    const int left = a.t - rb * 32;
    if (left > 16) gm_body<FORM, 4>(a, sg, rb, c);
    else if (left > 8) gm_body<FORM, 2>(a, sg, rb, c);
    else gm_body<FORM, 1>(a, sg, rb, c);
}

// a work-group: 8 row blocks (256 rows) x 8 output blocks (256 outputs), so a core's threads load the same tiles; a small
// matrix's blocks (few threads, bound by the latency of their loads) run beside a large one's
void gm_launch(sycl::queue& q, const GmArgs a) {
    const int rbs = (a.t + 31) / 32, cb = a.first[a.nseg];
    const int gr = (rbs + 7) / 8, gc = (cb + 7) / 8;
    launch<128>(q, (size_t) gr * gc * 64, 64, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int g = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const int rb = g / gc * 8 + l / 8, c = g % gc * 8 + l % 8;
        if (rb * 32 >= a.t || c >= a.first[a.nseg]) return;
        int i = 0;
        while (i + 1 < a.nseg && c >= a.first[i + 1]) ++i;
        const ns_q4n_seg sg = a.seg[i];
        if (sg.form == Q4N_I8) gm_rows<Q4N_I8>(a, sg, rb, c - a.first[i]);
        else if (sg.form == Q4N_E4M3) gm_rows<Q4N_E4M3>(a, sg, rb, c - a.first[i]);
        else gm_rows<Q4N_F16>(a, sg, rb, c - a.first[i]);
    });
}

// a step of a group decoded as the products decode it, its 64 inputs x 16 rows written as float32
template <int FORM>
void decode_launch(sycl::queue& q, const uint8_t* w, int rows, int cols, float* out) {
    const int groups = rows / GR, steps = cols / STEP;
    launch<128>(q, (size_t) groups * steps, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int at = (int) it.get_global_id(0), g = at / steps, st = at % steps;
        Step<FORM> s;
        s.load(w + g * group_bytes(FORM, cols) + int64_t(st) * Step<FORM>::BYTES);
        for (int t = 0; t < 4; ++t) {
            V<half, 256> b = s.tile(t);
            for (int r = 0; r < GR; ++r) {
                // row r's 16 inputs: its two halves of each of the 8 pairs
                V<half, 16> v;
#pragma unroll
                for (int p = 0; p < 8; ++p) v.template select<2, 1>(2 * p) = b.template select<2, 1>(32 * p + 2 * r);
                V<float, 16> f = v;
                es::block_store<float, 16>(out + int64_t(g * GR + r) * cols + st * STEP + 16 * t, V<float, 16>(f * post_of(FORM)), A4);
            }
        }
    });
}
}  // namespace q4n

extern "C" {

int ns_q4n_decode_f32(ns_gpu* g, int form, const void* w, int64_t rows, int64_t cols, float* out) {
    NS_TRY
    using namespace q4n;
    if (!ns_q4n_supported(form, rows, cols) || rows % GR != 0) return ns_fail("ns_q4n_decode_f32: a form or shape it does not take");
    const auto* p = static_cast<const uint8_t*>(w);
    switch (form) {
        case Q4N_I8: decode_launch<Q4N_I8>(g->q, p, (int) rows, (int) cols, out); break;
        case Q4N_E4M3: decode_launch<Q4N_E4M3>(g->q, p, (int) rows, (int) cols, out); break;
        case Q4N_F16: decode_launch<Q4N_F16>(g->q, p, (int) rows, (int) cols, out); break;
        case Q4N_NVFP4: decode_launch<Q4N_NVFP4>(g->q, p, (int) rows, (int) cols, out); break;
        default: decode_launch<Q4N_Q2_0>(g->q, p, (int) rows, (int) cols, out); break;
    }
    return 0;
    NS_CATCH
}

int ns_q4n_gemm(ns_gpu* g, int nseg, const ns_q4n_seg* segs, const void* xa, int64_t cols, int64_t t) {
    NS_TRY
    using namespace q4n;
    if (nseg < 1 || nseg > 4 || t < 1) return ns_fail("ns_q4n_gemm: 1..4 matrices, some rows");
    GmArgs a{};
    a.nseg = nseg;
    a.xa = static_cast<const half*>(xa);
    a.cols = (int) cols;
    a.t = (int) t;
    for (int i = 0; i < nseg; ++i) {
        const int f = segs[i].form;
        if ((f != Q4N_I8 && f != Q4N_E4M3 && f != Q4N_F16) || !ns_q4n_supported(f, segs[i].rows, cols) || segs[i].post) return ns_fail("ns_q4n_gemm: a form or shape it does not take");
        a.seg[i] = segs[i];
        a.first[i + 1] = a.first[i] + (segs[i].rows + 31) / 32;
    }
    gm_launch(g->q, a);
    return 0;
    NS_CATCH
}

}  // extern "C"
