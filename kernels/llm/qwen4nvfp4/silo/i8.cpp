// i8.cpp: the qwen4nvfp4 silo's other form of a prompt's int8-row products: the activations quantized to int8 (a scale every
// I8_BLOCK inputs of a row), so the matrix unit takes twice the inputs a step and reads the stored codes as they are but for
// their order. Coarser than gemm.cpp's half activations; off unless asked for (q4n.h: ns_q4n_gemm_i8).
#include "q4n.hpp"

namespace q4n {
constexpr int I8_BLOCK = 256;

struct QzArgs {
    const float* x;
    int8_t* xa;
    float* sx;
    int64_t xs;
    int t, cols;
};
// a thread: 8 rows of a block of inputs, their scales and their row tiles [cols / 32][8][32]
void qz_launch(sycl::queue& q, const QzArgs a) {
    const int nt = (a.t + 7) / 8, nb = a.cols / I8_BLOCK;
    launch<128>(q, (size_t) nt * nb, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int at = (int) it.get_global_id(0), r8 = at / nb, b = at % nb;
        V<int8_t, 8 * I8_BLOCK> o = (int8_t) 0;
        V<float, 8> sc = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const int row = r8 * 8 + r;
            if (row >= a.t) break;
            V<float, I8_BLOCK> v;
#pragma unroll
            for (int i = 0; i < I8_BLOCK / 128; ++i) v.template select<128, 1>(128 * i) = es::block_load<float, 128>(a.x + int64_t(row) * a.xs + b * I8_BLOCK + 128 * i, A4);
            V<float, I8_BLOCK> m = es::abs(v);
            const float mx = es::hmax<float>(m);
            const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
            V<float, I8_BLOCK> k = es::rnde<float>(V<float, I8_BLOCK>(v * up));
            V<int16_t, I8_BLOCK> w = V<int32_t, I8_BLOCK>(k);
            o.template select<I8_BLOCK, 1>(I8_BLOCK * r) = V<int8_t, I8_BLOCK>(w);
            sc[r] = mx * (1.0f / 127.0f);
        }
#pragma unroll
        for (int c = 0; c < I8_BLOCK / 32; ++c) {
            V<int8_t, 256> y;
#pragma unroll
            for (int r = 0; r < 8; ++r) y.template select<32, 1>(32 * r) = o.template select<32, 1>(I8_BLOCK * r + 32 * c);
            V<uint64_t, 32> y8 = y.template bit_cast_view<uint64_t>();
            es::block_store<uint64_t, 32>(reinterpret_cast<uint64_t*>(a.xa + (int64_t(r8) * (a.cols / 32) + b * (I8_BLOCK / 32) + c) * 256), y8, A64);
        }
        es::block_store<float, 8>(a.sx + (int64_t(r8) * nb + b) * 8, sc, A4);
    });
}

struct G8Args {
    ns_q4n_seg seg[4];
    int first[5];
    int nseg;
    const int8_t* xa;
    const float* sx;
    int cols, t;
};
// two tiles of 16 inputs as the int8 operand: input fours of 16 rows from two pairs' bytes
Q4N_FN V<int8_t, 512> tile8_at(const uint8_t* p) {
    V<uint64_t, 64> c = es::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), A64);
    V<uint16_t, 256> w = c.template bit_cast_view<uint16_t>(), o;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        o.template select<16, 2>(32 * d) = w.template select<16, 1>(32 * d);
        o.template select<16, 2>(32 * d + 1) = w.template select<16, 1>(32 * d + 16);
    }
    V<int8_t, 512> b = o.template bit_cast_view<int8_t>();
    return b;
}

// 8 M rows x 32 outputs, the sums turned to float32 and scaled a block of inputs at a time
template <int M>
Q4N_FN void g8_body(const G8Args& a, const ns_q4n_seg& sg, int r8, int c) {
    const int64_t gb = group_bytes(Q4N_I8, a.cols);
    const int rows = sg.rows, c0 = 32 * c, c32 = a.cols / 32, nb = a.cols / I8_BLOCK;
    const bool two = c0 + 16 < rows;
    const uint8_t* w = static_cast<const uint8_t*>(sg.w) + int64_t(2 * c) * gb;
    const uint8_t* v = two ? w + gb : w;
    const int8_t* xt = a.xa + int64_t(r8) * c32 * 256;
    V<float, 256 * M> f = 0.0f;
    for (int b = 0; b < nb; ++b) {
        V<int32_t, 256 * M> s = 0;
        for (int k = b * (I8_BLOCK / 32); k < (b + 1) * (I8_BLOCK / 32); ++k) {
            V<int8_t, 512> b0 = tile8_at(w + int64_t(k) * 512), b1 = tile8_at(v + int64_t(k) * 512);
#pragma unroll
            for (int i = 0; i < M; ++i) {
                V<uint64_t, 32> xq = es::block_load<uint64_t, 32>(reinterpret_cast<const uint64_t*>(xt + (int64_t(i) * c32 + k) * 256), A64);
                V<int8_t, 256> x = xq.template bit_cast_view<int8_t>();
                V<int32_t, 128> t = s.template select<128, 1>(256 * i), u = s.template select<128, 1>(256 * i + 128);
                s.template select<128, 1>(256 * i) = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(t, b0, x);
                s.template select<128, 1>(256 * i + 128) = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(u, b1, x);
            }
        }
#pragma unroll
        for (int i = 0; i < M; ++i) {
            V<float, 8> sc = es::block_load<float, 8>(a.sx + (int64_t(r8 + i) * nb + b) * 8, A4);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float k = sc[r];
                V<float, 16> p = V<int32_t, 16>(s.template select<16, 1>(256 * i + 16 * r)), q = V<int32_t, 16>(s.template select<16, 1>(256 * i + 128 + 16 * r));
                f.template select<16, 1>(256 * i + 16 * r) += p * k;
                f.template select<16, 1>(256 * i + 128 + 16 * r) += q * k;
            }
        }
    }
    V<float, 32> sc = 0.0f;
    sc.template select<16, 1>(0) = es::block_load<float, 16>(sg.s + c0, A4);
    if (two) sc.template select<16, 1>(16) = es::block_load<float, 16>(sg.s + c0 + 16, A4);
    const int n = rows - c0;
#pragma unroll
    for (int i = 0; i < M; ++i) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = (r8 + i) * 8 + r;
            if (row >= a.t) break;
            V<float, 32> o;
            o.template select<16, 1>(0) = f.template select<16, 1>(256 * i + 16 * r);
            o.template select<16, 1>(16) = f.template select<16, 1>(256 * i + 128 + 16 * r);
            o = o * sc;
            float* y = sg.y + int64_t(row) * sg.ys + c0;
            if (n >= 32) {
                es::block_store<float, 32>(y, o, A4);
            } else {
                for (int j = 0; j < n; j += 4) es::block_store<float, 4>(y + j, V<float, 4>(o.template select<4, 1>(j)), A4);
            }
        }
    }
}

// a work-group: 16 row blocks (256 rows) x 4 output blocks (128 outputs)
void g8_launch(sycl::queue& q, const G8Args a) {
    constexpr int M = 2, RB = 16, CB = 4;
    const int nr = (a.t + 8 * M - 1) / (8 * M), nc = a.first[a.nseg];
    const int gr = (nr + RB - 1) / RB, gc = (nc + CB - 1) / CB;
    launch<128>(q, (size_t) gr * gc * RB * CB, RB * CB, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int g = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const int rb = g / gc * RB + l / CB, c = g % gc * CB + l % CB;
        if (rb >= nr || c >= nc) return;
        int i = 0;
        while (i + 1 < a.nseg && c >= a.first[i + 1]) ++i;
        const ns_q4n_seg sg = a.seg[i];
        if (a.t - rb * 8 * M > 8) g8_body<2>(a, sg, rb * M, c - a.first[i]);
        else g8_body<1>(a, sg, rb * M, c - a.first[i]);
    });
}
}  // namespace q4n

extern "C" {

int ns_q4n_rowtiles_i8(ns_gpu* g, const float* x, int64_t xs, int64_t t, int64_t cols, void* xa, float* sx) {
    NS_TRY
    using namespace q4n;
    if (t < 1 || cols % I8_BLOCK != 0) return ns_fail("ns_q4n_rowtiles_i8: rows of a multiple of 256");
    qz_launch(g->q, QzArgs{x, static_cast<int8_t*>(xa), sx, xs, (int) t, (int) cols});
    return 0;
    NS_CATCH
}

int ns_q4n_gemm_i8(ns_gpu* g, int nseg, const ns_q4n_seg* segs, const void* xa, const float* sx, int64_t cols, int64_t t) {
    NS_TRY
    using namespace q4n;
    if (nseg < 1 || nseg > 4 || t < 1 || cols % I8_BLOCK != 0) return ns_fail("ns_q4n_gemm_i8: 1..4 matrices, some rows of a multiple of 256");
    G8Args a{};
    a.nseg = nseg;
    a.xa = static_cast<const int8_t*>(xa);
    a.sx = sx;
    a.cols = (int) cols;
    a.t = (int) t;
    for (int i = 0; i < nseg; ++i) {
        if (segs[i].form != Q4N_I8 || !ns_q4n_supported(Q4N_I8, segs[i].rows, cols) || segs[i].post) return ns_fail("ns_q4n_gemm_i8: int8 rows only");
        a.seg[i] = segs[i];
        a.first[i + 1] = a.first[i] + (segs[i].rows + 31) / 32;
    }
    g8_launch(g->q, a);
    return 0;
    NS_CATCH
}

}  // extern "C"
