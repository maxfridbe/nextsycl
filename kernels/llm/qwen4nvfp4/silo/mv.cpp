// mv.cpp: the qwen4nvfp4 silo's products for a few rows (decode and verify passes; q4n.h): a thread streams a group of 16
// output rows (the array's columns) over a share of the inputs, widens the codes to half in registers and multiplies them
// with the activation rows by one DPAS a tile of 16 inputs, a systolic row an activation row. A group's inputs are split over
// S threads by the row length alone, their partial sums added through local memory in a fixed order: an activation row's
// result is the same bits whatever the number of rows in the launch. Two steps' weights are in flight at a time.
#include "q4n.hpp"

namespace q4n {

struct MvArgs {
    ns_q4n_seg seg[4];
    int first[5];   // the first group of each matrix in the launch
    int nseg;
    const float* x;      // up to 8 rows
    int64_t xs;
    const half* xa;      // more: as row tiles (ns_q4n_rowtiles)
    int cols;
    int t;
};

// the threads a group's inputs are split over: about 16 KB of 8-bit codes each
inline int split_of(int64_t cols) { return cols >= 8192 ? 8 : cols >= 4096 ? 4 : cols >= 2048 ? 2 : 1; }

// acc [R][16] += the group's inputs [k, k + 64) (one step) x the rows: M8 1, RC rows of x widened here; else 8 M8 rows of the
// row tiles xa (a row's halves are the same either way, and so are its sums)
template <int FORM, int RC, int M8>
Q4N_FN void one_step(Step<FORM>& s, const float* x, int64_t xs, const half* xa, int c16, int k, V<float, 16 * RC * M8>& acc) {
    if constexpr (M8 == 1) {
        V<half, 64 * RC> xh;
#pragma unroll
        for (int r = 0; r < RC; ++r) {
            V<float, 64> f = es::block_load<float, 64>(x + r * xs + k, A4);
            xh.template select<64, 1>(64 * r) = V<half, 64>(f);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            V<half, 256> b = s.tile(q);
            V<half, 16 * RC> a;
#pragma unroll
            for (int r = 0; r < RC; ++r) a.template select<16, 1>(16 * r) = xh.template select<16, 1>(64 * r + 16 * q);
            acc = xmx::dpas<8, RC, float, float, half, half>(acc, b, a);
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            V<half, 256> b = s.tile(q);
#pragma unroll
            for (int m = 0; m < M8; ++m) {
                V<half, 128> a = es::block_load<half, 128>(xa + (int64_t(m) * c16 + k / 16 + q) * 128, A64);
                V<float, 128> c = acc.template select<128, 1>(128 * m);
                acc.template select<128, 1>(128 * m) = xmx::dpas<8, 8, float, float, half, half>(c, b, a);
            }
        }
    }
}

template <int FORM, int RC, int M8>
Q4N_FN void stream(const uint8_t* w, const float* x, int64_t xs, const half* xa, int c16, int k0, int k1, V<float, 16 * RC * M8>& acc) {
    constexpr int B = Step<FORM>::BYTES;
    if constexpr (FORM == Q4N_F16) {
        // (2 KB a step: one at a time; a few rows only)
        for (int k = k0; k < k1; k += STEP) {
            Step<FORM> s;
            s.load(w + int64_t(k / STEP) * B);
            one_step<FORM, RC, M8>(s, x, xs, xa, c16, k, acc);
        }
    } else {
        Step<FORM> s0, s1;
        s0.load(w + int64_t(k0 / STEP) * B);
        for (int k = k0; k < k1; k += 2 * STEP) {
            const bool two = k + STEP < k1;
            if (two) s1.load(w + int64_t(k / STEP + 1) * B);
            one_step<FORM, RC, M8>(s0, x, xs, xa, c16, k, acc);
            if (k + 2 * STEP < k1) s0.load(w + int64_t(k / STEP + 2) * B);
            if (two) one_step<FORM, RC, M8>(s1, x, xs, xa, c16, k + STEP, acc);
        }
    }
}

// the results of a group: row r of acc x the form's power of two x the rows' scales, the activation, written
template <int R>
Q4N_FN void finish(const ns_q4n_seg& sg, int r0, int t, V<float, 16 * R>& acc) {
    V<float, 16> sc = es::block_load<float, 16>(sg.s + r0, A4);
    const float p = post_of(sg.form);
    const int n = sg.rows - r0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (R > 1 && r >= t) break;
        V<float, 16> v = acc.template select<16, 1>(16 * r);
        v = v * p;
        v = v * sc;
        if (sg.post) v = v * 0.25f;
        if (sg.post == 1) v = v * sigmoid_v<16>(v);
        float* y = sg.y + r * sg.ys + r0;
        if (n >= 16) {
            es::block_store<float, 16>(y, v, A4);
        } else {
            // (rows a multiple of 4: ns_q4n_supported)
            if (n > 0) es::block_store<float, 4>(y, V<float, 4>(v.template select<4, 1>(0)), A4);
            if (n > 4) es::block_store<float, 4>(y + 4, V<float, 4>(v.template select<4, 1>(4)), A4);
            if (n > 8) es::block_store<float, 4>(y + 8, V<float, 4>(v.template select<4, 1>(8)), A4);
        }
    }
}

template <int RC, int M8, int S>
void mv_launch(sycl::queue& q, const MvArgs a) {
    constexpr int R = RC * M8;
    launch<128>(q, (size_t) a.first[a.nseg] * S, (size_t) S, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        if constexpr (S > 1) es::slm_init<S * R * 64>();
        const int g = (int) it.get_group(0), s = (int) it.get_local_id(0);
        int i = 0;
        while (i + 1 < a.nseg && g >= a.first[i + 1]) ++i;
        const ns_q4n_seg sg = a.seg[i];
        const int gr = g - a.first[i];
        const uint8_t* w = static_cast<const uint8_t*>(sg.w) + gr * group_bytes(sg.form, a.cols);
        const int k0 = a.cols / S * s, k1 = k0 + a.cols / S;
        V<float, 16 * R> acc = 0.0f;
        if (sg.form == Q4N_I8) stream<Q4N_I8, RC, M8>(w, a.x, a.xs, a.xa, a.cols / 16, k0, k1, acc);
        else if (sg.form == Q4N_E4M3) stream<Q4N_E4M3, RC, M8>(w, a.x, a.xs, a.xa, a.cols / 16, k0, k1, acc);
        else stream<Q4N_F16, RC, M8>(w, a.x, a.xs, a.xa, a.cols / 16, k0, k1, acc);
        if constexpr (S > 1) {
#pragma unroll
            for (int m = 0; m < M8; ++m) es::slm_block_store<float, 16 * RC>((uint32_t) ((s * M8 + m) * RC * 64), V<float, 16 * RC>(acc.template select<16 * RC, 1>(16 * RC * m)));
            es::barrier();
            if (s != 0) return;
#pragma unroll
            for (int o = 1; o < S; ++o)
#pragma unroll
                for (int m = 0; m < M8; ++m) {
                    V<float, 16 * RC> p = es::slm_block_load<float, 16 * RC>((uint32_t) ((o * M8 + m) * RC * 64));
                    acc.template select<16 * RC, 1>(16 * RC * m) += p;
                }
        }
        finish<R>(sg, gr * GR, a.t, acc);
    });
}

template <int S>
void mv_rows(sycl::queue& q, const MvArgs& a) {
    switch (a.t) {
        case 1: mv_launch<1, 1, S>(q, a); return;
        case 2: mv_launch<2, 1, S>(q, a); return;
        case 3: mv_launch<3, 1, S>(q, a); return;
        case 4: mv_launch<4, 1, S>(q, a); return;
        case 5: mv_launch<5, 1, S>(q, a); return;
        case 6: mv_launch<6, 1, S>(q, a); return;
        case 7: mv_launch<7, 1, S>(q, a); return;
        case 8: mv_launch<8, 1, S>(q, a); return;
        default: break;
    }
    if (a.t <= 16) mv_launch<8, 2, S>(q, a);
    else if (a.t <= 24) mv_launch<8, 3, S>(q, a);
    else mv_launch<8, 4, S>(q, a);
}

struct UpArgs {
    const uint8_t* up;
    const float* s;
    const float* lo;
    const half* la;   // more than 8 rows: lo as row tiles
    const float* xn;
    float* mixed;
    int R, N, t;
};

// a work-group 16 output values, a thread a stream: the stream's 16 gate rows, their sigmoid x the normed stream
template <int RC, int M8>
void upmix_launch(sycl::queue& q, const UpArgs a) {
    constexpr int R = RC * M8;
    launch<128>(q, (size_t) (a.N / GR) * 4, 4, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        es::slm_init<4 * R * 64>();
        const int c0 = (int) it.get_group(0) * GR, s = (int) it.get_local_id(0);
        const int r0 = s * a.N + c0;
        V<float, 16 * R> acc = 0.0f;
        stream<Q4N_E4M3, RC, M8>(a.up + r0 / GR * group_bytes(Q4N_E4M3, a.R), a.lo, a.R, a.la, a.R / 16, 0, a.R, acc);
        V<float, 16> sc = es::block_load<float, 16>(a.s + r0, A4);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (R > 1 && r >= a.t) break;
            V<float, 16> v = acc.template select<16, 1>(16 * r);
            v = v * post_of(Q4N_E4M3);
            v = v * sc;
            V<float, 16> xv = es::block_load<float, 16>(a.xn + (int64_t) (r * 4 + s) * a.N + c0, A4);
            es::slm_block_store<float, 16>((uint32_t) ((s * R + r) * 64), V<float, 16>(xv * sigmoid_v<16>(v)));
        }
        es::barrier();
        // (the rows shared by the four threads)
        for (int r = s; r < a.t; r += 4) {
            V<float, 16> v = es::slm_block_load<float, 16>((uint32_t) (r * 64));
#pragma unroll
            for (int o = 1; o < 4; ++o) v += es::slm_block_load<float, 16>((uint32_t) ((o * R + r) * 64));
            v = v * 0.25f;
            es::block_store<float, 16>(a.mixed + (int64_t) r * a.N + c0, v, A4);
        }
    });
}
}  // namespace q4n

extern "C" {

int ns_q4n_mv(ns_gpu* g, int nseg, const ns_q4n_seg* segs, const float* x, int64_t xs, const void* xa, int64_t cols, int64_t t) {
    NS_TRY
    using namespace q4n;
    if (nseg < 1 || nseg > 4 || t < 1 || t > Q4N_FEW) return ns_fail("ns_q4n_mv: 1..4 matrices, 1..32 rows");
    if (t > 8 && !xa) return ns_fail("ns_q4n_mv: more than 8 rows go in as row tiles");
    MvArgs a{};
    a.nseg = nseg;
    a.x = x;
    a.xs = xs;
    a.xa = static_cast<const half*>(xa);
    a.cols = (int) cols;
    a.t = (int) t;
    for (int i = 0; i < nseg; ++i) {
        const int f = segs[i].form;
        if ((f != Q4N_I8 && f != Q4N_E4M3 && f != Q4N_F16) || !ns_q4n_supported(f, segs[i].rows, cols)) return ns_fail("ns_q4n_mv: a form or shape it does not take");
        a.seg[i] = segs[i];
        a.first[i + 1] = a.first[i] + (segs[i].rows + GR - 1) / GR;
    }
    switch (split_of(cols)) {
        case 8: mv_rows<8>(g->q, a); break;
        case 4: mv_rows<4>(g->q, a); break;
        case 2: mv_rows<2>(g->q, a); break;
        default: mv_rows<1>(g->q, a); break;
    }
    return 0;
    NS_CATCH
}

int ns_q4n_hc_upmix(ns_gpu* g, const void* up, const float* s, const float* lo, const void* la, const float* xn, float* mixed, int64_t R, int64_t N, int64_t t) {
    NS_TRY
    using namespace q4n;
    if (t < 1 || t > Q4N_FEW || N % GR != 0 || !ns_q4n_supported(Q4N_E4M3, 4 * N, R)) return ns_fail("ns_q4n_hc_upmix: a shape it does not take");
    if (t > 8 && !la) return ns_fail("ns_q4n_hc_upmix: more than 8 rows go in as row tiles");
    const UpArgs a{static_cast<const uint8_t*>(up), s, lo, static_cast<const half*>(la), xn, mixed, (int) R, (int) N, (int) t};
    switch (t) {
        case 1: upmix_launch<1, 1>(g->q, a); break;
        case 2: upmix_launch<2, 1>(g->q, a); break;
        case 3: upmix_launch<3, 1>(g->q, a); break;
        case 4: upmix_launch<4, 1>(g->q, a); break;
        case 5: upmix_launch<5, 1>(g->q, a); break;
        case 6: upmix_launch<6, 1>(g->q, a); break;
        case 7: upmix_launch<7, 1>(g->q, a); break;
        case 8: upmix_launch<8, 1>(g->q, a); break;
        default:
            if (t <= 16) upmix_launch<8, 2>(g->q, a);
            else if (t <= 24) upmix_launch<8, 3>(g->q, a);
            else upmix_launch<8, 4>(g->q, a);
            break;
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
