// mv.cpp: the museglimmernvfp4 silo's products for a few rows (decode and verify passes; mgn.h): a thread streams a group of 16 output
// rows (the array's columns) over a share of the inputs, widens the codes to half in registers and multiplies them with the
// activation rows by one DPAS a tile of 16 inputs, a systolic row an activation row. A group's inputs are split over S threads by
// the matrix's shape alone, their partial sums added through local memory in a fixed order: an activation row's result is the same
// bits whatever the number of rows in the launch. Two steps' weights are in flight at a time. SwiGLU's gate and up (ns_mgn_gu): a
// work-group takes a group of each, and writes their activation straight into the tiles the down product reads.
#include "mgn.hpp"

namespace mgn {

struct MvArgs {
    const uint8_t* w;
    const half* xa;   // MGN_TILES
    float* y;
    half* h;   // ns_mgn_gu: the activation as MGN_TILES of rows / 2 columns
    float scale;
    int cols, rows, t;
};

// acc [R][16] += the group's inputs [k, k + 64) (one step) x the rows: a tile of RC rows (M8 1), or M8 tiles of 8
template <int RC, int M8>
MGN_FN void one_step(Step& s, const half* xa, int cols, int k, V<float, 16 * RC * M8>& acc) {
    if constexpr (M8 == 1) {
        // the step's activations at once: [4 quarters][RC][16]
        constexpr int D = 32 * RC, L = D > 128 ? 128 : D;   // dwords, a load's
        V<uint32_t, D> a;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(xa + int64_t(k) * RC);
#pragma unroll
        for (int i = 0; i < D / L; ++i) {
            V<uint64_t, L / 2> x = es::block_load<uint64_t, L / 2>(reinterpret_cast<const uint64_t*>(p + i * L), A64);
            a.template select<L, 1>(i * L) = x.template bit_cast_view<uint32_t>();
        }
        V<half, 2 * D> ah = a.template bit_cast_view<half>();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            V<half, 256> b = s.tile(q);
            V<half, 16 * RC> x = ah.template select<16 * RC, 1>(16 * RC * q);
            acc = xmx::dpas<8, RC, float, float, half, half>(acc, b, x);
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            V<half, 256> b = s.tile(q);
#pragma unroll
            for (int m = 0; m < M8; ++m) {
                V<half, 128> x = es::block_load<half, 128>(xa + int64_t(m) * 8 * cols + int64_t(k + 16 * q) * 8, A64);
                V<float, 128> c = acc.template select<128, 1>(128 * m);
                acc.template select<128, 1>(128 * m) = xmx::dpas<8, 8, float, float, half, half>(c, b, x);
            }
        }
    }
}

template <int RC, int M8, int S, bool GU>
void mv_launch(sycl::queue& q, const MvArgs a) {
    constexpr int R = RC * M8, WG = GU ? 2 * S : S;
    launch<128>(q, (size_t) (a.rows / GR) * S, (size_t) WG, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        if constexpr (WG > 1) es::slm_init<WG * R * 64>();
        const int grp = (int) it.get_group(0), l = (int) it.get_local_id(0), s = l % S;
        // (GU: the work-group's first S threads the gate's group, the others the up's)
        const int g = GU && l >= S ? grp + a.rows / GR / 2 : grp;
        const uint8_t* w = a.w + g * group_bytes(a.cols);
        const int k0 = a.cols / S * s, k1 = k0 + a.cols / S;
        V<float, 16 * R> acc = 0.0f;
        Step s0, s1;
        s0.load(w + int64_t(k0 / STEP) * SB);
        for (int k = k0; k < k1; k += 2 * STEP) {
            const bool two = k + STEP < k1;
            if (two) s1.load(w + int64_t(k / STEP + 1) * SB);
            one_step<RC, M8>(s0, a.xa, a.cols, k, acc);
            if (k + 2 * STEP < k1) s0.load(w + int64_t(k / STEP + 2) * SB);
            if (two) one_step<RC, M8>(s1, a.xa, a.cols, k + STEP, acc);
        }
        const float post = a.scale * POST;
        const int c0 = g * GR;
        if constexpr (GU) {
#pragma unroll
            for (int r = 0; r < R; ++r) es::slm_block_store<float, 16>((uint32_t) ((l * R + r) * 64), V<float, 16>(acc.template select<16, 1>(16 * r)));
            es::barrier();
            // (the rows shared by the threads; a tile's 16 columns of a row are consecutive)
            half* h = a.h + int64_t(grp) * RC * 16;
            for (int r = l; r < a.t; r += WG) {
                V<float, 16> v = es::slm_block_load<float, 16>((uint32_t) (r * 64)), u = es::slm_block_load<float, 16>((uint32_t) ((S * R + r) * 64));
#pragma unroll
                for (int o = 1; o < S; ++o) {
                    v += es::slm_block_load<float, 16>((uint32_t) ((o * R + r) * 64));
                    u += es::slm_block_load<float, 16>((uint32_t) (((S + o) * R + r) * 64));
                }
                v = v * post;
                u = u * post;
                V<float, 16> e = es::exp(V<float, 16>(-v));
                V<half, 16> x = V<float, 16>(v / (1.0f + e) * u);
                V<uint32_t, 8> xd = x.template bit_cast_view<uint32_t>();
                es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(h + int64_t(r / 8) * 8 * (a.rows / 2) + (r % 8) * 16), xd, A4);
            }
        } else if constexpr (S > 1) {
#pragma unroll
            for (int r = 0; r < R; ++r) es::slm_block_store<float, 16>((uint32_t) ((s * R + r) * 64), V<float, 16>(acc.template select<16, 1>(16 * r)));
            es::barrier();
            // (the rows shared by the threads; a row's parts added in the threads' order)
            for (int r = s; r < a.t; r += S) {
                V<float, 16> v = es::slm_block_load<float, 16>((uint32_t) (r * 64));
#pragma unroll
                for (int o = 1; o < S; ++o) v += es::slm_block_load<float, 16>((uint32_t) ((o * R + r) * 64));
                es::block_store<float, 16>(a.y + int64_t(r) * a.rows + c0, V<float, 16>(v * post), A4);
            }
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (R > 1 && r >= a.t) break;
                V<float, 16> v = acc.template select<16, 1>(16 * r);
                es::block_store<float, 16>(a.y + int64_t(r) * a.rows + c0, V<float, 16>(v * post), A4);
            }
        }
    });
}

template <int S, bool GU = false>
void mv_rows(sycl::queue& q, const MvArgs& a) {
    if (a.t <= 1) mv_launch<1, 1, S, GU>(q, a);
    else if (a.t <= 2) mv_launch<2, 1, S, GU>(q, a);
    else if (a.t <= 4) mv_launch<4, 1, S, GU>(q, a);
    else if (a.t <= 8) mv_launch<8, 1, S, GU>(q, a);
    else if (a.t <= 16) mv_launch<8, 2, S, GU>(q, a);
    else if (a.t <= 24) mv_launch<8, 3, S, GU>(q, a);
    else mv_launch<8, 4, S, GU>(q, a);
}

// the threads a group's inputs are shared by, as measured best over 1..32 rows (B70; docs/ports/muse-glimmer-1.5-nvfp4.md): at one row any
// split that fills the card does, at 16 and 32 more threads a group, sharing its activations, read the weights a fifth faster
inline int split_of(int64_t rows, int64_t cols) {
    const int64_t groups = rows / GR, steps = cols / STEP;
    if (steps % 24 == 0) return 24;
    if (steps % 13 != 0) return steps % 4 == 0 ? 4 : 1;
    return groups >= 1000 && steps % 8 == 0 ? 8 : 13;
}
// (ns_mgn_gu: at most 8 - a work-group is two groups' threads)
inline int gu_split(int64_t rows, int64_t cols) {
    const int64_t groups = rows / GR, steps = cols / STEP;
    (void) groups;
    return steps % 8 == 0 ? 8 : steps % 4 == 0 ? 4 : 1;
}
}  // namespace mgn

extern "C" {

int ns_mgn_mv(ns_gpu* g, const void* w, float scale, const void* xa, float* y, int64_t cols, int64_t rows, int64_t t, int split) {
    NS_TRY
    using namespace mgn;
    if (!ns_mgn_supported(rows, cols) || t < 1 || t > MGN_FEW) return ns_fail("ns_mgn_mv: a shape it does not take (1..32 rows)");
    const int s = split > 0 ? split : split_of(rows, cols);
    if (cols / STEP % s != 0) return ns_fail("ns_mgn_mv: a split that does not divide the inputs");
    const MvArgs a{static_cast<const uint8_t*>(w), static_cast<const half*>(xa), y, nullptr, scale, (int) cols, (int) rows, (int) t};
    switch (s) {
        case 1: mv_rows<1>(g->q, a); break;
        case 2: mv_rows<2>(g->q, a); break;
        case 4: mv_rows<4>(g->q, a); break;
        case 8: mv_rows<8>(g->q, a); break;
        case 13: mv_rows<13>(g->q, a); break;
        case 16: mv_rows<16>(g->q, a); break;
        case 24: mv_rows<24>(g->q, a); break;
        default: return ns_fail("ns_mgn_mv: a split of 1, 2, 4, 8, 13, 16 or 24");
    }
    return 0;
    NS_CATCH
}

int ns_mgn_gu(ns_gpu* g, const void* w, float scale, const void* xa, void* h, int64_t cols, int64_t rows, int64_t t, int split) {
    NS_TRY
    using namespace mgn;
    if (!ns_mgn_supported(rows, cols) || rows % (2 * BLK) != 0 || t < 1 || t > MGN_FEW) return ns_fail("ns_mgn_gu: a shape it does not take (1..32 rows)");
    const MvArgs a{static_cast<const uint8_t*>(w), static_cast<const half*>(xa), nullptr, static_cast<half*>(h), scale, (int) cols, (int) rows, (int) t};
    const int s = split > 0 ? split : gu_split(rows, cols);
    if (cols / STEP % s != 0) return ns_fail("ns_mgn_gu: a split that does not divide the inputs");
    switch (s) {
        case 1: mv_rows<1, true>(g->q, a); break;
        case 2: mv_rows<2, true>(g->q, a); break;
        case 4: mv_rows<4, true>(g->q, a); break;
        case 8: mv_rows<8, true>(g->q, a); break;
        default: return ns_fail("ns_mgn_gu: a split of 1, 2, 4 or 8");
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
