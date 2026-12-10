// kda.cpp: launch fusions of GLM-5.3's decode step, each bit for bit the launches it replaces (silo.h; the kernels
// harness, `nextsycl llm kernels`, proves it on the file's real matrices):
//
// - kda_fbgb: the two IQ4_NL products ssm_f_b / ssm_g_b (a KDA layer's gate and output-gate expansions, 8,192 rows of
//   128) - two quantize launches and two mmvq launches in the shared path, one launch here. Each work-group quantizes
//   its matrix's input to q8_1 into local memory (ns_quantize_q8_1's arithmetic: 4 blocks a column) and reads its rows
//   as the shared mmvq does for a 128-value row (4 lanes a row, a block a lane, the lanes added by xor shuffles).
// - kda_inproj: a KDA layer's six input products (IQ3_S q, k, f_a, g_a, beta as mmv.cpp's float-activation kernel, Q4_K v
//   as the shared mmvq's q8_1 one) from a table in one launch: a work-group takes 4 rows of one matrix.
// - moe_guq: the routed experts' gate | up as the shared ns_moe_grouped runs it (its gu_launch with 32 lanes a row, two
//   rows a set) with the clamped SwiGLU and its q8_1 quantization in the same launch (the shared path launches
//   swiglu_q8 after): a work-group takes 32 rows of one expert, the results of its entries in local memory.
// The device code below is a copy of the shared kernels' (kernels/llm/common/mmvq.cpp) building blocks, the silo's own
// (CONTRIBUTING rule 6): the per-row order of sums is theirs, so the results are equal bit for bit.
#include "ns.h"
#include "ns_internal.hpp"
#include "ns_q8_1.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>
#include <cstdint>
#include <string>

#include "ns_gguf.h"
#include "../../common/quants.hpp"

namespace {

constexpr int WARP = 32, WARPS = 4;
constexpr int MAXE = 8;   // entries a pass of the grouped kernels at most
constexpr int T_Q4_K = 12, T_IQ4_NL = 20, T_IQ3_S = 21;
constexpr int SB = 110;   // bytes of an IQ3_S block (256 values)

// ---- shared with the shared kernels' arithmetic (mmvq.cpp: rows_wide, reduce, fill_tab, entries)
template <typename F, int NC, int L, int R>
inline void rows_wide(const typename F::Block* const* wr, int nb, const block_q8_1* const* xs, int l, const uint32_t* tab, float* acc) {
    const int g = l & 7;
    for (int kb = l >> 3; kb < nb; kb += L / 8) {
        nsq::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = nsq::wdot<F>(wr[r] + kb, g, tab);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const nsq::X x = nsq::xdot<F>(xs[j] + 8 * kb, g);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r * NC + j] += nsq::dot<F::OFF>(w[r], x);
        }
    }
}
template <int NC, int L>
inline void reduce(sycl::sub_group sg, float* acc) {
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int o = L / 2; o > 0; o >>= 1) acc[j] += sycl::permute_group_by_xor(sg, acc[j], o);
}
template <typename F>
inline void fill_tab(uint32_t* tab, const sycl::nd_item<2>& it) {
    if constexpr (F::LUT > 0) {
        for (int i = int(it.get_local_linear_id()); i < F::LUT; i += WARPS * WARP) tab[i] = F::lut(i);
        sycl::group_barrier(it.get_group());
    }
}
// a sub-group's lanes hold the 32 values of one block: ns_quantize_q8_1's arithmetic
inline void quant_block(sycl::sub_group sg, float v, int lane, block_q8_1* b) {
    float amax = sycl::fabs(v), sum = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        sum += sycl::permute_group_by_xor(sg, sum, o);
    }
    const float d = ns::q8_1_finite(amax / 127.0f);
    b->qs[lane] = ns::q8_1_quant(v, d, amax);
    if (lane == 0) b->ds = ns::q8_1_ds(d, sum);
}

// ================================================================== kda_fbgb
template <int NC>
void fbgb_launch(sycl::queue& q, const block_iq4_nl* w0, const block_iq4_nl* w1, const float* x0, const float* x1, float* y0, float* y1, int n_out, int nc) {
    constexpr int L = 4, R = WARP / L;   // lanes a row for a 128-value row (mmvq.cpp: lanes_for), 8 rows a sub-group
    constexpr int NB = 4;                // q8_1 blocks a column (128 values)
    using F = nsq::TIQ4NL;
    const int gpm = (n_out + WARPS * R - 1) / (WARPS * R);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> tab(sycl::range<1>(F::LUT), h);
        sycl::local_accessor<block_q8_1, 1> xq(sycl::range<1>(NC * NB), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(std::size_t(2 * gpm) * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const int grp = int(it.get_group(0));
            const bool second = grp >= gpm;
            const int lg = second ? grp - gpm : grp;
            const block_iq4_nl* wbase = second ? w1 : w0;
            const float* x = second ? x1 : x0;
            float* y = second ? y1 : y0;
            uint32_t* t = tab.template get_multi_ptr<sycl::access::decorated::no>().get();
            fill_tab<F>(t, it);
            const auto sg = it.get_sub_group();
            const int lane = int(it.get_local_id(1)), sgi = int(it.get_local_id(0));
            block_q8_1* xb = xq.template get_multi_ptr<sycl::access::decorated::no>().get();
            for (int b = sgi; b < nc * NB; b += WARPS) quant_block(sg, x[b * 32 + lane], lane, xb + b);
            sycl::group_barrier(it.get_group());
            const int l = lane % L;
            const int r0 = (lg * WARPS + sgi) * R;
            if (r0 >= n_out) return;
            const int row = r0 + lane / L;
            const block_iq4_nl* wr = wbase + std::size_t(sycl::min(row, n_out - 1)) * NB;
            float acc[NC] = {};
            for (int kb = l; kb < NB; kb += L) {
                const nsq::W w = F::load32(wr + kb, t);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j >= nc) break;
                    acc[j] += nsq::dot<nsq::NONE>(w, nsq::xload(xb + j * NB + kb));
                }
            }
            reduce<NC, L>(sg, acc);
            if (l == 0 && row < n_out)
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    if (j < nc) y[std::size_t(j) * n_out + row] = acc[j];
        });
    });
}

// ================================================================== kda_inproj
inline uint32_t ld16(const uint8_t* p) { return (uint32_t) p[0] | ((uint32_t) p[1] << 8); }
inline float hb2f(const uint8_t* p) { return (float) sycl::bit_cast<sycl::half>((uint16_t) ld16(p)); }
inline float sgn(uint32_t signs, int j) { return ((signs >> j) & 1u) ? -1.f : 1.f; }
// group g (8 values) of an IQ3_S block (mmv.cpp's iq3s_group)
inline void iq3s_group(const uint8_t* b, int g, float* w, const uint32_t* grid) {
    const int ib32 = g >> 2, l = g & 3;
    const uint8_t* qs = b + 2 + 8 * ib32;
    const uint32_t qh = b[66 + ib32];
    const float db = hb2f(b) * (1 + 2 * ((b[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0xf));
    const uint32_t signs = b[74 + 4 * ib32 + l];
    const uint8_t* g1 = (const uint8_t*) (grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
    const uint8_t* g2 = (const uint8_t*) (grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w[j] = db * g1[j] * sgn(signs, j);
        w[j + 4] = db * g2[j] * sgn(signs, j + 4);
    }
}
// mmv.cpp's iq3s_group_f: the float grid, the sign as a sign-bit flip (the same weights bit for bit)
inline float flip(float v, uint32_t signs, int j) { return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v) ^ (((signs >> j) & 1u) << 31)); }
inline void iq3s_group_f(const uint8_t* b, int g, float* w, const sycl::float4* gridf) {
    const int ib32 = g >> 2, l = g & 3;
    const uint8_t* qs = b + 2 + 8 * ib32;
    const uint32_t qh = b[66 + ib32];
    const float db = hb2f(b) * (1 + 2 * ((b[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0xf));
    const uint32_t signs = b[74 + 4 * ib32 + l];
    const sycl::float4 g1 = gridf[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
    const sycl::float4 g2 = gridf[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
    w[0] = flip(db * g1.x(), signs, 0);
    w[1] = flip(db * g1.y(), signs, 1);
    w[2] = flip(db * g1.z(), signs, 2);
    w[3] = flip(db * g1.w(), signs, 3);
    w[4] = flip(db * g2.x(), signs, 4);
    w[5] = flip(db * g2.y(), signs, 5);
    w[6] = flip(db * g2.z(), signs, 6);
    w[7] = flip(db * g2.w(), signs, 7);
}
// the byte grid with the sign put on as a sign-bit flip (variant 2): the same weights bit for bit
inline void iq3s_group_s(const uint8_t* b, int g, float* w, const uint32_t* grid) {
    const int ib32 = g >> 2, l = g & 3;
    const uint8_t* qs = b + 2 + 8 * ib32;
    const uint32_t qh = b[66 + ib32];
    const float db = hb2f(b) * (1 + 2 * ((b[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0xf));
    const uint32_t signs = b[74 + 4 * ib32 + l];
    const uint8_t* g1 = (const uint8_t*) (grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
    const uint8_t* g2 = (const uint8_t*) (grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w[j] = flip(db * g1[j], signs, j);
        w[j + 4] = flip(db * g2[j], signs, j + 4);
    }
}
inline sycl::float4 grid_f(uint32_t v) { return sycl::float4(float(v & 0xff), float((v >> 8) & 0xff), float((v >> 16) & 0xff), float(v >> 24)); }
// one row of an IQ3_S matrix against nc columns of float activations: mmv.cpp's mmv_iq3s with RPS 1 and KU 2 (FG: the
// float grid, `grid` then float4 entries)
template <int NC, int FG>
inline void iq3s_row(sycl::sub_group sg, const uint8_t* wrow, int64_t nb, const float* x, int64_t cols, int nc, int lane, const void* grid, float* y,
                     int64_t rows, int64_t row) {
#pragma clang fp contract(off)
    constexpr int KU = 2;
    float acc[NC] = {};
    for (int64_t k0 = 0; k0 < nb; k0 += KU) {
        float wv[KU][8];
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            const int64_t k = k0 + u < nb ? k0 + u : nb - 1;
            if constexpr (FG == 1) iq3s_group_f(wrow + k * SB, lane, wv[u], (const sycl::float4*) grid);
            else if constexpr (FG == 2) iq3s_group_s(wrow + k * SB, lane, wv[u], (const uint32_t*) grid);
            else iq3s_group(wrow + k * SB, lane, wv[u], (const uint32_t*) grid);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
#pragma unroll
            for (int u = 0; u < KU; ++u) {
                if (k0 + u >= nb) break;
                const sycl::float4* xv = reinterpret_cast<const sycl::float4*>(x + (int64_t) c * cols + (k0 + u) * 256 + lane * 8);
                const sycl::float4 a = xv[0], b = xv[1];
                float s = acc[c];
                s = sycl::fma(wv[u][0], a.x(), s);
                s = sycl::fma(wv[u][1], a.y(), s);
                s = sycl::fma(wv[u][2], a.z(), s);
                s = sycl::fma(wv[u][3], a.w(), s);
                s = sycl::fma(wv[u][4], b.x(), s);
                s = sycl::fma(wv[u][5], b.y(), s);
                s = sycl::fma(wv[u][6], b.z(), s);
                s = sycl::fma(wv[u][7], b.w(), s);
                acc[c] = s;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c >= nc) break;
        const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
        if (lane == 0) y[(int64_t) c * rows + row] = s;
    }
}
// one row of a Q4_K matrix against nc columns of q8_1 activations: the shared mmvq's row (32 lanes, 4 blocks a step)
template <int NC>
inline void q4k_row(sycl::sub_group sg, const block_q4_K* wrow, int nb, const block_q8_1* xq, int64_t cols, int nc, int lane, float* y, int64_t rows, int64_t row) {
    const int g = lane & 7;
    float acc[NC] = {};
    for (int kb = lane >> 3; kb < nb; kb += 4) {
        const nsq::W w = nsq::wdot<nsq::TQ4K>(wrow + kb, g, nullptr);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j >= nc) break;
            const nsq::X x = nsq::xdot<nsq::TQ4K>(xq + (int64_t) j * (cols / 32) + 8 * kb, g);
            acc[j] += nsq::dot<nsq::TQ4K::OFF>(w, x);
        }
    }
    reduce<NC, 32>(sg, acc);
    if (lane == 0 && row < rows)
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (j < nc) y[(int64_t) j * rows + row] = acc[j];
}

struct Ent {
    int type;
    const uint8_t* w;
    float* y;
    int64_t rows;
    int g0, g1;   // the work-groups [g0, g1) of this matrix, 4 rows each
};
struct Tab {
    Ent e[8];
    int n;
};

template <int NC, int FG>
void inproj_launch(sycl::queue& q, const Tab tab, const float* x, const block_q8_1* xq, int64_t cols, int nc, int groups) {
    const int64_t nb = cols / 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> lut(sycl::range<1>(FG == 1 ? 1 : 512), h);
        sycl::local_accessor<sycl::float4, 1> lutf(sycl::range<1>(FG == 1 ? 512 : 1), h);
        h.parallel_for(sycl::nd_range<1>(std::size_t(groups) * WARPS * WARP, WARPS * WARP), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int grp = int(it.get_group(0));
            int m = 0;
            while (m + 1 < tab.n && grp >= tab.e[m].g1) ++m;
            const Ent& e = tab.e[m];
            const auto sg = it.get_sub_group();
            const int lane = int(sg.get_local_id()[0]);
            const int64_t row = (int64_t) (grp - e.g0) * WARPS + sg.get_group_id()[0];
            if (e.type == T_IQ3_S) {
                for (int i = (int) it.get_local_linear_id(); i < 512; i += WARPS * WARP) {
                    if constexpr (FG == 1) lutf[i] = grid_f(iq3s_grid[i]);
                    else lut[i] = iq3s_grid[i];
                }
                sycl::group_barrier(it.get_group());
                const void* grid = FG == 1 ? (const void*) lutf.template get_multi_ptr<sycl::access::decorated::no>().get()
                                      : (const void*) lut.template get_multi_ptr<sycl::access::decorated::no>().get();
                if (row >= e.rows) return;
                iq3s_row<NC, FG>(sg, e.w + row * nb * SB, nb, x, cols, nc, lane, grid, e.y, e.rows, row);
            } else {
                if (row >= e.rows) return;
                q4k_row<NC>(sg, reinterpret_cast<const block_q4_K*>(e.w) + row * nb, (int) nb, xq, cols, nc, lane, e.y, e.rows, row);
            }
        });
    });
}

// ================================================================== moe_guq
inline std::size_t al256(std::size_t b) { return (b + 255) & ~std::size_t(255); }

// N entries [e0, e0 + cnt) of a group against the row's gate and up (the shared entry_chunk with its results to local memory)
template <typename F, int N, typename XF>
inline void guq_chunk(const typename F::Block* const* wr, int n_in, int e0, int cnt, int ebase, XF xf, int lane, const uint32_t* t, sycl::sub_group sg, float* gl,
                      float* ul, int rt) {
    const block_q8_1* xs[N];
#pragma unroll
    for (int k = 0; k < N; ++k) xs[k] = xf(e0 + sycl::min(k, cnt - 1));
    float acc[2 * N] = {};
    rows_wide<F, N, 32, 2>(wr, n_in / 256, xs, lane, t, acc);
    reduce<2 * N, 32>(sg, acc);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < N; ++k)
            if (k < cnt) {
                gl[(e0 + k - ebase) * 32 + rt] = acc[k];
                ul[(e0 + k - ebase) * 32 + rt] = acc[N + k];
            }
}
template <typename F, typename XF>
inline void guq_entries(const typename F::Block* const* wr, int n_in, int e0, int e1, XF xf, int lane, const uint32_t* t, sycl::sub_group sg, float* gl, float* ul, int rt) {
    int e = e0;
    for (; e + MAXE <= e1; e += MAXE) guq_chunk<F, MAXE>(wr, n_in, e, MAXE, e0, xf, lane, t, sg, gl, ul, rt);
    const int r = e1 - e;
    if (r > 4) guq_chunk<F, 8>(wr, n_in, e, r, e0, xf, lane, t, sg, gl, ul, rt);
    else if (r > 2) guq_chunk<F, 4>(wr, n_in, e, r, e0, xf, lane, t, sg, gl, ul, rt);
    else if (r == 2) guq_chunk<F, 2>(wr, n_in, e, 2, e0, xf, lane, t, sg, gl, ul, rt);
    else if (r == 1) guq_chunk<F, 1>(wr, n_in, e, 1, e0, xf, lane, t, sg, gl, ul, rt);
}

template <typename F>
void guq_launch(sycl::queue& q, const uint64_t* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, int64_t groups, const void* xq,
                int n_embd, int n_ff, float* hf, block_q8_1* hq, float limit) {
    const auto* X0 = static_cast<const block_q8_1*>(xq);
    const std::size_t gu_row = std::size_t(n_embd / 256) * sizeof(typename F::Block), up_off = std::size_t(n_ff) * gu_row;
    const int tiles = n_ff / 32;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> tab(sycl::range<1>(F::LUT > 0 ? F::LUT : 1), h);
        sycl::local_accessor<float, 1> glo(sycl::range<1>(MAXE * 32), h), ulo(sycl::range<1>(MAXE * 32), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(std::size_t(groups) * tiles * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const int wg = int(it.get_group(0));
            const int grp = wg / tiles, tile = wg % tiles;
            if (grp >= *n_groups) return;   // uniform in the work-group
            uint32_t* t = tab.template get_multi_ptr<sycl::access::decorated::no>().get();
            fill_tab<F>(t, it);
            float* gl = glo.template get_multi_ptr<sycl::access::decorated::no>().get();
            float* ul = ulo.template get_multi_ptr<sycl::access::decorated::no>().get();
            const auto sg = it.get_sub_group();
            const int lane = int(it.get_local_id(1)), sgi = int(it.get_local_id(0));
            const int e0 = grp_start[grp], e1 = grp_start[grp + 1];
            const uint8_t* gblob = reinterpret_cast<const uint8_t*>(grp_ptr[grp]);
            auto xf = [&](int e) { return X0 + std::size_t(ent_tok[e]) * (n_embd / 32); };
            for (int j = 0; j < 32 / WARPS; ++j) {
                const int rt = sgi + WARPS * j;   // the row in the tile
                const uint8_t* blob = gblob + std::size_t(tile * 32 + rt) * gu_row;
                const typename F::Block* wr[2] = {reinterpret_cast<const typename F::Block*>(blob), reinterpret_cast<const typename F::Block*>(blob + up_off)};
                guq_entries<F>(wr, n_embd, e0, e1, xf, lane, t, sg, gl, ul, rt);
            }
            sycl::group_barrier(it.get_group());
            // the entries' SwiGLU as q8_1: a sub-group a block (the lane the row in the tile)
            for (int k = sgi; k < e1 - e0; k += WARPS) {
                float g = gl[k * 32 + lane], u = ul[k * 32 + lane];
                if (limit > 0.f) { g = sycl::fmin(g, limit); u = sycl::fmin(sycl::fmax(u, -limit), limit); }
                const float v = g / (1.0f + sycl::exp(-g)) * u;
                const int e = e0 + k;
                hf[std::size_t(e) * n_ff + tile * 32 + lane] = v;
                quant_block(sg, v, lane, hq + std::size_t(e) * tiles + tile);
            }
        });
    });
}

}  // namespace

extern "C" {

int ns_llm_glm5next_kda_fbgb_supported(int type, int64_t n_in, int64_t n_out, int64_t ncols) {
    return type == T_IQ4_NL && n_in == 128 && n_out > 0 && n_out % 8 == 0 && ncols >= 1 && ncols <= 8 ? 1 : 0;
}

int ns_llm_glm5next_kda_fbgb(ns_gpu* g, const void* w_f, const void* w_g, const float* x_f, const float* x_g, float* y_f, float* y_g, int64_t n_in, int64_t n_out,
                             int64_t ncols) {
    NS_TRY
    if (!ns_llm_glm5next_kda_fbgb_supported(T_IQ4_NL, n_in, n_out, ncols)) return ns_fail("ns_llm_glm5next_kda_fbgb: shape not supported");
    const auto *a = static_cast<const block_iq4_nl*>(w_f), *b = static_cast<const block_iq4_nl*>(w_g);
    const int nc = (int) ncols, no = (int) n_out;
    if (nc == 1) fbgb_launch<1>(g->q, a, b, x_f, x_g, y_f, y_g, no, nc);
    else if (nc == 2) fbgb_launch<2>(g->q, a, b, x_f, x_g, y_f, y_g, no, nc);
    else if (nc <= 4) fbgb_launch<4>(g->q, a, b, x_f, x_g, y_f, y_g, no, nc);
    else fbgb_launch<8>(g->q, a, b, x_f, x_g, y_f, y_g, no, nc);
    return 0;
    NS_CATCH
}

int ns_llm_glm5next_kda_inproj_supported(const int* types, const int64_t* rows, int n, int64_t n_in, int64_t ncols) {
    if (n < 1 || n > 8 || n_in % 256 != 0 || ncols < 1 || ncols > 8) return 0;
    for (int i = 0; i < n; ++i)
        if ((types[i] != T_IQ3_S && types[i] != T_Q4_K) || rows[i] % 4 != 0 || rows[i] <= 0) return 0;
    return 1;
}

int ns_llm_glm5next_kda_inproj(ns_gpu* g, const ns_llm_glm5next_mat* mats, int n, const float* x, const void* x_q8_1, int64_t n_in, int64_t ncols) {
    NS_TRY
    Tab t{};
    int groups = 0;
    bool q4k = false;
    for (int i = 0; i < n; ++i) {
        if ((mats[i].type != T_IQ3_S && mats[i].type != T_Q4_K) || mats[i].rows % 4 != 0) return ns_fail("ns_llm_glm5next_kda_inproj: type or rows not supported");
        q4k |= mats[i].type == T_Q4_K;
        t.e[i] = Ent{mats[i].type, static_cast<const uint8_t*>(mats[i].w), mats[i].y, mats[i].rows, groups, groups + (int) (mats[i].rows / 4)};
        groups = t.e[i].g1;
    }
    t.n = n;
    if (n_in % 256 != 0 || ncols < 1 || ncols > 8) return ns_fail("ns_llm_glm5next_kda_inproj: n_in a multiple of 256, 1..8 columns");
    if (q4k && !x_q8_1) return ns_fail("ns_llm_glm5next_kda_inproj: a Q4_K matrix needs the q8_1 activations");
    const auto* xq = static_cast<const block_q8_1*>(x_q8_1);
    const int nc = (int) ncols;
    const int fg = ns_llm_glm5next_iq3s_fgrid(-1);
#define NS_IP(FG) { if (nc == 1) inproj_launch<1, FG>(g->q, t, x, xq, n_in, nc, groups); \
                    else if (nc == 2) inproj_launch<2, FG>(g->q, t, x, xq, n_in, nc, groups); \
                    else if (nc <= 4) inproj_launch<4, FG>(g->q, t, x, xq, n_in, nc, groups); \
                    else inproj_launch<8, FG>(g->q, t, x, xq, n_in, nc, groups); }
    if (fg == 1) NS_IP(1) else if (fg == 2) NS_IP(2) else NS_IP(0)
#undef NS_IP
    return 0;
    NS_CATCH
}

int ns_llm_glm5next_moe_guq_supported(int gu_type, int64_t n_embd, int64_t n_ff) {
    return (gu_type == T_IQ3_S || gu_type == T_Q4_K) && n_embd % 256 == 0 && n_embd / 256 * 8 >= 64 && n_ff % 32 == 0 ? 1 : 0;
}

int ns_llm_glm5next_moe_guq(ns_gpu* g, int gu_type, int64_t n_embd, int64_t n_ff, const uint64_t* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                            const int32_t* ent_tok, int64_t groups, int64_t entries, const void* x_q8_1, void* scratch, float limit) {
    NS_TRY
    if (!ns_llm_glm5next_moe_guq_supported(gu_type, n_embd, n_ff)) return ns_fail("ns_llm_glm5next_moe_guq: types not supported");
    if (groups <= 0 || entries <= 0) return 0;
    const std::size_t f = al256(std::size_t(entries) * std::size_t(n_ff) * sizeof(float));
    auto* base = static_cast<uint8_t*>(scratch);
    auto* hf = reinterpret_cast<float*>(base + 2 * f);
    auto* hq = reinterpret_cast<block_q8_1*>(base + 3 * f);
    if (gu_type == T_IQ3_S) guq_launch<nsq::TIQ3S>(g->q, grp_ptr, grp_start, n_groups, ent_tok, groups, x_q8_1, (int) n_embd, (int) n_ff, hf, hq, limit);
    else guq_launch<nsq::TQ4K>(g->q, grp_ptr, grp_start, n_groups, ent_tok, groups, x_q8_1, (int) n_embd, (int) n_ff, hf, hq, limit);
    return 0;
    NS_CATCH
}

}  // extern "C"
