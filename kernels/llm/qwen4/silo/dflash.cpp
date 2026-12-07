// dflash.cpp: the qwen4 silo's kernels for the DFlash2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2, NS_Q4_DFLASH): its
// context taps (the mean of the target's hyper-connection streams after a layer), the grouped dynamic two-tap convolution
// over a block's rows, the K / V ring of its sliding window, the block's attention over the ring and its own rows, the head's
// top 16 a row and the candidate selector's left-to-right walk (a rank-256 bilinear score between the previous pick and each
// candidate added to its logit). Written for this engine from the model's description; only the drafts depend on them (the
// verify pass decides every token).
#include "ns.h"
#include "ns_internal.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>
#include <limits>

namespace q4s_df {
using half = sycl::half;
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
constexpr int HD = 128;     // head dim
constexpr int SGZ = 32;
constexpr int NSG = 8;      // sub-groups a work-group of the attention
constexpr int TOPK = 16;
constexpr int TCH = 64;     // chunks a row's top 16 is found in first
constexpr int RANK = 256;

// one value of a Q8_0 row (blocks of 32: half d, 32 int8)
inline float q8row_at(const uint8_t* row, int i) {
    const uint8_t* b = row + (size_t) (i >> 5) * 34;
    const half d = sycl::bit_cast<half>((uint16_t) (b[0] | (b[1] << 8)));
    return (float) d * (float) (int8_t) b[2 + (i & 31)];
}
inline bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }
}  // namespace q4s_df

extern "C" {

// taps [T][ntap][N] at slot `slot`: the mean of R [T][S][N]'s S streams
int ns_q4s_df_tap(ns_gpu* g, const float* R, int64_t T, int64_t S, int64_t N, float* taps, int64_t ntap, int64_t slot) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0], r = i / N, c = i % N;
        float s = 0.0f;
        for (int64_t k = 0; k < S; ++k) s += R[(r * S + k) * N + c];
        taps[(r * ntap + slot) * N + c] = s / (float) S;
    });
    return 0;
    NS_CATCH
}

// the grouped dynamic two-tap convolution over the rows of a block: acc[b][c] = sum_o (base[o][c] + dyn[b][o][c / group]) x[b - o][c]
// (row b - o past the block's first: none); h null: out = acc; else h += acc (the finish convolution with its residual)
int ns_q4s_df_conv(ns_gpu* g, const float* x, const float* dyn, int64_t dyn_stride, const float* base, float* h, float* out, int64_t rows, int64_t H, int64_t group) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * H)), [=](sycl::id<1> id) {
        const int64_t i = id[0], b = i / H, c = i % H, groups = H / group;
        float acc = 0.0f;
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * H + c] + dyn[b * dyn_stride + o * groups + c / group];
            acc = sycl::fma(k, x[(b - o) * H + c], acc);
        }
        if (h) h[i] += acc;
        else out[i] = acc;
    });
    return 0;
    NS_CATCH
}

// out = silu(gate) x up, n values
int ns_q4s_df_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const float a = gate[id[0]];
        out[id[0]] = a / (1.0f + sycl::exp(-a)) * up[id[0]];
    });
    return 0;
    NS_CATCH
}

// the ring of the drafter's window: K (normed, rotated) and V rows [T][Hkv][128] of positions pos0 + r into slot (pos0 + r) % slots
// of kring / vring [Hkv][slots][128]
int ns_q4s_df_ring(ns_gpu* g, const float* k, const float* v, int64_t T, int64_t Hkv, int64_t pos0, float* kring, float* vring, int64_t slots) {
    NS_TRY
    using namespace q4s_df;
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * Hkv * HD)), [=](sycl::id<1> id) {
        const int64_t i = id[0], d = i % HD, h = (i / HD) % Hkv, r = i / (HD * Hkv);
        const int64_t slot = (pos0 + r) % slots;
        kring[(h * slots + slot) * HD + d] = k[i];
        vring[(h * slots + slot) * HD + d] = v[i];
    });
    return 0;
    NS_CATCH
}

// the block's attention: query rows [R][Hq][128] at positions s + row; keys: the ring's positions p in [max(0, s - window + 1), s)
// with p > s + row - window, then the block's own R rows kblk / vblk [R][Hkv][128] (causal: those up to the row's); out
// [R][Hq][128]. A work-group a (row, query head), NSG sub-groups a key at a time each, merged at the end
int ns_q4s_df_attn(ns_gpu* g, const float* q, const float* kring, const float* vring, int64_t slots, const float* kblk, const float* vblk, int64_t R, int64_t Hq,
                   int64_t Hkv, int64_t s, int64_t window, int causal, float* out) {
    NS_TRY
    using namespace q4s_df;
    if (R <= 0) return 0;
    constexpr int DL = HD / SGZ;
    const int64_t gq = Hq / Hkv;
    const int64_t lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    g->q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(NSG), hd);
        sycl::local_accessor<float, 1> sl(sycl::range<1>(NSG), hd);
        sycl::local_accessor<float, 1> sacc(sycl::range<1>(NSG * HD), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) (R * Hq) * (NSG * SGZ), NSG * SGZ), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int64_t gi = it.get_group(0), hq = gi % Hq, row = gi / Hq, hk = hq / gq;
            const float scale = 1.0f / sycl::sqrt((float) HD);
            float qv[DL];
            for (int e = 0; e < DL; ++e) qv[e] = q[(row * Hq + hq) * HD + lane * DL + e] * scale;
            float m = NEG_INF, l = 0.0f, acc[DL];
            for (int e = 0; e < DL; ++e) acc[e] = 0.0f;
            const int64_t first = sycl::max<int64_t>(lo, s + row - window + 1);
            const int64_t nctx = s - first > 0 ? s - first : 0;
            const int64_t nblk = causal ? row + 1 : R;
            for (int64_t idx = sgi; idx < nctx + nblk; idx += NSG) {
                const float *kr, *vr;
                if (idx < nctx) {
                    const int64_t slot = (first + idx) % slots;
                    kr = kring + (hk * slots + slot) * HD;
                    vr = vring + (hk * slots + slot) * HD;
                } else {
                    const int64_t j = idx - nctx;
                    kr = kblk + (j * Hkv + hk) * HD;
                    vr = vblk + (j * Hkv + hk) * HD;
                }
                float d = 0.0f;
                for (int e = 0; e < DL; ++e) d += qv[e] * kr[lane * DL + e];
                d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                const float mn = sycl::fmax(m, d);
                const float a = sycl::exp(m - mn), p = sycl::exp(d - mn);
                l = l * a + p;
                for (int e = 0; e < DL; ++e) acc[e] = acc[e] * a + p * vr[lane * DL + e];
                m = mn;
            }
            if (lane == 0) { sm[sgi] = m; sl[sgi] = l; }
            for (int e = 0; e < DL; ++e) sacc[sgi * HD + lane * DL + e] = acc[e];
            sycl::group_barrier(it.get_group());
            for (int o = (int) it.get_local_linear_id(); o < HD; o += NSG * SGZ) {
                float M = NEG_INF;
                for (int k = 0; k < NSG; ++k) M = sycl::fmax(M, sm[k]);
                float L = 0.0f, A = 0.0f;
                for (int k = 0; k < NSG; ++k) {
                    const float f = sm[k] == NEG_INF ? 0.0f : sycl::exp(sm[k] - M);
                    L += f * sl[k];
                    A += f * sacc[k * HD + o];
                }
                out[(row * Hq + hq) * HD + o] = L > 0.0f ? A / L : 0.0f;
            }
        });
    });
    return 0;
    NS_CATCH
}

// the top 16 of each of `rows` logit rows of n (largest first, ties to the lower index): val / tok [rows][16] (tok an index
// into the row). scratch: rows x 64 x 16 x 8 bytes
int ns_q4s_df_topk(ns_gpu* g, const float* logits, int64_t n, int64_t rows, void* scratch, float* val, int32_t* tok) {
    NS_TRY
    using namespace q4s_df;
    if (rows <= 0) return 0;
    float* cv = static_cast<float*>(scratch);
    int32_t* ci = reinterpret_cast<int32_t*>(cv + rows * TCH * TOPK);
    const int64_t cs = (n + TCH - 1) / TCH;
    constexpr int WG = 256;
    // a work-group a (row, chunk): 16 rounds of the chunk's best not yet taken, the chunk in local memory
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> vals(sycl::range<1>((size_t) cs), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (rows * TCH) * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0), row = gi / TCH, ch = gi % TCH;
            const int lid = (int) it.get_local_id(0);
            const int64_t c0 = ch * cs, c1 = sycl::min<int64_t>(c0 + cs, n);
            for (int64_t i = lid; i < cs; i += WG) vals[i] = c0 + i < c1 ? logits[row * n + c0 + i] : NEG_INF;
            sycl::group_barrier(it.get_group());
            for (int k = 0; k < TOPK; ++k) {
                float bv = NEG_INF;
                int bi = 0x7fffffff;
                for (int64_t i = lid; i < cs; i += WG)
                    if (better(vals[i], (int) i, bv, bi)) { bv = vals[i]; bi = (int) i; }
                const float mv = sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<float>());
                const int mi = sycl::reduce_over_group(it.get_group(), bv == mv ? bi : 0x7fffffff, sycl::minimum<int>());
                if (lid == 0) {
                    const size_t o = (size_t) (row * TCH + ch) * TOPK + k;
                    cv[o] = mv;
                    ci[o] = (mv == NEG_INF || mi == 0x7fffffff) ? -1 : (int32_t) (c0 + mi);
                    if (mi != 0x7fffffff) vals[mi] = NEG_INF;
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
    // the 64 x 16 candidates of a row merged
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(TCH * TOPK), h);
        sycl::local_accessor<int32_t, 1> si(sycl::range<1>(TCH * TOPK), h);
        h.parallel_for(sycl::nd_range<1>((size_t) rows * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t row = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            for (int i = lid; i < TCH * TOPK; i += WG) { sv[i] = cv[row * TCH * TOPK + i]; si[i] = ci[row * TCH * TOPK + i]; }
            sycl::group_barrier(it.get_group());
            for (int k = 0; k < TOPK; ++k) {
                float bv = NEG_INF;
                int bi = 0x7fffffff, bp = -1;
                for (int i = lid; i < TCH * TOPK; i += WG)
                    if (si[i] >= 0 && better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
                const float mv = sycl::reduce_over_group(it.get_group(), bp >= 0 ? bv : NEG_INF, sycl::maximum<float>());
                const int mi = sycl::reduce_over_group(it.get_group(), (bp >= 0 && bv == mv) ? bi : 0x7fffffff, sycl::minimum<int>());
                const int mp = sycl::reduce_over_group(it.get_group(), (bp >= 0 && bv == mv && bi == mi) ? bp : 0x7fffffff, sycl::minimum<int>());
                if (lid == 0) {
                    val[row * TOPK + k] = mv;
                    tok[row * TOPK + k] = mp != 0x7fffffff ? mi : 0;
                    if (mp != 0x7fffffff) si[mp] = -1;
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
    return 0;
    NS_CATCH
}

// the selector's walk over `rows` rows: prev = anchor; per row i, score_j = val[i][j] + sum_r pred[prev][r] hp[i][r] succ[cand_j][r]
// (pred / succ: Q8_0 rows of 256 a token; cand_j = idmap[tok[i][j]], idmap null: the index itself), the best is out_tok[i] (an
// id) with out_prob[i] its softmax share over the 16; prev = it
int ns_q4s_df_select(ns_gpu* g, const float* hp, const float* val, const int32_t* tok, const int32_t* idmap, const void* pred_cb, const void* succ_cb, int64_t rows,
                     int32_t anchor, int32_t* out_tok, float* out_prob) {
    NS_TRY
    using namespace q4s_df;
    if (rows <= 0) return 0;
    const uint8_t* pc = static_cast<const uint8_t*>(pred_cb);
    const uint8_t* sc_ = static_cast<const uint8_t*>(succ_cb);
    constexpr size_t RB = RANK / 32 * 34;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> vp(sycl::range<1>(RANK), h);
        sycl::local_accessor<float, 1> sc(sycl::range<1>(TOPK), h);
        sycl::local_accessor<int32_t, 1> prev(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(RANK, RANK), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            auto sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0), w = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            if (tid == 0) prev[0] = anchor;
            sycl::group_barrier(it.get_group());
            for (int64_t i = 0; i < rows; ++i) {
                vp[tid] = q8row_at(pc + (size_t) prev[0] * RB, tid) * hp[i * RANK + tid];
                sycl::group_barrier(it.get_group());
                for (int j = w * 2; j < w * 2 + 2; ++j) {
                    const int32_t t0 = tok[i * TOPK + j];
                    const int32_t t = idmap ? idmap[t0] : t0;
                    const uint8_t* row = sc_ + (size_t) t * RB;
                    float acc = 0.0f;
                    for (int e = 0; e < 8; ++e) acc = sycl::fma(q8row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                    acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) sc[j] = val[i * TOPK + j] + acc;
                }
                sycl::group_barrier(it.get_group());
                if (tid == 0) {
                    int bj = 0;
                    float bv = sc[0];
                    for (int j = 1; j < TOPK; ++j)
                        if (sc[j] > bv) { bv = sc[j]; bj = j; }
                    float z = 0.0f;
                    for (int j = 0; j < TOPK; ++j) z += sycl::exp(sc[j] - bv);
                    const int32_t t0 = tok[i * TOPK + bj];
                    out_tok[i] = idmap ? idmap[t0] : t0;
                    out_prob[i] = 1.0f / z;
                    prev[0] = out_tok[i];
                }
                sycl::group_barrier(it.get_group());
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
