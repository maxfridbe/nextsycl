// nc.cpp: the nemochonk engine's own kernels (nc.h) - what NemoChonk has that the shared ones do not: the three
// hyper-connection streams (read with an RMS norm, written back through a 3 x 3 mix), the gated delta-product layer
// (its conv over q | k | v, the L2 norms, the gates, the scan of three delta-rule updates a token, the gated output
// norm), relu^2 behind llama.cpp's soft cap, the router, and MQA attention (16 query heads of 256 on one key head, no
// positions) over every earlier key or the DSA indexer's top K. After llama.cpp's src/models/nemochonk.cpp (PR 35028),
// delta-net-base.cpp and ggml's gated_delta_net / lightning_indexer ops (CPU forms).
#include "ns.h"
#include "ns_internal.hpp"
#include "nc.h"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>

namespace {
using half = sycl::half;

inline float silu(float x) { return x / (1.f + sycl::exp(-x)); }

// ---- the gated delta-product scan: a sub-group of 16 lanes NC value columns of one head, each lane 8 of the 128 key
// rows of those columns (the glm5next engine's KDA scan layout, glm.cpp, copied and changed: a scalar decay a head,
// R updates a token, the read after the last)
template <int NC>
void gdp_scan(sycl::queue& q, const float* x, int64_t xs, const float* eg, const float* beta, float* S, float* o, int64_t T, int64_t H, int64_t R,
              float* snap) {
    constexpr int SG = 16, KPL = 128 / SG, WGS = 4, DV = 64;
    const int64_t groups = H * DV / NC;
    const int64_t Dq = H * 128, voff = Dq + R * H * 128;
    q.parallel_for(sycl::nd_range<1>((groups + WGS - 1) / WGS * WGS * SG, WGS * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t c0 = it.get_global_id(0) / SG * NC;   // the first column: head hd, values j0 .. j0 + NC
        if (c0 >= H * DV) return;
        const int64_t hd = c0 / DV;
        const int j0 = (int) (c0 % DV), lane = (int) sg.get_local_id()[0], i0 = lane * KPL;
        float* Sh = S + hd * 128 * DV;
        float col[NC][KPL];
#pragma unroll
        for (int n = 0; n < NC; ++n)
#pragma unroll
            for (int i = 0; i < KPL; ++i) col[n][i] = Sh[(i0 + i) * DV + j0 + n];
        const float scale = 1.f / sycl::sqrt(128.f);
        for (int64_t t = 0; t < T; ++t) {
            const float* row = x + t * xs;
            const float dec = eg[t * H + hd];
#pragma unroll
            for (int n = 0; n < NC; ++n)
#pragma unroll
                for (int i = 0; i < KPL; ++i) col[n][i] *= dec;
            for (int64_t j = 0; j < R; ++j) {
                const sycl::vec<float, KPL> kq = *reinterpret_cast<const sycl::vec<float, KPL>*>(row + Dq + (j * H + hd) * 128 + i0);
                const float bt = beta[(t * R + j) * H + hd];
                float dot[NC];
#pragma unroll
                for (int n = 0; n < NC; ++n) {
                    dot[n] = 0.f;
#pragma unroll
                    for (int i = 0; i < KPL; ++i) dot[n] += col[n][i] * kq[i];
                }
#pragma unroll
                for (int n = 0; n < NC; ++n) dot[n] = sycl::reduce_over_group(sg, dot[n], sycl::plus<float>());
#pragma unroll
                for (int n = 0; n < NC; ++n) {
                    const float delta = (row[voff + (j * H + hd) * DV + j0 + n] - dot[n]) * bt;
#pragma unroll
                    for (int i = 0; i < KPL; ++i) col[n][i] += kq[i] * delta;
                }
            }
            const sycl::vec<float, KPL> qq = *reinterpret_cast<const sycl::vec<float, KPL>*>(row + hd * 128 + i0);
            float out[NC];
#pragma unroll
            for (int n = 0; n < NC; ++n) {
                out[n] = 0.f;
#pragma unroll
                for (int i = 0; i < KPL; ++i) out[n] += col[n][i] * qq[i];
            }
#pragma unroll
            for (int n = 0; n < NC; ++n) out[n] = sycl::reduce_over_group(sg, out[n], sycl::plus<float>());
            if (lane < NC) {
                float mine = out[0];
#pragma unroll
                for (int n = 1; n < NC; ++n) mine = lane == n ? out[n] : mine;
                o[(t * H + hd) * DV + j0 + lane] = mine * scale;
            }
            if (snap && t + 1 < T) {
                float* Sn = snap + (t * H + hd) * 128 * DV;
#pragma unroll
                for (int n = 0; n < NC; ++n)
#pragma unroll
                    for (int i = 0; i < KPL; ++i) Sn[(i0 + i) * DV + j0 + n] = col[n][i];
            }
        }
#pragma unroll
        for (int n = 0; n < NC; ++n)
#pragma unroll
            for (int i = 0; i < KPL; ++i) Sh[(i0 + i) * DV + j0 + n] = col[n][i];
    });
}

// ---- MQA attention: a work-group a (row, run of keys): 16 sub-groups of 16 lanes, sub-group h query head h; a tile
// of 16 keys (and their values) staged in local memory for all heads, lane j scoring key j of the tile, then each lane
// adding 16 of the head's 256 value features over the tile's keys (online softmax). Each run's (max, sum, features)
// to the scratch, merged by a second kernel.
constexpr int AD = 256, ASG = 16, ATK = 16, AKS = AD + 8;   // head size, lanes, keys a tile, a staged key row's stride

// The attention's body: TIER reads keys / values at positions >= D from kx / vx (at pos - D: a pinned host tier, or a
// prompt pass's stage of it) instead of kc / vc. Returns 0, or the failure's code.
template <bool TIER>
int attn_run(ns_gpu* g, const float* q, const void* kc, const void* vc, const void* kx, const void* vx, int64_t D, const int32_t* sel, int64_t K,
             int64_t T, int64_t Hq, int64_t p0, int64_t split, float* out, float* scratch) {
    if (Hq != 16) return ns_fail("ns_nc_attn: 16 query heads only");
    if (split <= 0 || split % ATK != 0) return ns_fail("ns_nc_attn: runs of whole 16-key tiles");
    if (T <= 0) return 0;
    const half* kh = (const half*) kc;
    const half* vh = (const half*) vc;
    [[maybe_unused]] const half* khx = (const half*) kx;
    [[maybe_unused]] const half* vhx = (const half*) vx;
    // the most keys a row reads: every earlier one (the last row's), or K
    const int64_t most = sel ? std::min<int64_t>(p0 + T, std::max<int64_t>(K, 1)) : p0 + T;
    const int64_t ns = (most + split - 1) / split;
    const float scale = 1.f / 16.f;
    constexpr int WG = ASG * 16;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(16 * AD), h);
        sycl::local_accessor<half, 1> ks(sycl::range<1>(ATK * AKS), h);
        sycl::local_accessor<half, 1> vs(sycl::range<1>(ATK * AD), h);
        sycl::local_accessor<int32_t, 1> kidx(sycl::range<1>(ATK), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) (ns * WG)), sycl::range<2>(1, WG)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(ASG)]] {
            const int64_t t = it.get_group(0), sp = it.get_group(1);
            const int lid = (int) it.get_local_id(1), hd = lid / ASG, lane = lid % ASG;
            auto sg = it.get_sub_group();
            const int64_t c = p0 + t + 1;   // the row's causal keys
            const bool picked = sel && c > K;
            const int64_t nk = picked ? K : c;
            const int64_t a = sp * split, b = sycl::min<int64_t>(nk, a + split);
            for (int i = lid; i < 16 * AD; i += WG) qs[i] = q[t * 16 * AD + i];
            float m = -INFINITY, l = 0.f, acc[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] = 0.f;
            for (int64_t k0 = a; k0 < b; k0 += ATK) {
                sycl::group_barrier(it.get_group());
                if (lid < ATK) kidx[lid] = k0 + lid < b ? (picked ? sel[t * K + k0 + lid] : (int32_t) (k0 + lid)) : -1;
                sycl::group_barrier(it.get_group());
                {   // stage the tile: work-item lid -> key lid / 16, features 16 (lid % 16) ..
                    const int kj = lid / 16, part = lid % 16;
                    const int32_t pos = kidx[kj];
                    sycl::vec<half, 16> kv(0.f), vv(0.f);
                    if (pos >= 0) {
                        if constexpr (TIER) {
                            const bool far = pos >= D;
                            const half* kb = far ? khx : kh;
                            const half* vb = far ? vhx : vh;
                            const int64_t pp = far ? (int64_t) pos - D : (int64_t) pos;
                            kv = *reinterpret_cast<const sycl::vec<half, 16>*>(kb + pp * AD + 16 * part);
                            vv = *reinterpret_cast<const sycl::vec<half, 16>*>(vb + pp * AD + 16 * part);
                        } else {
                            kv = *reinterpret_cast<const sycl::vec<half, 16>*>(kh + (int64_t) pos * AD + 16 * part);
                            vv = *reinterpret_cast<const sycl::vec<half, 16>*>(vh + (int64_t) pos * AD + 16 * part);
                        }
                    }
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        ks[kj * AKS + 16 * part + e] = kv[e];
                        vs[kj * AD + 16 * part + e] = vv[e];
                    }
                }
                sycl::group_barrier(it.get_group());
                // lane = key of the tile: its score against head hd
                float s = 0.f;
                const float* qh = &qs[hd * AD];
                const half* kr = &ks[lane * AKS];
                for (int d = 0; d < AD; ++d) s += qh[d] * (float) kr[d];
                s = kidx[lane] >= 0 ? s * scale : -INFINITY;
                const float mt = sycl::reduce_over_group(sg, s, sycl::maximum<float>());
                const float mn = sycl::fmax(m, mt);
                if (mn == -INFINITY) continue;
                const float p = sycl::exp(s - mn), corr = sycl::exp(m - mn);
                l = l * corr + sycl::reduce_over_group(sg, p, sycl::plus<float>());
#pragma unroll
                for (int e = 0; e < 16; ++e) acc[e] *= corr;
                for (int j = 0; j < ATK; ++j) {
                    const float pj = sycl::select_from_group(sg, p, j);
                    const half* vr = &vs[j * AD + 16 * lane];
#pragma unroll
                    for (int e = 0; e < 16; ++e) acc[e] += pj * (float) vr[e];
                }
                m = mn;
            }
            float* part = scratch + ((t * ns + sp) * 16 + hd) * (AD + 2);
            if (lane == 0) {
                part[AD] = m;
                part[AD + 1] = l;
            }
#pragma unroll
            for (int e = 0; e < 16; ++e) part[16 * lane + e] = acc[e];
        });
    });
    // the runs merged: out = sum_r e^(m_r - M) acc_r / sum_r e^(m_r - M) l_r
    g->q.parallel_for(sycl::range<3>((size_t) T, 16, AD), [=](sycl::id<3> id) {
        const int64_t t = id[0], hd = id[1], d = id[2];
        float M = -INFINITY;
        for (int64_t r = 0; r < ns; ++r) M = sycl::fmax(M, scratch[((t * ns + r) * 16 + hd) * (AD + 2) + AD]);
        float num = 0.f, den = 0.f;
        for (int64_t r = 0; r < ns; ++r) {
            const float* part = scratch + ((t * ns + r) * 16 + hd) * (AD + 2);
            if (part[AD] == -INFINITY) continue;
            const float f = sycl::exp(part[AD] - M);
            num += f * part[d];
            den += f * part[AD + 1];
        }
        out[(t * 16 + hd) * AD + d] = den > 0.f ? num / den : 0.f;
    });
    return 0;
}
}  // namespace

namespace {
// The DSA indexer's scores (ns_nc_idx_score): a work-group RB rows x WG * KP keys, the rows' queries in local memory,
// each work-item KP keys (WG apart) 8 of their 128 values at a time against every row and head (used with 1: 2 was 3x and 4 10x slower at
// 4 heads, the registers).
// H the indexer heads (a compile-time count: no product of an absent head). Each (row, head, key) sum runs over the 128
// values in the same order as with one key a work-item, then the heads in order: the same floats.
template <int H, int KP, int RB>
void idx_score(sycl::queue& qu, const float* q, const float* w, const half* ik, float* score, int64_t t0, int64_t R, int64_t n, int64_t ld, int64_t p0,
               float wscale) {
    constexpr int WG = 256, DI = 128;
    const int64_t rb = (R + RB - 1) / RB, kb = (n + WG * KP - 1) / (WG * KP);
    qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(RB * H * DI), h);
        sycl::local_accessor<float, 1> ws(sycl::range<1>(RB * H), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) rb, (size_t) (kb * WG)), sycl::range<2>(1, WG)), [=](sycl::nd_item<2> it) {
            const int64_t r0 = it.get_group(0) * RB;
            const int lid = (int) it.get_local_id(1);
            for (int i = lid; i < RB * H * DI; i += WG) {
                const int r = i / (H * DI), hh = (i / DI) % H, d = i % DI;
                qs[i] = r0 + r < R ? q[((t0 + r0 + r) * H + hh) * DI + d] : 0.f;
            }
            for (int i = lid; i < RB * H; i += WG) {
                const int r = i / H, hh = i % H;
                ws[i] = r0 + r < R ? w[(t0 + r0 + r) * H + hh] * wscale : 0.f;
            }
            sycl::group_barrier(it.get_group());
            const int64_t s0 = it.get_group(1) * (int64_t) (WG * KP) + lid;
            if (s0 >= n) return;
            float acc[KP][RB][H];
#pragma unroll
            for (int k = 0; k < KP; ++k)
#pragma unroll
                for (int r = 0; r < RB; ++r)
#pragma unroll
                    for (int hh = 0; hh < H; ++hh) acc[k][r][hh] = 0.f;
            const half* kr[KP];
#pragma unroll
            for (int k = 0; k < KP; ++k) kr[k] = ik + sycl::min<int64_t>(s0 + k * WG, n - 1) * DI;
            for (int d0 = 0; d0 < DI; d0 += 8) {
                float kf[KP][8];
#pragma unroll
                for (int k = 0; k < KP; ++k) {
                    const sycl::vec<half, 8> kv = *reinterpret_cast<const sycl::vec<half, 8>*>(kr[k] + d0);
#pragma unroll
                    for (int e = 0; e < 8; ++e) kf[k][e] = (float) kv[e];
                }
#pragma unroll
                for (int r = 0; r < RB; ++r)
#pragma unroll
                    for (int hh = 0; hh < H; ++hh) {
                        float qv[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) qv[e] = qs[(r * H + hh) * DI + d0 + e];
#pragma unroll
                        for (int k = 0; k < KP; ++k) {
                            float a = acc[k][r][hh];
#pragma unroll
                            for (int e = 0; e < 8; ++e) a += qv[e] * kf[k][e];
                            acc[k][r][hh] = a;
                        }
                    }
            }
#pragma unroll
            for (int k = 0; k < KP; ++k) {
                const int64_t s = s0 + k * WG;
                if (s >= n) continue;
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    if (r0 + r >= R) continue;
                    const int64_t t = t0 + r0 + r;
                    float sc = 0.f;
#pragma unroll
                    for (int hh = 0; hh < H; ++hh) sc += sycl::fmax(acc[k][r][hh], 0.f) * ws[r * H + hh];
                    score[(r0 + r) * ld + s] = s <= p0 + t ? sc : -INFINITY;
                }
            }
        });
    });
}
}  // namespace

extern "C" {

int ns_nc_hc_init(ns_gpu* g, const float* x, float* X, int64_t T, int64_t C) {
    NS_TRY
    if (T * C > 0) g->q.parallel_for(sycl::range<1>((size_t) (T * C)), [=](sycl::id<1> i) {
        const float v = x[i];
        X[3 * i[0]] = v;
        X[3 * i[0] + 1] = v;
        X[3 * i[0] + 2] = v;
    });
    return 0;
    NS_CATCH
}

int ns_nc_hc_read(ns_gpu* g, const float* X, const float* w, const float* nw, float* y, int64_t T, int64_t C, float eps) {
    NS_TRY
    constexpr int WG = 256;
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) T * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t t = it.get_group(0);
        const float w0 = w[0], w1 = w[1], w2 = w[2];
        const float* xr = X + t * C * 3;
        float* yr = y + t * C;
        float ss = 0.f;
        for (int64_t c = it.get_local_id(0); c < C; c += WG) {
            const float s = w0 * xr[3 * c] + w1 * xr[3 * c + 1] + w2 * xr[3 * c + 2];
            yr[c] = s;
            ss += s * s;
        }
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float inv = 1.f / sycl::sqrt(ss / (float) C + eps);
        for (int64_t c = it.get_local_id(0); c < C; c += WG) yr[c] = yr[c] * inv * nw[c];
    });
    return 0;
    NS_CATCH
}

int ns_nc_hc_write(ns_gpu* g, float* X, const float* mix, const float* w, const float* u, int64_t T, int64_t C) {
    NS_TRY
    if (T * C > 0) g->q.parallel_for(sycl::range<1>((size_t) (T * C)), [=](sycl::id<1> id) {
        const int64_t i = id[0];
        const float a0 = X[3 * i], a1 = X[3 * i + 1], a2 = X[3 * i + 2], uv = u[i];
#pragma unroll
        for (int s = 0; s < 3; ++s) X[3 * i + s] = mix[3 * s] * a0 + mix[3 * s + 1] * a1 + mix[3 * s + 2] * a2 + w[s] * uv;
    });
    return 0;
    NS_CATCH
}

int ns_nc_gdp_conv(ns_gpu* g, const float* q, const float* k, const float* v, int64_t Dq, int64_t Dk, int64_t Dv, float* state, const float* w, float* out,
                   int64_t T, int kc, float* snap) {
    NS_TRY
    if (kc < 2 || kc > 8) return ns_fail("ns_nc_gdp_conv: a conv of 2 to 8");
    if (T <= 0) return 0;
    const int64_t D = Dq + Dk + Dv;
    // input src (relative to row 0) of channel c: the pass's rows for src >= 0, the state's before
    auto in = [=](int64_t src, int64_t c) {
        if (src < 0) return state[(kc - 1 + src) * D + c];
        if (c < Dq) return q[src * Dq + c];
        if (c < Dq + Dk) return k[src * Dk + c - Dq];
        return v[src * Dv + c - Dq - Dk];
    };
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) D), [=](sycl::id<2> id) {
        const int64_t t = id[0], c = id[1];
        float s = 0.f;
        for (int j = 0; j < kc; ++j) s += in(t - (kc - 1) + j, c) * w[c * kc + j];   // inputs t-k+1 .. t
        out[t * D + c] = silu(s);
    });
    // then (the queue is in order) the snapshots and the new state, per channel
    g->q.parallel_for(sycl::range<1>((size_t) D), [=](sycl::id<1> id) {
        const int64_t c = id[0];
        if (snap)
            for (int64_t r = 0; r + 1 < T; ++r)
                for (int j = 0; j < kc - 1; ++j) snap[(r * (kc - 1) + j) * D + c] = in(r + 1 - (kc - 1) + j, c);
        float last[8];
        for (int j = 0; j < kc - 1; ++j) last[j] = in(T - (kc - 1) + j, c);
        for (int j = 0; j < kc - 1; ++j) state[j * D + c] = last[j];
    });
    return 0;
    NS_CATCH
}

int ns_nc_l2_rows(ns_gpu* g, float* x, int64_t T, int64_t stride, int64_t rows, float eps) {
    NS_TRY
    constexpr int SG = 16;
    if (T * rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (T * rows * SG), SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int64_t r = it.get_group(0), t = r / rows, j = r % rows;
        float* xr = x + t * stride + j * 128;
        const int l = (int) it.get_local_id(0);
        float s = 0.f;
        for (int c = l; c < 128; c += SG) s += xr[c] * xr[c];
        s = sycl::reduce_over_group(it.get_sub_group(), s, sycl::plus<float>());
        const float inv = 1.f / sycl::fmax(sycl::sqrt(s), eps);
        for (int c = l; c < 128; c += SG) xr[c] *= inv;
    });
    return 0;
    NS_CATCH
}

int ns_nc_gdp_gates(ns_gpu* g, const float* alpha, const float* dt_bias, const float* a, float* eg, float* beta, int64_t T, int64_t H, int64_t n_beta) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) H), [=](sycl::id<2> id) {
        const int64_t t = id[0], h = id[1];
        const float x = alpha[t * H + h] + dt_bias[h];
        const float sp = x > 20.f ? x : sycl::log(1.f + sycl::exp(x));   // ggml's softplus
        eg[t * H + h] = sycl::exp(sp * a[h]);
    });
    g->q.parallel_for(sycl::range<1>((size_t) (T * n_beta)), [=](sycl::id<1> i) { beta[i] = 1.f / (1.f + sycl::exp(-beta[i])); });
    return 0;
    NS_CATCH
}

int ns_nc_gdp_scan(ns_gpu* g, const float* x, int64_t xs, const float* eg, const float* beta, float* S, float* o, int64_t T, int64_t H, int64_t R,
                   int64_t Dv, float* snap) {
    NS_TRY
    if (Dv != 64) return ns_fail("ns_nc_gdp_scan: value heads of 64 only");
    if (T <= 0) return 0;
    // columns a sub-group: 2 (24 heads x 64 columns = 768 sub-groups)
    gdp_scan<2>(g->q, x, xs, eg, beta, S, o, T, H, R, snap);
    return 0;
    NS_CATCH
}

int ns_nc_gdp_out(ns_gpu* g, const float* o, const float* z, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps) {
    NS_TRY
    constexpr int WG = 64;
    if (T * H <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (T * H * WG), WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int64_t h = r % H;
        float s = 0.f;
        for (int64_t c = it.get_local_id(0); c < d; c += WG) {
            const float v = o[r * d + c] * silu(z[r * d + c]);
            s += v * v;
        }
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        const float inv = 1.f / sycl::sqrt(s / (float) d + eps);
        for (int64_t c = it.get_local_id(0); c < d; c += WG) {
            const float v = o[r * d + c] * silu(z[r * d + c]);
            y[r * d + c] = v * inv * w[h * d + c];
        }
    });
    return 0;
    NS_CATCH
}

int ns_nc_relu2c(ns_gpu* g, float* x, int64_t n, float limit) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        float v = x[i];
        if (limit > 0.f) v = limit * sycl::tanh(v / limit);
        v = sycl::fmax(v, 0.f);
        x[i] = v * v;
    });
    return 0;
    NS_CATCH
}

int ns_nc_relu2c_f16(ns_gpu* g, const float* x, uint16_t* y, int64_t n, float limit) {
    NS_TRY
    half* h = (half*) y;
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        float v = x[i];
        if (limit > 0.f) v = limit * sycl::tanh(v / limit);
        v = sycl::fmax(v, 0.f);
        h[i] = (half) (v * v);
    });
    return 0;
    NS_CATCH
}

int ns_nc_route(ns_gpu* g, const float* logits, const float* bias, int64_t T, int64_t E, int64_t K, int norm, float scale, int32_t* ids, float* w) {
    NS_TRY
    constexpr int WG = 512;
    if (E > 4 * WG) return ns_fail("ns_nc_route: at most 2048 experts");
    if (K > 64) return ns_fail("ns_nc_route: at most 64 experts a token");
    if (T <= 0) return 0;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> pick(sycl::range<1>(64), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            // each work-item up to 4 experts: their probabilities and choice keys
            float p[4], key[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t e = lid + i * WG;
                p[i] = e < E ? 1.f / (1.f + sycl::exp(-logits[r * E + e])) : 0.f;
                key[i] = e < E ? p[i] + bias[e] : -INFINITY;
            }
            float sum = 0.f;
            for (int64_t k = 0; k < K; ++k) {
                // the largest key (the lower index on a tie)
                float best = key[0];
                int bi = lid;
#pragma unroll
                for (int i = 1; i < 4; ++i)
                    if (key[i] > best) { best = key[i]; bi = lid + i * WG; }
                const float m = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
                const int cand = best == m ? bi : 0x7fffffff;
                const int win = sycl::reduce_over_group(it.get_group(), cand, sycl::minimum<int>());
                if (win % WG == lid) {
                    const int i = win / WG;
                    float pv = p[0];
#pragma unroll
                    for (int ii = 1; ii < 4; ++ii) pv = ii == i ? p[ii] : pv;
                    pick[k] = pv;
                    ids[r * K + k] = win;
#pragma unroll
                    for (int ii = 0; ii < 4; ++ii)
                        if (ii == i) key[ii] = -INFINITY;
                }
                sycl::group_barrier(it.get_group());
                sum += pick[k];
            }
            for (int64_t k = lid; k < K; k += WG) {
                const float pv = pick[k];
                w[r * K + k] = (norm && sum > 0.f ? pv / sum : pv) * scale;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_nc_kv_store(ns_gpu* g, const float* k, const float* v, const float* ik, void* kc, void* vc, void* ikc, int64_t T, int64_t D, int64_t DI, int64_t p0) {
    NS_TRY
    if (T <= 0) return 0;
    half* ko = (half*) kc;
    half* vo = (half*) vc;
    half* io = (half*) ikc;
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) D), [=](sycl::id<2> id) {
        const int64_t t = id[0], d = id[1];
        ko[(p0 + t) * D + d] = (half) k[t * D + d];
        vo[(p0 + t) * D + d] = (half) v[t * D + d];
        if (ik && d < DI) io[(p0 + t) * DI + d] = (half) ik[t * DI + d];
    });
    return 0;
    NS_CATCH
}

int ns_nc_idx_score(ns_gpu* g, const float* q, const float* w, const void* ikc, float* score, int64_t t0, int64_t R, int64_t Hi, int64_t n, int64_t ld,
                    int64_t p0, float wscale) {
    NS_TRY
    if (Hi < 1 || Hi > 8) return ns_fail("ns_nc_idx_score: 1 to 8 indexer heads");
    if (R <= 0 || n <= 0) return 0;
    const half* ik = (const half*) ikc;
    // the head count at compile time (the file's 4: a runtime count with a fixed 8 left the absent heads' products to
    // predication - 4x the time); one key a work-item (two: 3x slower, the registers)
    switch (Hi) {
    case 1: idx_score<1, 1, 8>(g->q, q, w, ik, score, t0, R, n, ld, p0, wscale); break;
    case 2: idx_score<2, 1, 8>(g->q, q, w, ik, score, t0, R, n, ld, p0, wscale); break;
    case 3: idx_score<3, 1, 8>(g->q, q, w, ik, score, t0, R, n, ld, p0, wscale); break;
    case 4: idx_score<4, 1, 8>(g->q, q, w, ik, score, t0, R, n, ld, p0, wscale); break;
    case 5: idx_score<5, 1, 8>(g->q, q, w, ik, score, t0, R, n, ld, p0, wscale); break;
    case 6: idx_score<6, 1, 8>(g->q, q, w, ik, score, t0, R, n, ld, p0, wscale); break;
    case 7: idx_score<7, 1, 8>(g->q, q, w, ik, score, t0, R, n, ld, p0, wscale); break;
    default: idx_score<8, 1, 8>(g->q, q, w, ik, score, t0, R, n, ld, p0, wscale); break;
    }
    return 0;
    NS_CATCH
}

int64_t ns_nc_attn_scratch(int64_t T, int64_t Hq, int64_t keys, int64_t split) {
    const int64_t ns = (keys + split - 1) / split;
    return T * ns * Hq * (AD + 2);
}

int ns_nc_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t p0, int64_t split,
               float* out, float* scratch) {
    NS_TRY
    return attn_run<false>(g, q, kc, vc, nullptr, nullptr, 0, sel, K, T, Hq, p0, split, out, scratch);
    NS_CATCH
}

int ns_nc_attn_tiered(ns_gpu* g, const float* q, const void* kc, const void* vc, const void* kx, const void* vx, int64_t D, const int32_t* sel, int64_t K,
                      int64_t T, int64_t Hq, int64_t p0, int64_t split, float* out, float* scratch) {
    NS_TRY
    return attn_run<true>(g, q, kc, vc, kx, vx, D, sel, K, T, Hq, p0, split, out, scratch);
    NS_CATCH
}

int ns_nc_kv_store2(ns_gpu* g, const float* k, const float* v, const float* ik, void* kc, void* vc, void* ikc, int64_t T, int64_t D, int64_t DI, int64_t pk,
                    int64_t pi) {
    NS_TRY
    if (T <= 0) return 0;
    half* ko = (half*) kc;
    half* vo = (half*) vc;
    half* io = (half*) ikc;
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) D), [=](sycl::id<2> id) {
        const int64_t t = id[0], d = id[1];
        ko[(pk + t) * D + d] = (half) k[t * D + d];
        vo[(pk + t) * D + d] = (half) v[t * D + d];
        if (ik && d < DI) io[(pi + t) * DI + d] = (half) ik[t * DI + d];
    });
    return 0;
    NS_CATCH
}

int ns_nc_kv_mark(ns_gpu* g, const int32_t* sel, int64_t K, int64_t T, int64_t p0, int64_t D, int32_t* flags) {
    NS_TRY
    if (T <= 0 || K <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) K), [=](sycl::id<2> id) {
        const int64_t t = id[0], j = id[1];
        if (p0 + t + 1 <= K) return;   // the row attends to every earlier key (all below D), not to its picks
        const int64_t p = sel[t * K + j];
        if (p >= D) flags[p - D] = 1;
    });
    return 0;
    NS_CATCH
}

int ns_nc_kv_scan(ns_gpu* g, int32_t* flags, int64_t n, int64_t D, int32_t* list, int64_t cap, int32_t* count) {
    NS_TRY
    constexpr int WG = 1024;
    g->q.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
        const int lid = (int) it.get_local_id(0);
        const int64_t seg = (n + WG - 1) / WG, a = sycl::min<int64_t>(n, lid * seg), b = sycl::min<int64_t>(n, a + seg);
        int32_t c = 0;
        for (int64_t i = a; i < b; ++i) c += flags[i] != 0;
        int32_t at = sycl::exclusive_scan_over_group(it.get_group(), c, sycl::plus<int32_t>());
        const int32_t total = sycl::reduce_over_group(it.get_group(), c, sycl::plus<int32_t>());
        for (int64_t i = a; i < b; ++i) {
            if (flags[i] != 0) {
                if (at < cap) list[at] = (int32_t) (D + i);
                flags[i] = at++;
            } else {
                flags[i] = -1;
            }
        }
        if (lid == 0) count[0] = total;
    });
    return 0;
    NS_CATCH
}

int ns_nc_kv_gather(ns_gpu* g, const void* kx, const void* vx, int64_t D, const int32_t* list, int64_t n, void* ks, void* vs) {
    NS_TRY
    if (n <= 0) return 0;
    // a sub-group of 32 lanes a row: 16 lanes its key's 512 bytes, 16 its value's, 32 bytes each
    const sycl::vec<half, 16>* ksrc = (const sycl::vec<half, 16>*) kx;
    const sycl::vec<half, 16>* vsrc = (const sycl::vec<half, 16>*) vx;
    sycl::vec<half, 16>* kd = (sycl::vec<half, 16>*) ks;
    sycl::vec<half, 16>* vd = (sycl::vec<half, 16>*) vs;
    g->q.parallel_for(sycl::range<2>((size_t) n, 32), [=](sycl::id<2> id) {
        const int64_t s = id[0], l = id[1];
        const int64_t p = (int64_t) list[s] - D;
        if (l < 16) kd[s * 16 + l] = ksrc[p * 16 + l];
        else vd[s * 16 + l - 16] = vsrc[p * 16 + l - 16];
    });
    return 0;
    NS_CATCH
}

int ns_nc_kv_remap(ns_gpu* g, int32_t* sel, int64_t K, int64_t T, int64_t p0, int64_t D, const int32_t* slots) {
    NS_TRY
    if (T <= 0 || K <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) K), [=](sycl::id<2> id) {
        const int64_t t = id[0], j = id[1];
        if (p0 + t + 1 <= K) return;
        const int64_t p = sel[t * K + j];
        if (p >= D) sel[t * K + j] = (int32_t) (D + slots[p - D]);
    });
    return 0;
    NS_CATCH
}
}  // extern "C"
