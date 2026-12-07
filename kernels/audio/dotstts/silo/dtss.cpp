// dtss.cpp: dots.tts's silo (dtss.h) - the kernels a patch's two command graphs are made of, every position read from
// device memory. The q / k norm + rotary kernel, the attention and the adaptive norm start as copies of the engine's own
// (kernels/audio/dotstts/dts.cpp: ns_audio_dts_qk_rope, ns_audio_dts_attn's sub-group kernel, ns_audio_dts_ln_mod), then
// changed (rule 6): the cache's store moved into the rotary kernel, the position read from device memory, the result
// written as the next product's half input.
#include "ns.h"
#include "ns_internal.hpp"
#include "dtss.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdlib>

namespace {
using half = sycl::half;
namespace X = sycl::ext::oneapi::experimental;
constexpr int SG = 32;

// ---- q / k: a sub-group a (row, head), each lane its rotary pairs (i, i + D/2), i = lane + 32 j; a key head also stores
// its key and value at the row's position of its group's cache
template <typename CT>
void qk_rope_store_t(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t Hq, int64_t Hk, int64_t D, const float* qw, const float* kw,
                     float eps, const float* inv_freq, const int32_t* pos, int64_t voff, void* kc, void* vc, int64_t T) {
    const int64_t H = Hq + Hk, half_d = D / 2;
    CT* kh = static_cast<CT*>(kc);
    CT* vh = static_cast<CT*>(vc);
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (rows * H) * SG), sycl::range<1>(SG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t r = it.get_group(0) / H, h = it.get_group(0) % H;
        const int64_t gi = r / S, s = r % S;
        float* p = x + r * xs + h * D;
        const float* w = h < Hq ? qw : kw;
        const int64_t at = (int64_t) pos[0] + s;
        const float fpos = (float) at;
        float a[4], b[4];   // D <= 256
        const int np = (int) (half_d / SG);
        float ss = 0.0f;
        for (int j = 0; j < np; ++j) {
            const int64_t i = lane + SG * j;
            a[j] = p[i];
            b[j] = p[i + half_d];
            ss += a[j] * a[j] + b[j] * b[j];
        }
        float inv = 1.0f;
        if (w) inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / (float) D + eps);
        const bool key = h >= Hq && at < T;
        const int64_t hk = h - Hq;
        const int64_t c0 = ((gi * Hk + hk) * T + at) * D;
        for (int j = 0; j < np; ++j) {
            const int64_t i = lane + SG * j;
            float x1 = a[j], x2 = b[j];
            if (w) {
                x1 = x1 * inv * w[i];
                x2 = x2 * inv * w[i + half_d];
            }
            const float an = fpos * inv_freq[i], c = sycl::cos(an), sn = sycl::sin(an);
            const float o1 = x1 * c - x2 * sn, o2 = x2 * c + x1 * sn;
            p[i] = o1;
            p[i + half_d] = o2;
            if (key) {
                kh[c0 + i] = (CT) o1;
                kh[c0 + i + half_d] = (CT) o2;
            }
        }
        if (key) {
            const float* v = x + r * xs + voff + hk * D;
            for (int64_t i = lane; i < D; i += SG) vh[c0 + i] = (CT) v[i];
        }
    });
}

// ---- the attention: a work-group a (query row, head), its NSA sub-groups of 16 taking the keys in turn, each lane DL = D
// / 16 features, running (max, sum, weighted values) a sub-group, merged in local memory (dts.cpp's attn_fd)
constexpr int FSG = 16, NSA = 8;

template <typename CT, int DL, typename OT, int NS = NSA>
void attn_t(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv, int64_t T,
            const int32_t* pos, int causal, OT* out) {
    constexpr int D = FSG * DL;
    const CT* kh = static_cast<const CT*>(kc);
    const CT* vh = static_cast<const CT*>(vc);
    const float scale = 1.0f / sycl::sqrt((float) D);
    const int64_t grp = Hq / Hkv;
    const int64_t width = Hq * D;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>((size_t) NS * (D + 2)), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (G * S * Hq) * FSG * NS), sycl::range<1>(FSG * NS)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(FSG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int64_t wg = it.get_group(0);
            const int64_t hq = wg % Hq, r = wg / Hq, gi = r / S, s = r % S, hk = hq / grp;
            const int64_t p0 = pos[0];
            int64_t n = causal ? p0 + s + 1 : p0 + S;
            if (n > T) n = T;
            float qv[DL], acc[DL];
            const float* qr = q + r * qs + hq * D + lane * DL;
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                qv[i] = qr[i] * scale;
                acc[i] = 0.0f;
            }
            float m = -INFINITY, l = 0.0f;
            const CT* kb = kh + (gi * Hkv + hk) * T * D + lane * DL;
            const CT* vb = vh + (gi * Hkv + hk) * T * D + lane * DL;
            for (int64_t j = sgi; j < n; j += NS) {
                float kv[DL], vv[DL];
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    kv[i] = (float) kb[j * D + i];
                    vv[i] = (float) vb[j * D + i];
                }
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < DL; ++i) d += qv[i] * kv[i];
                const float sc = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                const float mn = sycl::fmax(m, sc);
                const float c = sycl::exp(m - mn), e = sycl::exp(sc - mn);
#pragma unroll
                for (int i = 0; i < DL; ++i) acc[i] = acc[i] * c + e * vv[i];
                l = l * c + e;
                m = mn;
            }
            float* o = &slm[sgi * (D + 2)];
#pragma unroll
            for (int i = 0; i < DL; ++i) o[lane * DL + i] = acc[i];
            if (lane == 0) {
                o[D] = m;
                o[D + 1] = l;
            }
            sycl::group_barrier(it.get_group());
            const int f = (int) it.get_local_id(0);
            if (f < D) {
                float mx = -INFINITY;
                for (int k = 0; k < NS; ++k) mx = sycl::fmax(mx, slm[k * (D + 2) + D]);
                float num = 0.0f, den = 0.0f;
                for (int k = 0; k < NS; ++k) {
                    const float mk = slm[k * (D + 2) + D];
                    if (mk == -INFINITY) continue;
                    const float w = sycl::exp(mk - mx);
                    num += w * slm[k * (D + 2) + f];
                    den += w * slm[k * (D + 2) + D + 1];
                }
                out[r * width + hq * D + f] = (OT) (num / den);
            }
        });
    });
}

// ---- the flow head's attention: a work-group a (group, head) for all its SR rows (the conditioning row and the patch's 4),
// so each key and value is read once for the five (the per-row kernel read them five times: at a long sequence the
// caches' reads are a third of the weights'). Each sub-group takes keys in turn and keeps SR running softmaxes; row s
// sees keys < *pos + s + 1 (causal) or < *pos + SR
template <typename CT, int DL, typename OT, int SR>
void attn_rows_t(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t Hq, int64_t Hkv, int64_t T,
                 const int32_t* pos, int causal, OT* out) {
    constexpr int D = FSG * DL;
    constexpr int ST = D + 2;   // a row's slot in local memory: its D sums, max, sum
    const CT* kh = static_cast<const CT*>(kc);
    const CT* vh = static_cast<const CT*>(vc);
    const float scale = 1.0f / sycl::sqrt((float) D);
    const int64_t grp = Hq / Hkv;
    const int64_t width = Hq * D;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>((size_t) NSA * SR * ST), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (G * Hq) * FSG * NSA), sycl::range<1>(FSG * NSA)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(FSG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int64_t wg = it.get_group(0);
            const int64_t hq = wg % Hq, gi = wg / Hq, hk = hq / grp;
            const int64_t p0 = pos[0];
            int64_t nmax = p0 + SR;
            if (nmax > T) nmax = T;
            float qv[SR][DL], acc[SR][DL], m[SR], l[SR];
            int64_t lim[SR];
#pragma unroll
            for (int s = 0; s < SR; ++s) {
                const float* qr = q + (gi * SR + s) * qs + hq * D + lane * DL;
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    qv[s][i] = qr[i] * scale;
                    acc[s][i] = 0.0f;
                }
                m[s] = -INFINITY;
                l[s] = 0.0f;
                int64_t n = causal ? p0 + s + 1 : p0 + SR;
                lim[s] = n > T ? T : n;
            }
            const CT* kb = kh + (gi * Hkv + hk) * T * D + lane * DL;
            const CT* vb = vh + (gi * Hkv + hk) * T * D + lane * DL;
            for (int64_t j = sgi; j < nmax; j += NSA) {
                float kv[DL], vv[DL];
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    kv[i] = (float) kb[j * D + i];
                    vv[i] = (float) vb[j * D + i];
                }
#pragma unroll
                for (int s = 0; s < SR; ++s) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < DL; ++i) d += qv[s][i] * kv[i];
                    const float sc = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                    if (j < lim[s]) {
                        const float mn = sycl::fmax(m[s], sc);
                        const float c = sycl::exp(m[s] - mn), e = sycl::exp(sc - mn);
#pragma unroll
                        for (int i = 0; i < DL; ++i) acc[s][i] = acc[s][i] * c + e * vv[i];
                        l[s] = l[s] * c + e;
                        m[s] = mn;
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < SR; ++s) {
                float* o = &slm[(sgi * SR + s) * ST];
#pragma unroll
                for (int i = 0; i < DL; ++i) o[lane * DL + i] = acc[s][i];
                if (lane == 0) {
                    o[D] = m[s];
                    o[D + 1] = l[s];
                }
            }
            sycl::group_barrier(it.get_group());
            // the merge: a work-item a (row, feature)
            for (int t = (int) it.get_local_id(0); t < SR * D; t += FSG * NSA) {
                const int s = t / D, f = t % D;
                float mx = -INFINITY;
                for (int k = 0; k < NSA; ++k) mx = sycl::fmax(mx, slm[(k * SR + s) * ST + D]);
                float num = 0.0f, den = 0.0f;
                for (int k = 0; k < NSA; ++k) {
                    const float mk = slm[(k * SR + s) * ST + D];
                    if (mk == -INFINITY) continue;
                    const float w = sycl::exp(mk - mx);
                    num += w * slm[(k * SR + s) * ST + f];
                    den += w * slm[(k * SR + s) * ST + D + 1];
                }
                out[(gi * SR + s) * width + hq * D + f] = (OT) (num / den);
            }
        });
    });
}

template <typename CT, typename OT>
void attn_d(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv, int64_t D,
            int64_t T, const int32_t* pos, int causal, void* out) {
    // the five rows of a group in one work-group when there are work-groups enough (the cache's step: 20 conditions x 16
    // heads); the flow's evaluation (2 x 16) keeps a work-group a row, with 16 sub-groups over the keys of a long cache
    static const bool rows = !(std::getenv("NS_DTS_ATTN_ROWS") && std::getenv("NS_DTS_ATTN_ROWS")[0] == '0');
    static const bool wide = !(std::getenv("NS_DTS_ATTN_WIDE") && std::getenv("NS_DTS_ATTN_WIDE")[0] == '0');
    if (rows && S == 5 && D == 64 && G * Hq >= 256) return attn_rows_t<CT, 4, OT, 5>(g, q, qs, kc, vc, G, Hq, Hkv, T, pos, causal, (OT*) out);
    if (wide && D == 64 && G * S * Hq < 256 && T > 512) return attn_t<CT, 4, OT, 16>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, pos, causal, (OT*) out);
    if (D == 64) attn_t<CT, 4, OT>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, pos, causal, (OT*) out);
    else attn_t<CT, 8, OT>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, pos, causal, (OT*) out);
}

using Graph = X::command_graph<X::graph_state::modifiable>;
using Exec = X::command_graph<X::graph_state::executable>;
}  // namespace

extern "C" {

int ns_dtss_supported(int64_t hid, int64_t head, int64_t lm_head) {
    return hid == 1024 && head == 64 && (lm_head == 64 || lm_head == 128);
}

int ns_dtss_qk_rope_store(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t Hq, int64_t Hk, int64_t D, const float* qw,
                          const float* kw, float eps, const float* inv_freq, const int32_t* pos, int64_t voff, void* kc, void* vc, int64_t T,
                          int f32cache) {
    NS_TRY
    if (rows <= 0 || S <= 0) return 0;
    if (D % 64 != 0 || D > 256) return ns_fail("ns_dtss_qk_rope_store: heads of 64, 128, 192 or 256");
    if (f32cache) qk_rope_store_t<float>(g, x, xs, rows, S, Hq, Hk, D, qw, kw, eps, inv_freq, pos, voff, kc, vc, T);
    else qk_rope_store_t<half>(g, x, xs, rows, S, Hq, Hk, D, qw, kw, eps, inv_freq, pos, voff, kc, vc, T);
    return 0;
    NS_CATCH
}

int ns_dtss_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv, int64_t D,
                 int64_t T, const int32_t* pos, int causal, int f32cache, void* out, int out_half) {
    NS_TRY
    if (G <= 0 || S <= 0) return 0;
    if ((D != 64 && D != 128) || Hq % Hkv != 0) return ns_fail("ns_dtss_attn: heads of 64 or 128, query heads a multiple of the key heads");
    if (f32cache && out_half) attn_d<float, half>(g, q, qs, kc, vc, G, S, Hq, Hkv, D, T, pos, causal, out);
    else if (f32cache) attn_d<float, float>(g, q, qs, kc, vc, G, S, Hq, Hkv, D, T, pos, causal, out);
    else if (out_half) attn_d<half, half>(g, q, qs, kc, vc, G, S, Hq, Hkv, D, T, pos, causal, out);
    else attn_d<half, float>(g, q, qs, kc, vc, G, S, Hq, Hkv, D, T, pos, causal, out);
    return 0;
    NS_CATCH
}

int ns_dtss_ln_mod(ns_gpu* g, float* x, const float* y, const float* gate, int64_t gstride, int64_t M, int64_t C, int64_t rows_per_group,
                   const float* mod, int64_t mstride, float eps, void* out_) {
    NS_TRY
    if (M <= 0) return 0;
    constexpr int WG = 256;
    half* out = (half*) out_;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0), grp = r / rows_per_group;
        const int lid = (int) it.get_local_id(0);
        float* xr = x + r * C;
        float s = 0.0f;
        if (y) {
            const float* yr = y + r * C;
            const float* gr = gate + grp * gstride;
            for (int64_t c = lid; c < C; c += WG) {
                const float v = xr[c] + yr[c] * gr[c];
                xr[c] = v;
                s += v;
            }
        } else {
            for (int64_t c = lid; c < C; c += WG) s += xr[c];
        }
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C;
        float v = 0.0f;
        for (int64_t c = lid; c < C; c += WG) {
            const float d = xr[c] - mean;
            v += d * d;
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / (float) C + eps);
        const float* sh = mod + grp * mstride;
        const float* scl = sh + C;
        for (int64_t c = lid; c < C; c += WG) out[r * C + c] = (half) ((xr[c] - mean) * inv * (1.0f + scl[c]) + sh[c]);
    });
    return 0;
    NS_CATCH
}

int ns_dtss_block_in(ns_gpu* g, const float* cond0, const float* cond1, const float* zp, int64_t B, int64_t R, int64_t C, void* out_) {
    NS_TRY
    if (B <= 0 || R <= 0) return 0;
    half* out = (half*) out_;
    g->q.parallel_for(sycl::range<1>((size_t) (B * R * C)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % C, row = id[0] / C, b = row / R, s = row % R;
        const float v = s == 0 ? (b == 0 ? cond0 : cond1)[c] : zp[(s - 1) * C + c];
        out[id[0]] = (half) v;
    });
    return 0;
    NS_CATCH
}

int ns_dtss_stage(ns_gpu* g, const float* cond0, const float* cond1, const float* lat, int64_t conds, int64_t branches, int64_t R, int64_t C,
                  void* out_) {
    NS_TRY
    if (conds <= 0 || R <= 0) return 0;
    half* out = (half*) out_;
    g->q.parallel_for(sycl::range<1>((size_t) (conds * R * C)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % C, row = id[0] / C, k = row / R, s = row % R;
        const bool unguided = branches == 2 && (k % 2) == 1;
        const float v = s == 0 ? (unguided ? cond1 : cond0)[c] : lat[(s - 1) * C + c];
        out[id[0]] = (half) v;
    });
    return 0;
    NS_CATCH
}

int ns_dtss_update(ns_gpu* g, float* z, const float* vc, const float* vu, int64_t n, int mode, float cfg, float dt, float a, float b,
                   const float* noise, float d, void* zh_) {
    NS_TRY
    if (n <= 0) return 0;
    half* zh = (half*) zh_;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        float v;
        if (mode == 0) v = vu ? z[i] + dt * (vc[i] + cfg * (vc[i] - vu[i])) : z[i] + dt * vc[i];
        else v = a * z[i] + b * vc[i] + (noise ? d * noise[i] : 0.0f);
        z[i] = v;
        zh[i] = (half) v;
    });
    return 0;
    NS_CATCH
}

int ns_dtss_pe_in(ns_gpu* g, float* win, const float* z, const float* mean, const float* std_, int64_t C) {
    NS_TRY
    if (C <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) C), [=](sycl::id<1> id) {
        const int64_t c = id[0];
        win[c] = win[4 * C + c];
        for (int r = 0; r < 4; ++r) win[(1 + r) * C + c] = z[r * C + c] * std_[c] + mean[c];
    });
    return 0;
    NS_CATCH
}

int ns_dtss_split(ns_gpu* g, const float* x, int64_t M, int64_t Mp, int64_t K, void* hilo_, float* s) {
    NS_TRY
    if (M <= 0 || Mp < M) return ns_fail("ns_dtss_split: rows");
    constexpr int WG = 256;
    half* hilo = (half*) hilo_;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) Mp * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        half* hi = hilo + r * K;
        half* lo = hilo + (Mp + r) * K;
        if (r >= M) {
            for (int64_t k = lid; k < K; k += WG) {
                hi[k] = (half) 0.0f;
                lo[k] = (half) 0.0f;
            }
            return;
        }
        const float* xr = x + r * K;
        float mx = 0.0f;
        for (int64_t k = lid; k < K; k += WG) mx = sycl::fmax(mx, sycl::fabs(xr[k]));
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        const float sc = mx > 0.0f ? mx / 1024.0f : 1.0f, inv = 1.0f / sc;
        for (int64_t k = lid; k < K; k += WG) {
            const float v = xr[k] * inv;
            const half h = (half) v;
            hi[k] = h;
            lo[k] = (half) (v - (float) h);
        }
        if (lid == 0) s[r] = sc;
    });
    return 0;
    NS_CATCH
}

int ns_dtss_combine(ns_gpu* g, const float* y, int64_t M, int64_t Mp, int64_t N, const float* s, const float* bias, float* out, int64_t ldo, int acc) {
    NS_TRY
    if (M <= 0 || N <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (M * N)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / N, n = id[0] % N;
        float v = s[r] * (y[r * N + n] + y[(Mp + r) * N + n]);
        if (bias) v += bias[n];
        float* o = out + r * ldo + n;
        *o = acc ? *o + v : v;
    });
    return 0;
    NS_CATCH
}

int ns_dtss_pos_add(ns_gpu* g, int32_t* pos, int32_t a0, int32_t a1, int32_t a2) {
    NS_TRY
    g->q.single_task([=] {
        pos[0] += a0;
        pos[1] += a1;
        pos[2] += a2;
    });
    return 0;
    NS_CATCH
}

int ns_dtss_graph_begin(ns_gpu* g, void** graph) {
    NS_TRY
    auto* gr = new Graph(g->q.get_context(), g->q.get_device());
    gr->begin_recording(g->q);
    *graph = gr;
    return 0;
    NS_CATCH
}

int ns_dtss_graph_end(ns_gpu* g, void* graph, void** exec) {
    NS_TRY
    auto* gr = (Graph*) graph;
    gr->end_recording(g->q);
    *exec = new Exec(gr->finalize());
    delete gr;
    return 0;
    NS_CATCH
}

int ns_dtss_graph_launch(ns_gpu* g, void* exec) {
    NS_TRY
    g->q.ext_oneapi_graph(*(Exec*) exec);
    return 0;
    NS_CATCH
}

void ns_dtss_graph_free(void* exec) {
    delete (Exec*) exec;
}

}  // extern "C"
