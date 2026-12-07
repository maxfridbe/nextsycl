// dts.cpp: the dots.tts engine's own kernels (dts.h). The attention is a work-group a (query row, head) over the scores
// in local memory; the LSTM a launch a step, a work-group a unit (its four gate rows a sub-group each); the rest are a
// work-item an output.
#include "ns.h"
#include "ns_internal.hpp"
#include "dts.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdlib>
#include <cstring>

using half = sycl::half;

namespace {
constexpr int SG = 32;
constexpr int AWG = 128;      // the attention's work-group
constexpr int64_t MAXK = 8192; // keys a query (its scores in local memory)

// The attention as the decode does it (after mm3.cpp's): a work-group a (query row, head), its NSA sub-groups of 16
// taking the keys in turn, each lane DL = D / 16 features; a running (max, sum, weighted values) a sub-group (the score
// a sub-group reduction), the sub-groups' merged in local memory. No scores in local memory: any length.
constexpr int FSG = 16, NSA = 8;

template <typename CT, int DL>
void attn_fd(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv, int64_t T, int64_t p0,
             int causal, float* out) {
    constexpr int D = FSG * DL;
    const CT* kh = static_cast<const CT*>(kc);
    const CT* vh = static_cast<const CT*>(vc);
    const float scale = 1.0f / sycl::sqrt((float) D);
    const int64_t grp = Hq / Hkv;
    const int64_t width = Hq * D;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>((size_t) NSA * (D + 2)), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (G * S * Hq) * FSG * NSA), sycl::range<1>(FSG * NSA)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(FSG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int64_t wg = it.get_group(0);
            const int64_t hq = wg % Hq, r = wg / Hq, gi = r / S, s = r % S, hk = hq / grp;
            const int64_t n = causal ? p0 + s + 1 : p0 + S;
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
            for (int64_t j = sgi; j < n; j += NSA) {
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
            // the merge: a work-item a feature
            const int f = (int) it.get_local_id(0);
            if (f < D) {
                float mx = -INFINITY;
                for (int k = 0; k < NSA; ++k) mx = sycl::fmax(mx, slm[k * (D + 2) + D]);
                float num = 0.0f, den = 0.0f;
                for (int k = 0; k < NSA; ++k) {
                    const float mk = slm[k * (D + 2) + D];
                    if (mk == -INFINITY) continue;
                    const float w = sycl::exp(mk - mx);
                    num += w * slm[k * (D + 2) + f];
                    den += w * slm[k * (D + 2) + D + 1];
                }
                out[r * width + hq * D + f] = num / den;
            }
        });
    });
}

// the cache's type CT: half (the flow head's) or float (the LLM's and the patch encoder's)
template <typename CT>
void attn_t(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv, int64_t D,
            int64_t T, int64_t p0, int causal, float* out) {
    const CT* kh = static_cast<const CT*>(kc);
    const CT* vh = static_cast<const CT*>(vc);
    const float scale = 1.0f / sycl::sqrt((float) D);
    const int64_t nk = causal ? 0 : p0 + S;
    const int64_t grp = Hq / Hkv;
    const int64_t width = Hq * D;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>((size_t) (p0 + S)), h);
        sycl::local_accessor<float, 1> qv(sycl::range<1>(128), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>(AWG), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (G * S * Hq) * AWG), sycl::range<1>(AWG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int64_t wg = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int64_t hq = wg % Hq, r = wg / Hq, gi = r / S, s = r % S, hk = hq / grp;
            const int64_t n = causal ? p0 + s + 1 : nk;
            const float* qr = q + r * qs + hq * D;
            for (int64_t d = lid; d < D; d += AWG) qv[d] = qr[d] * scale;
            sycl::group_barrier(it.get_group());
            const CT* kb = kh + (gi * Hkv + hk) * T * D;
            const CT* vb = vh + (gi * Hkv + hk) * T * D;
            float mx = -INFINITY;
            for (int64_t j = lid; j < n; j += AWG) {
                const CT* kj = kb + j * D;
                float d = 0.0f;
                for (int64_t i = 0; i < D; i += 2) {
                    const sycl::vec<CT, 2> k2 = *reinterpret_cast<const sycl::vec<CT, 2>*>(kj + i);
                    d += qv[i] * (float) k2[0] + qv[i + 1] * (float) k2[1];
                }
                sc[j] = d;
                mx = sycl::fmax(mx, d);
            }
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (int64_t j = lid; j < n; j += AWG) {
                const float e = sycl::exp(sc[j] - mx);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            sycl::group_barrier(it.get_group());
            const float inv = 1.0f / sum;
            // the values: a lane a feature of a slice of the keys (128 / D slices), the slices summed in local memory
            const int64_t slices = AWG / D, d = lid % D, sl = lid / D;
            float acc = 0.0f;
            if (sl < slices)
                for (int64_t j = sl; j < n; j += slices) acc += sc[j] * (float) vb[j * D + d];
            red[lid] = acc;
            sycl::group_barrier(it.get_group());
            if (sl == 0) {
                float t = 0.0f;
                for (int64_t k = 0; k < slices; ++k) t += red[k * D + d];
                out[r * width + hq * D + d] = t * inv;
            }
        });
    });
}

void qk_rope_t(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t Hq, int64_t Hk, int64_t D, const float* qw, const float* kw, float eps,
               const float* inv_freq, int64_t p0) {
    const int64_t H = Hq + Hk, half_d = D / 2;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (rows * H) * SG), sycl::range<1>(SG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t r = it.get_group(0) / H, h = it.get_group(0) % H;
        float* p = x + r * xs + h * D;
        const float* w = h < Hq ? qw : kw;
        const float pos = (float) (p0 + r % S);
        float a[4], b[4];   // pairs (i, i + D/2), i = lane + 32 j: D <= 256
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
        for (int j = 0; j < np; ++j) {
            const int64_t i = lane + SG * j;
            float x1 = a[j], x2 = b[j];
            if (w) {
                x1 = x1 * inv * w[i];
                x2 = x2 * inv * w[i + half_d];
            }
            const float an = pos * inv_freq[i], c = sycl::cos(an), sn = sycl::sin(an);
            p[i] = x1 * c - x2 * sn;
            p[i + half_d] = x2 * c + x1 * sn;
        }
    });
}

template <typename CT>
void kv_store_t(ns_gpu* g, const float* k, const float* v, int64_t ks, int64_t G, int64_t S, int64_t Hkv, int64_t D, int64_t T, int64_t p0, void* kc,
                void* vc) {
    CT* kh = static_cast<CT*>(kc);
    CT* vh = static_cast<CT*>(vc);
    const int64_t w = Hkv * D;
    g->q.parallel_for(sycl::range<1>((size_t) (G * S * w)), [=](sycl::id<1> id) {
        const int64_t e = id[0] % w, r = id[0] / w, gi = r / S, s = r % S, hd = e / D, d = e % D;
        const int64_t at = ((gi * Hkv + hd) * T + p0 + s) * D + d;
        kh[at] = (CT) k[r * ks + e];
        vh[at] = (CT) v[r * ks + e];
    });
}
}

extern "C" {

int ns_audio_dts_qk_rope(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t Hq, int64_t Hk, int64_t D, const float* qw, const float* kw,
                         float eps, const float* inv_freq, int64_t p0) {
    NS_TRY
    if (rows <= 0 || S <= 0) return 0;
    if (D % 64 != 0 || D > 256) return ns_fail("ns_audio_dts_qk_rope: heads of 64, 128, 192 or 256");
    qk_rope_t(g, x, xs, rows, S, Hq, Hk, D, qw, kw, eps, inv_freq, p0);
    return 0;
    NS_CATCH
}

int ns_audio_dts_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv,
                      int64_t D, int64_t T, int64_t p0, int causal, int f32, float* out) {
    NS_TRY
    if (G <= 0 || S <= 0) return 0;
    if (D > 128 || D % 2 != 0 || Hq % Hkv != 0) return ns_fail("ns_audio_dts_attn: D <= 128 and even, query heads a multiple of the key heads");
    if (p0 + S > T) return ns_fail("ns_audio_dts_attn: the keys pass the cache");
    // heads of 64 or 128 (every one this engine has) on the sub-group kernel; others the local-memory one
    static const bool plain = std::getenv("NS_DTS_ATTN") && std::strcmp(std::getenv("NS_DTS_ATTN"), "plain") == 0;
    const bool fd = (D == 64 || D == 128) && !plain;
    if (fd) {
        if (f32 && D == 64) attn_fd<float, 4>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, p0, causal, out);
        else if (f32) attn_fd<float, 8>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, p0, causal, out);
        else if (D == 64) attn_fd<half, 4>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, p0, causal, out);
        else attn_fd<half, 8>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, p0, causal, out);
        return 0;
    }
    if (p0 + S > MAXK) return ns_fail("ns_audio_dts_attn: the keys pass 8,192 (heads of 64 / 128 take any length)");
    if (f32) attn_t<float>(g, q, qs, kc, vc, G, S, Hq, Hkv, D, T, p0, causal, out);
    else attn_t<half>(g, q, qs, kc, vc, G, S, Hq, Hkv, D, T, p0, causal, out);
    return 0;
    NS_CATCH
}

int ns_audio_dts_kv_store(ns_gpu* g, const float* k, const float* v, int64_t ks, int64_t G, int64_t S, int64_t Hkv, int64_t D, int64_t T,
                          int64_t p0, int f32, void* kc, void* vc) {
    NS_TRY
    if (G <= 0 || S <= 0) return 0;
    if (p0 + S > T) return ns_fail("ns_audio_dts_kv_store: past the cache");
    if (f32) kv_store_t<float>(g, k, v, ks, G, S, Hkv, D, T, p0, kc, vc);
    else kv_store_t<half>(g, k, v, ks, G, S, Hkv, D, T, p0, kc, vc);
    return 0;
    NS_CATCH
}

int ns_audio_dts_ln_mod(ns_gpu* g, float* x, const float* y, const float* gate, int64_t gstride, int64_t M, int64_t C, int64_t rows_per_group,
                        const float* mod, int64_t mstride, float eps, float* out) {
    NS_TRY
    if (M <= 0) return 0;
    constexpr int WG = 256;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0), grp = r / rows_per_group;
        const int lid = (int) it.get_local_id(0);
        float* xr = x + r * C;
        float s = 0.0f;
        if (y) {
            // the gated residual first (each lane its own features: no barrier)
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
        for (int64_t c = lid; c < C; c += WG) out[r * C + c] = (xr[c] - mean) * inv * (1.0f + scl[c]) + sh[c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_dts_aa_snake(ns_gpu* g, const float* x, int64_t C, int64_t L, const float* log_alpha, const float* log_beta, const float* up,
                          const float* down, int64_t fstride, float* out) {
    NS_TRY
    if (C <= 0 || L <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (C * L)), [=](sycl::id<1> id) {
        const int64_t c = id[0] / L, m = id[0] % L;
        const float* xr = x + c * L;
        const float* fu = up + c * fstride;
        const float* fd = down + c * fstride;
        const float a = sycl::exp(log_alpha[c]), ib = 1.0f / (sycl::exp(log_beta[c]) + 1e-9f);
        // out[m] = sum_j fd[j] y[2m + j - 11], y at index < 0 the first sample y[0] (replicate)
        float acc = 0.0f;
        for (int j = 0; j < 12; ++j) {
            int64_t n = 2 * m + j - 11;
            if (n < 0) n = 0;
            // y[n] = 2 sum_i x[i] fu[n - 2i], 0 <= n - 2i < 12, i < L
            float u = 0.0f;
            const int64_t ihi = n / 2;
            for (int64_t i = ihi; i >= 0 && n - 2 * i < 12; --i) {
                if (i < L) u += xr[i] * fu[n - 2 * i];
            }
            u *= 2.0f;
            const float sn = sycl::sin(u * a);
            acc += fd[j] * (u + ib * sn * sn);
        }
        out[id[0]] = acc;
    });
    return 0;
    NS_CATCH
}

int ns_audio_dts_lstm_step(ns_gpu* g, const float* gx, const float* whh, int64_t H, const float* h_prev, float* c, float* h_out) {
    NS_TRY
    if (H <= 0) return 0;
    constexpr int WG = 4 * SG;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> gates(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) H * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int64_t u = it.get_group(0);
            const int gate = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int64_t row = gate * H + u;
            float s = 0.0f;
            if (h_prev) {
                const float* w = whh + row * H;
                for (int64_t k = lane; k < H; k += SG) s += w[k] * h_prev[k];
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            if (lane == 0) gates[gate] = s + gx[row];
            sycl::group_barrier(it.get_group());
            if (it.get_local_id(0) == 0) {
                const float ig = 1.0f / (1.0f + sycl::exp(-gates[0]));
                const float fg = 1.0f / (1.0f + sycl::exp(-gates[1]));
                const float gg = sycl::tanh(gates[2]);
                const float og = 1.0f / (1.0f + sycl::exp(-gates[3]));
                const float cn = fg * (h_prev ? c[u] : 0.0f) + ig * gg;
                c[u] = cn;
                h_out[u] = og * sycl::tanh(cn);
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_audio_dts_clamp(ns_gpu* g, float* x, int64_t n, float lo, float hi) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { x[i] = sycl::fmin(sycl::fmax(x[i], lo), hi); });
    return 0;
    NS_CATCH
}

}
