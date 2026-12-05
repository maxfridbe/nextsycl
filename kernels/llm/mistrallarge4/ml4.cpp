// ml4.cpp: the mistrallarge4 engine's bring-up kernels (ml4.h). Plain and exact: float32 arithmetic; nothing here is
// tuned yet (a tuned kernel goes in this engine's silo, kernels/llm/mistrallarge4/silo: CONTRIBUTING rule 6).
#include "ns.h"
#include "ns_internal.hpp"
#include "ml4.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

namespace {

// ggml's rope_yarn_ramp (ggml-cpu ops.cpp)
inline float ml4_ramp(float low, float high, int i0) {
    const float y = ((float) (i0 / 2) - low) / sycl::fmax(0.001f, high - low);
    return 1.0f - sycl::fmin(1.0f, sycl::fmax(0.0f, y));
}

// cos and sin of pair i0 (of n_dims) at position p: ggml's rope cache (the angle by repeated products, as it does),
// the pair's frequency factor dividing the extrapolated angle (ggml_rope_ext's freq_factors), then YaRN's mix
inline void ml4_cs(float p, int i0, int n_dims, float freq_base, float freq_scale, float ext_factor, float mscale, float corr0, float corr1,
                   float ff, float& c, float& s) {
    const float theta_scale = sycl::pow(freq_base, -2.0f / (float) n_dims);
    float theta_base = p;
    for (int k = 0; k < i0 / 2; ++k) theta_base *= theta_scale;
    const float theta_extrap = theta_base / ff;
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = ml4_ramp(corr0, corr1, i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
    }
    c = sycl::cos(theta) * mscale;
    s = sycl::sin(theta) * mscale;
}

// a float's order as an unsigned key: larger floats, larger keys
inline uint32_t ml4_key(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int WG = 256;
// the most latent values a work-item of ns_llm_mistrallarge4_mla_attend accumulates (L <= WG * LMAX)
constexpr int LMAX = 4;
constexpr int64_t DMAX = 1024;

}  // namespace

extern "C" {

int ns_llm_mistrallarge4_rope(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t row, int64_t head, int64_t off, int64_t n_dims, int64_t pos0,
                              float freq_base, float freq_scale, float ext_factor, float mscale, float corr0, float corr1, const float* ff,
                              float* out, int64_t out_row, int64_t out_head) {
    NS_TRY
    if (n_dims % 2 != 0) return ns_fail("ns_llm_mistrallarge4_rope: an even rotated width");
    if (T <= 0 || H <= 0 || n_dims == 0) return 0;
    const int64_t pairs = n_dims / 2;
    g->q.parallel_for(sycl::range<3>((size_t) T, (size_t) H, (size_t) pairs), [=](sycl::id<3> id) {
        const int64_t t = id[0], h = id[1], i = id[2];
        const int i0 = (int) (2 * i);
        float c, s;
        ml4_cs((float) (pos0 + t), i0, (int) n_dims, freq_base, freq_scale, ext_factor, mscale, corr0, corr1, ff ? ff[i] : 1.0f, c, s);
        float* v = x + t * row + h * head + off + i0;
        const float x0 = v[0], x1 = v[1];
        const float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
        v[0] = y0;
        v[1] = y1;
        if (out) {
            float* o = out + t * out_row + h * out_head + i0;
            o[0] = y0;
            o[1] = y1;
        }
    });
    return 0;
    NS_CATCH
}

int ns_llm_mistrallarge4_kv_store(ns_gpu* g, const float* kv, const float* w, float eps, uint16_t* cache, int64_t T, int64_t L, int64_t R,
                                  int64_t pos0, float freq_base, float freq_scale, float ext_factor, float mscale, float corr0, float corr1,
                                  const float* ff) {
    NS_TRY
    if (R % 2 != 0) return ns_fail("ns_llm_mistrallarge4_kv_store: an even rotated width");
    if (T <= 0) return 0;
    sycl::half* c16 = reinterpret_cast<sycl::half*>(cache);
    g->q.parallel_for(sycl::nd_range<1>((size_t) T * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t t = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const float* xr = kv + t * (L + R);
        float ss = 0.f;
        for (int64_t i = lid; i < L; i += WG) ss += xr[i] * xr[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float inv = 1.f / sycl::sqrt(ss / (float) L + eps);
        sycl::half* o = c16 + (pos0 + t) * (L + R);
        for (int64_t i = lid; i < L; i += WG) o[i] = (sycl::half) (xr[i] * inv * w[i]);
        for (int64_t i = lid; i < R / 2; i += WG) {
            const int i0 = (int) (2 * i);
            float c, s;
            ml4_cs((float) (pos0 + t), i0, (int) R, freq_base, freq_scale, ext_factor, mscale, corr0, corr1, ff ? ff[i] : 1.0f, c, s);
            const float x0 = xr[L + i0], x1 = xr[L + i0 + 1];
            o[L + i0] = (sycl::half) (x0 * c - x1 * s);
            o[L + i0 + 1] = (sycl::half) (x0 * s + x1 * c);
        }
    });
    return 0;
    NS_CATCH
}

int ns_llm_mistrallarge4_ssmax(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t D, int64_t row, const float* s, const float* b, int64_t pos0) {
    NS_TRY
    if (T <= 0 || H <= 0 || D <= 0) return 0;
    g->q.parallel_for(sycl::range<3>((size_t) T, (size_t) H, (size_t) D), [=](sycl::id<3> id) {
        const int64_t t = id[0], h = id[1], d = id[2];
        const float m = s[h] * sycl::log((float) (pos0 + t + 1)) + b[h];
        x[t * row + h * D + d] *= m;
    });
    return 0;
    NS_CATCH
}

int ns_llm_mistrallarge4_mla_attend(ns_gpu* g, const float* q, const uint16_t* cache, float* u, int64_t T, int64_t H, int64_t L, int64_t D,
                                    int64_t pos0, float scale, const uint32_t* bits, int64_t nw) {
    NS_TRY
    if (D > DMAX || L > WG * LMAX || L > D) return ns_fail("ns_llm_mistrallarge4_mla_attend: a cache row of at most 1024 values, a latent of at most 1024");
    if (T <= 0 || H <= 0) return 0;
    const sycl::half* c16 = reinterpret_cast<const sycl::half*>(cache);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>((size_t) D), h);
        sycl::local_accessor<float, 1> ps(sycl::range<1>(WG), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * H) * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t th = it.get_group(0), t = th / H;
            const int lid = (int) it.get_local_id(0);
            const float* qr = q + th * D;
            for (int64_t i = lid; i < D; i += WG) qs[i] = qr[i];
            sycl::group_barrier(it.get_group());
            const int64_t n = pos0 + t + 1;
            const uint32_t* br = bits ? bits + t * nw : nullptr;
            float m = -INFINITY, l = 0.f;
            float acc[LMAX];
#pragma unroll
            for (int k = 0; k < LMAX; ++k) acc[k] = 0.f;
            for (int64_t j0 = 0; j0 < n; j0 += WG) {
                const int64_t j = j0 + lid;
                float sc = -INFINITY;
                if (j < n && (!br || ((br[j >> 5] >> (j & 31)) & 1u))) {
                    const sycl::half* cr = c16 + j * D;
                    float dot = 0.f;
                    for (int64_t i = 0; i < D; ++i) dot += qs[i] * (float) cr[i];
                    sc = dot * scale;
                }
                const float tmax = sycl::reduce_over_group(it.get_group(), sc, sycl::maximum<float>());
                if (tmax == -INFINITY) continue;   // the whole tile left out (uniform across the group)
                const float nm = sycl::fmax(m, tmax);
                const float p = sc == -INFINITY ? 0.f : sycl::exp(sc - nm);
                ps[lid] = p;
                const float tsum = sycl::reduce_over_group(it.get_group(), p, sycl::plus<float>());
                const float corr = m == -INFINITY ? 0.f : sycl::exp(m - nm);
                l = l * corr + tsum;
                m = nm;
                sycl::group_barrier(it.get_group());
                const int64_t jn = sycl::min((int64_t) WG, n - j0);
#pragma unroll
                for (int k = 0; k < LMAX; ++k) {
                    const int64_t d = lid + (int64_t) k * WG;
                    if (d >= L) break;
                    float a = acc[k] * corr;
                    for (int64_t jj = 0; jj < jn; ++jj) {
                        const float pj = ps[jj];
                        if (pj != 0.f) a += pj * (float) c16[(j0 + jj) * D + d];
                    }
                    acc[k] = a;
                }
                sycl::group_barrier(it.get_group());
            }
            float* ur = u + th * L;
#pragma unroll
            for (int k = 0; k < LMAX; ++k) {
                const int64_t d = lid + (int64_t) k * WG;
                if (d < L) ur[d] = l > 0.f ? acc[k] / l : 0.f;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_llm_mistrallarge4_softmax_sel(ns_gpu* g, float* S, int64_t R, int64_t H, int64_t NC, const int32_t* n, float scale, const uint32_t* bits,
                                     int64_t nw) {
    NS_TRY
    if (R <= 0 || H <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (R * H) * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t rh = it.get_group(0), r = rh / H;
        float* row = S + rh * NC;
        const int64_t m = n[r];
        const uint32_t* br = bits ? bits + r * nw : nullptr;
        const int lid = (int) it.get_local_id(0);
        auto keep = [&](int64_t i) { return i < m && (!br || ((br[i >> 5] >> (i & 31)) & 1u)); };
        float mx = -INFINITY;
        for (int64_t i = lid; i < m; i += WG)
            if (keep(i)) mx = sycl::fmax(mx, row[i] * scale);
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        float sum = 0.f;
        for (int64_t i = lid; i < m; i += WG)
            if (keep(i)) sum += sycl::exp(row[i] * scale - mx);
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        for (int64_t i = lid; i < NC; i += WG) row[i] = keep(i) && sum > 0.f ? sycl::exp(row[i] * scale - mx) / sum : 0.f;
    });
    return 0;
    NS_CATCH
}

int ns_llm_mistrallarge4_idx_score(ns_gpu* g, const float* q, const uint16_t* k, const float* w, float wscale, float* score, int64_t T, int64_t HI,
                                   int64_t DI, int64_t pos0, int64_t nc, int64_t ld) {
    NS_TRY
    constexpr int HMAX = 64, CH = 32;
    if (HI > HMAX || DI % CH != 0 || HI * DI > 8192) return ns_fail("ns_llm_mistrallarge4_idx_score: at most 64 heads, a head a multiple of 32, 8192 values a row");
    if (T <= 0 || nc <= 0) return 0;
    const sycl::half* k16 = reinterpret_cast<const sycl::half*>(k);
    const int64_t tiles = (nc + WG - 1) / WG;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>((size_t) (HI * DI)), h);
        sycl::local_accessor<float, 1> ws(sycl::range<1>(HMAX), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) tiles * WG), sycl::range<2>(1, WG)), [=](sycl::nd_item<2> it) {
            const int64_t t = it.get_group(0);
            const int lid = (int) it.get_local_id(1);
            for (int64_t i = lid; i < HI * DI; i += WG) qs[i] = q[t * HI * DI + i];
            for (int64_t i = lid; i < HI; i += WG) ws[i] = w[t * HI + i];
            sycl::group_barrier(it.get_group());
            const int64_t j = it.get_global_id(1);
            if (j >= nc) return;
            if (j >= pos0 + t + 1) {
                score[t * ld + j] = -INFINITY;
                return;
            }
            float part[HMAX];
            for (int hh = 0; hh < HMAX; ++hh) part[hh] = 0.f;
            const sycl::half* kr = k16 + j * DI;
            for (int64_t d0 = 0; d0 < DI; d0 += CH) {
                float kk[CH];
#pragma unroll
                for (int i = 0; i < CH; ++i) kk[i] = (float) kr[d0 + i];
                for (int64_t hh = 0; hh < HI; ++hh) {
                    float s = 0.f;
#pragma unroll
                    for (int i = 0; i < CH; ++i) s += qs[hh * DI + d0 + i] * kk[i];
                    part[hh] += s;
                }
            }
            float sc = 0.f;
            for (int64_t hh = 0; hh < HI; ++hh) sc += sycl::fmax(part[hh], 0.f) * ws[hh];
            score[t * ld + j] = sc * wscale;
        });
    });
    return 0;
    NS_CATCH
}

int ns_llm_mistrallarge4_topk_bits(ns_gpu* g, const float* score, int64_t ld, const int32_t* n, int64_t T, int64_t K, uint32_t* bits, int64_t nw) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<uint32_t, 1> ties(sycl::range<1>(WG), h);
        sycl::local_accessor<uint32_t, 1> sel(sycl::range<1>(3), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* sr = score + t * ld;
            uint32_t* br = bits + t * nw;
            const int64_t m = sycl::min((int64_t) n[t], nw * 32);
            // the words a work-item writes: a contiguous run of them
            const int64_t cw = (nw + WG - 1) / WG;
            const int64_t w0 = sycl::min((int64_t) lid * cw, nw), w1 = sycl::min(w0 + cw, nw);
            if (m <= K) {
                for (int64_t wd = w0; wd < w1; ++wd) {
                    const int64_t lo = wd * 32;
                    br[wd] = lo + 32 <= m ? 0xffffffffu : (lo >= m ? 0u : ((1u << (m - lo)) - 1u));
                }
                return;
            }
            // the K-th largest key, 8 bits at a time from the top (a histogram a pass)
            uint32_t prefix = 0, mask = 0, remaining = (uint32_t) K;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = lid; i < 256; i += WG) hist[i] = 0;
                sycl::group_barrier(it.get_group());
                for (int64_t j = lid; j < m; j += WG) {
                    const uint32_t key = ml4_key(sr[j]);
                    if ((key & mask) == prefix) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                            a(hist[(key >> shift) & 255u]);
                        a.fetch_add(1u);
                    }
                }
                sycl::group_barrier(it.get_group());
                if (lid == 0) {
                    uint32_t cum = 0, b = 0;
                    for (int bin = 255; bin >= 0; --bin) {
                        if (cum + hist[bin] >= remaining) {
                            b = (uint32_t) bin;
                            break;
                        }
                        cum += hist[bin];
                    }
                    sel[0] = b;
                    sel[1] = remaining - cum;
                }
                sycl::group_barrier(it.get_group());
                prefix |= sel[0] << shift;
                mask |= 255u << shift;
                remaining = sel[1];
                sycl::group_barrier(it.get_group());
            }
            // prefix is the K-th largest key; `remaining` of the keys equal to it are taken, the lowest positions first
            uint32_t own = 0;
            for (int64_t j = w0 * 32; j < sycl::min(w1 * 32, m); ++j) own += ml4_key(sr[j]) == prefix ? 1u : 0u;
            ties[lid] = own;
            sycl::group_barrier(it.get_group());
            uint32_t before = 0;
            for (int i = 0; i < lid; ++i) before += ties[i];
            for (int64_t wd = w0; wd < w1; ++wd) {
                uint32_t word = 0;
                for (int b = 0; b < 32; ++b) {
                    const int64_t j = wd * 32 + b;
                    if (j >= m) break;
                    const uint32_t key = ml4_key(sr[j]);
                    bool on = key > prefix;
                    if (key == prefix) {
                        on = before < remaining;
                        ++before;
                    }
                    if (on) word |= 1u << b;
                }
                br[wd] = word;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_llm_mistrallarge4_softcap(ns_gpu* g, float* x, int64_t n, float cap) {
    NS_TRY
    if (n <= 0 || cap <= 0.f) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { x[id[0]] = cap * sycl::tanh(x[id[0]] / cap); });
    return 0;
    NS_CATCH
}

}  // extern "C"
