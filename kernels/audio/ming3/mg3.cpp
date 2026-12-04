// mg3.cpp: the Ming-3.0-tts engine's own kernels (mg3.h): the decode's product for any K, attention with 64-wide heads
// (cached, or a window of keys), the cache's store, the vocoder head's spectrum, the flow transformer's input rows.
// Sub-groups of 16 (Xe2's native width); the product follows the MiniMax Music engine's (mm3_gemv, a copy: that one takes
// K a multiple of 256 and is not touched).
#include "ns.h"
#include "ns_internal.hpp"
#include "mg3.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <limits>

namespace {
using half = sycl::half;
constexpr int SG = 16;

// out rows: each sub-group R output rows; a lane takes V features at a time of a row (vectors of half) when K is a multiple
// of SG * V, else one at a time
template <bool VEC>
void gemv(sycl::queue& q, const float* x, int M, int64_t K, const half* w, int64_t N, const float* bias, float* out, int64_t ldo, bool acc) {
    constexpr int NSG = 8, R = 2, MM = 8, V = 8;
    const int64_t groups = (N + NSG * R - 1) / (NSG * R);
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) groups * SG * NSG), sycl::range<1>(SG * NSG)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t n0 = ((int64_t) it.get_group(0) * NSG + sg.get_group_linear_id()) * R;
        float a[MM][R];
#pragma unroll
        for (int m = 0; m < MM; ++m)
#pragma unroll
            for (int r = 0; r < R; ++r) a[m][r] = 0.0f;
        if constexpr (VEC) {
            for (int64_t k = (int64_t) lane * V; k < K; k += SG * V) {
                float wf[R][V];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int64_t n = n0 + r < N ? n0 + r : N - 1;
                    const sycl::vec<half, V> wv = *reinterpret_cast<const sycl::vec<half, V>*>(w + n * K + k);
#pragma unroll
                    for (int i = 0; i < V; ++i) wf[r][i] = (float) wv[i];
                }
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    if (m < M) {
                        float xv[V];
#pragma unroll
                        for (int i = 0; i < V; ++i) xv[i] = x[(int64_t) m * K + k + i];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            float s = 0.0f;
#pragma unroll
                            for (int i = 0; i < V; ++i) s += wf[r][i] * xv[i];
                            a[m][r] += s;
                        }
                    }
                }
            }
        } else {
            for (int64_t k = lane; k < K; k += SG) {
                float wf[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int64_t n = n0 + r < N ? n0 + r : N - 1;
                    wf[r] = (float) w[n * K + k];
                }
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    if (m < M) {
                        const float xv = x[(int64_t) m * K + k];
#pragma unroll
                        for (int r = 0; r < R; ++r) a[m][r] += wf[r] * xv;
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            if (m < M) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float s = sycl::reduce_over_group(sg, a[m][r], sycl::plus<float>());
                    const int64_t n = n0 + r;
                    if (lane == 0 && n < N) {
                        const float v = s + (bias ? bias[n] : 0.0f);
                        float* o = out + m * ldo + n;
                        *o = acc ? *o + v : v;
                    }
                }
            }
        }
    });
}
}  // namespace

extern "C" {

int ns_audio_mg3_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo,
                      int acc) {
    NS_TRY
    if (M <= 0 || N <= 0) return 0;
    if (M > 8) return ns_fail("ns_audio_mg3_gemv: at most 8 rows");
    if (K % 128 == 0) gemv<true>(g->q, x, (int) M, K, (const half*) w, N, bias, out, ldo, acc != 0);
    else gemv<false>(g->q, x, (int) M, K, (const half*) w, N, bias, out, ldo, acc != 0);
    return 0;
    NS_CATCH
}

// a work-group (64) a (query row, head): the lanes take the keys for the scores, the group's max and sum, then the lanes take
// the features for the weighted values
int ns_audio_mg3_attn(ns_gpu* g, const float* q, int64_t qs, const float* k, const float* v, int64_t khs, int64_t kps, int64_t S, int64_t Hq,
                      int64_t Hkv, int64_t D, int64_t p0, int64_t window, float* out) {
    NS_TRY
    if (S <= 0) return 0;
    if (D > 128 || Hkv <= 0 || Hq % Hkv != 0) return ns_fail("ns_audio_mg3_attn: D <= 128, query heads a multiple of the key heads");
    const int64_t maxk = window > 0 ? std::min<int64_t>(window, p0 + S) : p0 + S;
    if (maxk > 4096) return ns_fail("ns_audio_mg3_attn: at most 4096 keys a query");
    constexpr int WG = 64;
    const int64_t G = Hq / Hkv;
    const float scale = 1.0f / std::sqrt((float) D);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>((size_t) maxk), h);
        sycl::local_accessor<float, 1> ql(sycl::range<1>(128), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (S * Hq) * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int64_t r = gi / Hq, hq = gi % Hq, kh = hq / G;
            const int64_t pos = p0 + r, j1 = pos + 1;
            const int64_t j0 = window > 0 ? std::max<int64_t>(0, j1 - window) : 0;
            const int64_t nk = j1 - j0;
            const float* qi = q + r * qs + hq * D;
            for (int d = lid; d < D; d += WG) ql[d] = qi[d];
            sycl::group_barrier(it.get_group());
            const float* kb = k + kh * khs + j0 * kps;
            float mx = -INFINITY;
            for (int64_t j = lid; j < nk; j += WG) {
                const float* kj = kb + j * kps;
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += ql[d] * kj[d];
                s *= scale;
                sc[j] = s;
                mx = sycl::fmax(mx, s);
            }
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (int64_t j = lid; j < nk; j += WG) {
                const float e = sycl::exp(sc[j] - mx);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            sycl::group_barrier(it.get_group());
            const float* vb = v + kh * khs + j0 * kps;
            float* o = out + r * (Hq * D) + hq * D;
            for (int d = lid; d < D; d += WG) {
                float a = 0.0f;
                for (int64_t j = 0; j < nk; ++j) a += sc[j] * vb[j * kps + d];
                o[d] = a / sum;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_audio_mg3_kv_store(ns_gpu* g, const float* k, const float* v, int64_t ks, int64_t S, int64_t Hkv, int64_t D, int64_t T, int64_t p0,
                          float* kc, float* vc) {
    NS_TRY
    if (S > 0) g->q.parallel_for(sycl::range<1>((size_t) (S * Hkv * D)), [=](sycl::id<1> id) {
        const int64_t s = id[0] / (Hkv * D), kh = (id[0] / D) % Hkv, d = id[0] % D;
        const int64_t dst = (kh * T + p0 + s) * D + d;
        kc[dst] = k[s * ks + kh * D + d];
        vc[dst] = v[s * ks + kh * D + d];
    });
    return 0;
    NS_CATCH
}

int ns_audio_mg3_istft_prep(ns_gpu* g, const float* y, int64_t T, int64_t F, float* x) {
    NS_TRY
    if (T > 0) g->q.parallel_for(sycl::range<1>((size_t) (T * F)), [=](sycl::id<1> id) {
        const int64_t t = id[0] / F, f = id[0] % F;
        const float m = sycl::fmin(sycl::exp(y[t * 2 * F + f]), 100.0f), p = y[t * 2 * F + F + f];
        x[t * 2 * F + f] = m * sycl::cos(p);
        x[t * 2 * F + F + f] = m * sycl::sin(p);
    });
    return 0;
    NS_CATCH
}

int ns_audio_mg3_dit_rows(ns_gpu* g, const float* yc, const float* yu, const float* hist, const float* x, int64_t d, float* out) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>((size_t) (6 * d)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / d, c = id[0] % d;
        const float* src = r == 0 ? yc : r == 3 ? yu : (r % 3 == 1) ? hist : x;
        out[id[0]] = src[c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_mg3_agg_rows(ns_gpu* g, const float* cls, const float* emb, int64_t n, int64_t d, float* out) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) (2 * n * d)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / d, c = id[0] % d;
        out[id[0]] = (r % 2 == 0) ? cls[c] : emb[(r / 2) * d + c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_mg3_add_row(ns_gpu* g, const float* a, const float* b, int64_t n, float* out) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { out[i] = a[i] + b[i]; });
    return 0;
    NS_CATCH
}

}  // extern "C"
