// gp.cpp: the Gepard engine's own kernels (gp.h). The language model's attention is 8 query heads of 256 over 2 key
// heads, a few hundred to two thousand positions: scores a work-item each, then a work-group a (row, head) for the
// softmax and the weighted sum (its lanes the output's features, reading the values coalesced). The codec's pieces are
// plain work-item-per-sample kernels.
#include "ns.h"
#include "ns_internal.hpp"
#include "gp.h"

#include <sycl/sycl.hpp>
#include <cmath>

extern "C" {

int64_t ns_audio_gp_attn_scratch(int64_t S, int64_t Hq, int64_t T) {
    return S * Hq * T;
}

int ns_audio_gp_attn(ns_gpu* g, const float* q, const float* gate, int64_t qs, const void* kc, const void* vc, int64_t S, int64_t Hq,
                     int64_t Hkv, int64_t D, int64_t T, int64_t p0, float* part, float* out) {
    NS_TRY
    if (S <= 0) return 0;
    if (D > 256 || D % 32 != 0 || Hkv <= 0 || Hq % Hkv != 0) return ns_fail("ns_audio_gp_attn: D <= 256 (a multiple of 32), query heads a multiple of the key heads");
    if (p0 + S > T) return ns_fail("ns_audio_gp_attn: past the cache's capacity");
    const int64_t G = Hq / Hkv, U = p0 + S;
    const float scale = 1.0f / sycl::sqrt((float) D);
    const sycl::half* k = (const sycl::half*) kc;
    const sycl::half* v = (const sycl::half*) vc;
    // scores: part[(s, h), t] for t < U, -inf past the row's own position
    g->q.parallel_for(sycl::range<1>((size_t) (S * Hq * U)), [=](sycl::id<1> id) {
        const int64_t t = id[0] % U, sh = id[0] / U, h = sh % Hq, s = sh / Hq;
        float* row = part + sh * T;
        if (t > p0 + s) {
            row[t] = -INFINITY;
            return;
        }
        const float* qi = q + s * qs + h * D;
        const sycl::half* kt = k + ((h / G) * T + t) * D;
        float acc = 0.0f;
        for (int64_t d = 0; d < D; ++d) acc += qi[d] * (float) kt[d];
        row[t] = acc * scale;
    });
    // softmax and the weighted sum: a work-group of D lanes a (row, head)
    g->q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (S * Hq * D)), sycl::range<1>((size_t) D)), [=](sycl::nd_item<1> it) {
            const int64_t sh = it.get_group(0), h = sh % Hq, s = sh / Hq, d = it.get_local_id(0);
            const int64_t n = p0 + s + 1;
            float* row = part + sh * T;
            auto grp = it.get_group();
            float mx = -INFINITY;
            for (int64_t t = d; t < n; t += D) mx = sycl::fmax(mx, row[t]);
            mx = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (int64_t t = d; t < n; t += D) {
                const float p = sycl::exp(row[t] - mx);
                row[t] = p;
                sum += p;
            }
            sum = sycl::reduce_over_group(grp, sum, sycl::plus<float>());
            sycl::group_barrier(grp);
            const sycl::half* vh = v + (h / G) * T * D + d;
            float acc = 0.0f;
            for (int64_t t = 0; t < n; ++t) acc += row[t] * (float) vh[t * D];
            const float gt = gate[s * qs + h * D + d];
            out[s * Hq * D + h * D + d] = acc / sum / (1.0f + sycl::exp(-gt));
        });
    });
    return 0;
    NS_CATCH
}

int ns_audio_gp_half_snake(ns_gpu* g, float* x, int64_t C, int64_t L, int64_t snake_c, const float* alpha) {
    NS_TRY
    if (C * L > 0) g->q.parallel_for(sycl::range<1>((size_t) (C * L)), [=](sycl::id<1> id) {
        const int64_t c = id[0] / L;
        const float v = x[id[0]];
        if (c < snake_c) {
            const float a = alpha[c], sn = sycl::sin(a * v);
            x[id[0]] = v + sn * sn / (a + 1e-9f);
        } else {
            x[id[0]] = v >= 0.0f ? v : 0.01f * v;
        }
    });
    return 0;
    NS_CATCH
}

int ns_audio_gp_up(ns_gpu* g, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K, int64_t s, const float* bias,
                   float* out) {
    NS_TRY
    if (Co <= 0 || Ci % Co != 0 || s <= 0) return ns_fail("ns_audio_gp_up: inputs a multiple of the outputs, a stride");
    const int64_t R = Ci / Co, Lo = L * s;
    if (Co * Lo > 0) g->q.parallel_for(sycl::range<1>((size_t) (Co * Lo)), [=](sycl::id<1> id) {
        const int64_t o = id[0] / Lo, j = id[0] % Lo;
        float acc = bias ? bias[o] : 0.0f;
        // the inputs t with 0 <= j - t s < K
        const int64_t t_hi = j / s, t_lo = (j - K + 1 + s - 1) / s;
        for (int64_t t = t_lo < 0 ? 0 : t_lo; t <= t_hi && t < L; ++t) {
            const int64_t tap = j - t * s;
            if (tap < 0 || tap >= K) continue;
            for (int64_t r = 0; r < R; ++r) acc += x[(o * R + r) * L + t] * w[(o * R + r) * K + tap];
        }
        out[id[0]] = acc;
    });
    return 0;
    NS_CATCH
}

int ns_audio_gp_pad_rep(ns_gpu* g, const float* x, int64_t C, int64_t L, int64_t pl, int64_t pr, float* out) {
    NS_TRY
    if (L <= 0) return ns_fail("ns_audio_gp_pad_rep: an empty signal");
    const int64_t W = pl + L + pr;
    if (C * W > 0) g->q.parallel_for(sycl::range<1>((size_t) (C * W)), [=](sycl::id<1> id) {
        const int64_t c = id[0] / W;
        int64_t j = id[0] % W - pl;
        j = j < 0 ? 0 : (j >= L ? L - 1 : j);
        out[id[0]] = x[c * L + j];
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
