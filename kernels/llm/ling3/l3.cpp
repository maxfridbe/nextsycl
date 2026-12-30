// l3.cpp: the ling3 engine's bring-up kernels (l3.h). Plain and exact: float32 arithmetic, one work-item a value (the
// indexer's pooled keys: a work-group a row).
#include "ns.h"
#include "ns_internal.hpp"
#include "l3.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

extern "C" {

int ns_llm_ling3_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float limit) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const float a = gate[id[0]];
        float s = a / (1.f + sycl::exp(-a));
        float u = up[id[0]];
        if (limit > 1e-6f) {
            s = sycl::fmin(s, limit);
            u = sycl::fmin(sycl::fmax(u, -limit), limit);
        }
        out[id[0]] = s * u;
    });
    return 0;
    NS_CATCH
}

int ns_llm_ling3_head_gate(ns_gpu* g, float* out, const float* gate, int64_t T, int64_t H, int64_t V) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * H * V)), [=](sycl::id<1> id) {
        const int64_t i = id[0], th = i / V;
        out[i] *= 1.f / (1.f + sycl::exp(-gate[th]));
    });
    return 0;
    NS_CATCH
}

int ns_llm_ling3_scatter_rank(ns_gpu* g, float* ys, const float* eo, const int32_t* tok, const float* w, const int32_t* rank, int64_t n, int64_t C,
                              int64_t plane) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (n * C)), [=](sycl::id<1> id) {
        const int64_t k = id[0], i = k / C, j = k % C;
        ys[(int64_t) rank[i] * plane + (int64_t) tok[i] * C + j] = w[i] * eo[k];
    });
    return 0;
    NS_CATCH
}

int ns_llm_ling3_moe_sum(ns_gpu* g, const float* ys, int64_t used, const float* sh, const float* res, float* y, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    if (used < 1 || used > 64) return ns_fail("ns_llm_ling3_moe_sum: 1..64 planes");
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = id[0];
        float s = ys[i];
        for (int64_t r = 1; r < used; ++r) s += ys[r * n + i];
        s += sh[i];
        y[i] = s + res[i];
    });
    return 0;
    NS_CATCH
}

int ns_llm_ling3_pool_keys(ns_gpu* g, float* pooled, const float* w, const float* b, int64_t j0, int64_t n, int64_t D, int64_t n_rot, int64_t kpool,
                           float eps, float freq_base) {
    NS_TRY
    if (n <= 0) return 0;
    if (D > 1024 || n_rot > D || n_rot % 2 != 0) return ns_fail("ns_llm_ling3_pool_keys: keys of at most 1024 values, an even rotated part within them");
    constexpr int WG = 128;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> y(sycl::range<1>((size_t) D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t j = j0 + (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            float* x = pooled + j * D;
            float s = 0.f;
            for (int64_t c = lid; c < D; c += WG) s += x[c];
            const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) D;
            float v = 0.f;
            for (int64_t c = lid; c < D; c += WG) v += (x[c] - mean) * (x[c] - mean);
            const float var = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / (float) D;
            const float inv = 1.f / sycl::sqrt(var + eps);
            for (int64_t c = lid; c < D; c += WG) y[c] = (x[c] - mean) * inv * w[c] + b[c];
            sycl::group_barrier(it.get_group());
            const float p = (float) (kpool * j);
            const float theta_scale = sycl::pow(freq_base, -2.0f / (float) n_rot);
            for (int64_t c = lid; c < D; c += WG) {
                if (c < n_rot) {
                    const int64_t i = c / 2;
                    float theta = p;
                    for (int64_t k = 0; k < i; ++k) theta *= theta_scale;
                    const float cs = sycl::cos(theta), sn = sycl::sin(theta);
                    const float x0 = y[2 * i], x1 = y[2 * i + 1];
                    x[c] = c % 2 == 0 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
                } else {
                    x[c] = y[c];
                }
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
