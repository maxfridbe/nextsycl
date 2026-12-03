// l3.cpp: the ling3 engine's bring-up kernels (l3.h). Plain and exact: float32 arithmetic, one work-item a value.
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

}  // extern "C"
