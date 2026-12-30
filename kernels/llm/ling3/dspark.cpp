// dspark.cpp: the ling3 engine's kernels for Ling-3.3's DSpark drafter (dspark.h). Plain float32 arithmetic, a work-group
// a row, as the deepseek2 engine's latent rows (ns_ds2_kv_store) are made - only the row a position lands in differs.
#include "ns.h"
#include "ns_internal.hpp"
#include "dspark.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

extern "C" {

int ns_llm_ling3_ds_ring_store(ns_gpu* g, const float* kv, const float* w, float eps, uint16_t* ring, int64_t T, int64_t L, int64_t R, int64_t pos0,
                               int64_t cap, float freq_base) {
    NS_TRY
    if (R % 2 != 0) return ns_fail("ns_llm_ling3_ds_ring_store: an even rotated width");
    if (cap <= 0 || pos0 < 0) return ns_fail("ns_llm_ling3_ds_ring_store: a ring of no slots or a negative position");
    if (T <= 0) return 0;
    constexpr int WG = 256;
    sycl::half* r16 = reinterpret_cast<sycl::half*>(ring);
    g->q.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t t = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const int64_t p = pos0 + t;
        const float* xr = kv + t * (L + R);
        float ss = 0.f;
        for (int64_t i = lid; i < L; i += WG) ss += xr[i] * xr[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float inv = 1.f / sycl::sqrt(ss / (float) L + eps);
        sycl::half* o0 = r16 + (p % cap) * (L + R);
        sycl::half* o1 = o0 + cap * (L + R);
        for (int64_t i = lid; i < L; i += WG) {
            const sycl::half v = (sycl::half) (xr[i] * inv * w[i]);
            o0[i] = v;
            o1[i] = v;
        }
        const float theta_scale = sycl::pow(freq_base, -2.0f / (float) R);
        for (int64_t i = lid; i < R / 2; i += WG) {
            const int i0 = (int) (2 * i);
            float theta = (float) p;
            for (int k = 0; k < i0 / 2; ++k) theta *= theta_scale;
            const float c = sycl::cos(theta), s = sycl::sin(theta);
            const float x0 = xr[L + i0], x1 = xr[L + i0 + 1];
            const sycl::half y0 = (sycl::half) (x0 * c - x1 * s), y1 = (sycl::half) (x0 * s + x1 * c);
            o0[L + i0] = y0;
            o0[L + i0 + 1] = y1;
            o1[L + i0] = y0;
            o1[L + i0 + 1] = y1;
        }
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
