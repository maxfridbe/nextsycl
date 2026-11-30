// llama.cpp: the llama-architecture engine's kernels (see llama.h). SYCL only, each behind a C function.
#include "ns.h"
#include "ns_internal.hpp"
#include "llama.h"

#include <sycl/sycl.hpp>

#include <cmath>

extern "C" int ns_llm_llama_rope(ns_gpu* g, float* x, int64_t t, int64_t heads, int64_t hd, int64_t stride, int64_t p0, float theta) {
    NS_TRY
    if (t < 0 || heads <= 0 || hd <= 0 || hd % 2 != 0) return ns_fail("ns_llm_llama_rope: the shape");
    const int64_t half = hd / 2;
    const size_t n = (size_t) (t * heads * half);
    if (n == 0) return 0;
    const float lt = std::log(theta);
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t r = i / (heads * half), rem = i % (heads * half), h = rem / half, j = rem % half;
        const float ang = (float) (p0 + r) * sycl::exp(-2.0f * (float) j / (float) hd * lt);
        const float c = sycl::cos(ang), s = sycl::sin(ang);
        float* p = x + r * stride + h * hd + 2 * j;
        const float a = p[0], b = p[1];
        p[0] = a * c - b * s;
        p[1] = a * s + b * c;
    });
    return 0;
    NS_CATCH
}

extern "C" int ns_llm_llama_kv_store(ns_gpu* g, const float* k, const float* v, int64_t t, int64_t kvw, int64_t p0, uint16_t* kc, uint16_t* vc) {
    NS_TRY
    const size_t n = (size_t) (t * kvw);
    if (n == 0) return 0;
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t r = i / kvw, c = i % kvw;
        reinterpret_cast<sycl::half*>(kc)[(p0 + r) * kvw + c] = (sycl::half) k[i];
        reinterpret_cast<sycl::half*>(vc)[(p0 + r) * kvw + c] = (sycl::half) v[i];
    });
    return 0;
    NS_CATCH
}

extern "C" int ns_llm_llama_attn(ns_gpu* g, const float* q, int64_t q_stride, const uint16_t* kc, const uint16_t* vc, int64_t t, int64_t hq, int64_t hk, int64_t d,
                                 int64_t p0, float* out) {
    NS_TRY
    if (t <= 0) return 0;
    if (hk <= 0 || hq % hk != 0 || d > 256 || d % 2 != 0) return ns_fail("ns_llm_llama_attn: the head shape");
    if (p0 + t > 8192) return ns_fail("ns_llm_llama_attn: a context past 8192 positions");
    const int64_t kvw = hk * d, rep = hq / hk;
    const int WG = 128;
    const float scale = 1.0f / std::sqrt((float) d);
    const size_t slm = (size_t) (p0 + t);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(slm), h);
        sycl::local_accessor<float, 1> qs(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (t * hq) * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
            auto grp = it.get_group();
            const int64_t wg = (int64_t) it.get_group(0);
            const int64_t r = wg / hq, head = wg % hq, kh = head / rep;
            const int tid = (int) it.get_local_id(0);
            const int64_t n = p0 + r + 1;
            const sycl::half* K = reinterpret_cast<const sycl::half*>(kc) + kh * d;
            const sycl::half* V = reinterpret_cast<const sycl::half*>(vc) + kh * d;
            for (int i = tid; i < d; i += WG) qs[i] = q[r * q_stride + head * d + i];
            sycl::group_barrier(grp);
            float mx = -INFINITY;
            for (int64_t j = tid; j < n; j += WG) {
                float a = 0.0f;
                const sycl::half* kr = K + j * kvw;
                for (int i = 0; i < d; i++) a += qs[i] * (float) kr[i];
                a *= scale;
                sc[j] = a;
                mx = sycl::fmax(mx, a);
            }
            mx = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (int64_t j = tid; j < n; j += WG) {
                const float e = sycl::exp(sc[j] - mx);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(grp, sum, sycl::plus<float>());
            sycl::group_barrier(grp);
            const float inv = 1.0f / sum;
            for (int i = tid; i < d; i += WG) {
                float a = 0.0f;
                for (int64_t j = 0; j < n; j++) a += sc[j] * (float) V[j * kvw + i];
                out[r * hq * d + head * d + i] = a * inv;
            }
        });
    });
    return 0;
    NS_CATCH
}

extern "C" int ns_llm_llama_swiglu(ns_gpu* g, float* gate, const float* up, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const float x = gate[id];
        gate[id] = x / (1.0f + sycl::exp(-x)) * up[id];
    });
    return 0;
    NS_CATCH
}
