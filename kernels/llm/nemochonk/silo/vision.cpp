// vision.cpp: the nemochonk silo's vision-tower kernels (ncv.h) - NemoChonk's Pixtral-style tower (mistral_inference's
// VisionTransformer: RMS norms, 2-D rotary positions on interleaved pairs, SwiGLU MLPs), the patch merger's gather and the
// adapter's GELU. The products are the shared half / batch GEMMs; these are the steps between. Every kernel's range is
// its arguments' (no loop without a bound).
#include "ns.h"
#include "ns_internal.hpp"
#include "ncv.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

int ns_ncv_bf16_to_f16(ns_gpu* g, uint16_t* x, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const uint32_t bits = (uint32_t) x[id[0]] << 16;
        const sycl::half h = (sycl::half) sycl::bit_cast<float>(bits);
        x[id[0]] = sycl::bit_cast<uint16_t>(h);
    });
    return 0;
    NS_CATCH
}

int ns_ncv_rope(ns_gpu* g, float* qkv, int64_t n, int64_t H, int64_t D, const float* cs, float* kh) {
    NS_TRY
    if (n <= 0) return 0;
    if (D <= 0 || D % 2) return ns_fail("ns_ncv_rope: heads of an odd width");
    const int64_t C = H * D, half = D / 2;
    g->q.parallel_for(sycl::range<2>((size_t) (n * H), (size_t) half), [=](sycl::id<2> id) {
        const int64_t r = id[0] / H, h = id[0] % H, i = id[1];
        float* q = qkv + r * 3 * C + h * D + 2 * i;
        const float* k = qkv + r * 3 * C + C + h * D + 2 * i;
        float* o = kh + (h * n + r) * D + 2 * i;
        const float c = cs[(r * half + i) * 2], s = cs[(r * half + i) * 2 + 1];
        const float q0 = q[0], q1 = q[1];
        q[0] = q0 * c - q1 * s;
        q[1] = q0 * s + q1 * c;
        const float k0 = k[0], k1 = k[1];
        o[0] = k0 * c - k1 * s;
        o[1] = k0 * s + k1 * c;
    });
    return 0;
    NS_CATCH
}

int ns_ncv_heads(ns_gpu* g, const float* ob, int64_t H, int64_t r, int64_t D, float* out) {
    NS_TRY
    if (r <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) r, (size_t) (H * D)), [=](sycl::id<2> id) {
        const int64_t i = id[0], j = id[1], hh = j / D, d = j % D;
        out[i * H * D + j] = ob[(hh * r + i) * D + d];
    });
    return 0;
    NS_CATCH
}

int ns_ncv_softmax_rows(ns_gpu* g, float* x, int64_t rows, int64_t n, float scale) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    constexpr int WG = 256;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) rows * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        float* xr = x + it.get_group(0) * n;
        float m = -INFINITY;
        for (int64_t i = it.get_local_id(0); i < n; i += WG) m = sycl::fmax(m, xr[i] * scale);
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float s = 0.0f;
        for (int64_t i = it.get_local_id(0); i < n; i += WG) {
            const float e = sycl::exp(xr[i] * scale - m);
            xr[i] = e;
            s += e;
        }
        const float inv = 1.0f / sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        for (int64_t i = it.get_local_id(0); i < n; i += WG) xr[i] *= inv;
    });
    return 0;
    NS_CATCH
}

int ns_ncv_swiglu_f16(ns_gpu* g, const float* gu, int64_t rows, int64_t F, uint16_t* out, float* scale) {
    NS_TRY
    if (rows <= 0 || F <= 0) return 0;
    constexpr int WG = 256;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) rows * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const float* gr = gu + r * 2 * F;
        float m = 0.0f;
        for (int64_t j = it.get_local_id(0); j < F; j += WG) {
            const float a = gr[j];
            m = sycl::fmax(m, sycl::fabs(a / (1.0f + sycl::exp(-a)) * gr[F + j]));
        }
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        // the least power of two s with m / s <= 16384 (at most 2^64: a row past that is not finite anyway)
        float s = 1.0f;
        for (int k = 0; k < 64 && m / s > 16384.0f; ++k) s *= 2.0f;
        if (it.get_local_id(0) == 0) scale[r] = s;
        const float inv = 1.0f / s;
        for (int64_t j = it.get_local_id(0); j < F; j += WG) {
            const float a = gr[j];
            out[r * F + j] = sycl::bit_cast<uint16_t>((sycl::half) (a / (1.0f + sycl::exp(-a)) * gr[F + j] * inv));
        }
    });
    return 0;
    NS_CATCH
}

int ns_ncv_add_scaled(ns_gpu* g, float* x, const float* y, const float* scale, int64_t rows, int64_t D) {
    NS_TRY
    if (rows <= 0 || D <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) rows, (size_t) D), [=](sycl::id<2> id) {
        const int64_t i = id[0] * D + id[1];
        x[i] += scale[id[0]] * y[i];
    });
    return 0;
    NS_CATCH
}

int ns_ncv_gelu_tanh(ns_gpu* g, float* y, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const float v = y[id[0]];
        y[id[0]] = 0.5f * v * (1.0f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    });
    return 0;
    NS_CATCH
}

int ns_ncv_merge(ns_gpu* g, const float* x, int64_t gh, int64_t gw, int64_t D, int64_t m, float* out) {
    NS_TRY
    if (m <= 0 || gh % m || gw % m) return ns_fail("ns_ncv_merge: the patch grid is not whole units");
    const int64_t uw = gw / m, units = (gh / m) * uw, K = D * m * m;
    if (units <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) units, (size_t) K), [=](sycl::id<2> id) {
        const int64_t u = id[0], j = id[1], c = j / (m * m), k = j % (m * m);
        const int64_t py = (u / uw) * m + k / m, px = (u % uw) * m + k % m;
        out[u * K + j] = x[(py * gw + px) * D + c];
    });
    return 0;
    NS_CATCH
}
