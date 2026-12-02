// vision.cpp: the minimaxm3 silo's vision-tower kernels (mm3v.h) - MiniMax-M3.1's mmproj (clip.projector_type
// minimax_m3: a CLIP-style ViT of 32 blocks of 1280, 16 heads of 80, with 3-D rotary positions, then a per-patch MLP and a
// 2 x 2 merge MLP to the language model's 6144). The products are the shared half GEMMs; these are the steps between.
// Every kernel's range is its arguments' (no loop without a bound).
#include "ns.h"
#include "ns_internal.hpp"
#include "mm3v.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

int ns_mm3v_supported(int64_t D, int64_t off, int64_t sec) {
    return D > 0 && off >= 0 && sec > 0 && sec % 2 == 0 && off + 2 * sec <= D;
}

int ns_mm3v_bf16_to_f16(ns_gpu* g, uint16_t* x, int64_t n) {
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

int ns_mm3v_bias_act(ns_gpu* g, float* y, const float* b, int64_t rows, int64_t N, int act) {
    NS_TRY
    if (rows <= 0 || N <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0];
        float v = y[i] + (b ? b[i % N] : 0.0f);
        // GELU, erf form (ggml_gelu_erf, torch's nn.GELU())
        if (act == 1) v = 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865476f));
        y[i] = v;
    });
    return 0;
    NS_CATCH
}

int ns_mm3v_rope(ns_gpu* g, float* qkv, int64_t n, int64_t H, int64_t D, int64_t off, int64_t sec, const float* cs, float* kh) {
    NS_TRY
    if (n <= 0) return 0;
    if (!ns_mm3v_supported(D, off, sec)) return ns_fail("ns_mm3v_rope: the turned sections do not fit the head");
    const int64_t C = H * D, half = sec / 2;
    g->q.parallel_for(sycl::range<2>((size_t) (n * H), (size_t) D), [=](sycl::id<2> id) {
        const int64_t r = id[0] / H, h = id[0] % H, d = id[1];
        float* q = qkv + r * 3 * C + h * D;
        const float* k = qkv + r * 3 * C + C + h * D;
        float* o = kh + (h * n + r) * D;
        if (d < off || d >= off + 2 * sec) {
            o[d] = k[d];
            return;
        }
        const int64_t s = (d - off) / sec, j = (d - off) % sec;
        if (j >= half) return;  // the pair's first value turns both
        const int64_t a = off + s * sec + j, b = a + half;
        const float c = cs[((r * 2 + s) * half + j) * 2], sn = cs[((r * 2 + s) * half + j) * 2 + 1];
        const float q0 = q[a], q1 = q[b];
        q[a] = q0 * c - q1 * sn;
        q[b] = q0 * sn + q1 * c;
        const float k0 = k[a], k1 = k[b];
        o[a] = k0 * c - k1 * sn;
        o[b] = k0 * sn + k1 * c;
    });
    return 0;
    NS_CATCH
}

int ns_mm3v_heads(ns_gpu* g, const float* ob, int64_t H, int64_t r, int64_t D, float* out) {
    NS_TRY
    if (r <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) r, (size_t) (H * D)), [=](sycl::id<2> id) {
        const int64_t i = id[0], j = id[1], hh = j / D, d = j % D;
        out[i * H * D + j] = ob[(hh * r + i) * D + d];
    });
    return 0;
    NS_CATCH
}

int ns_mm3v_softmax_rows(ns_gpu* g, float* x, int64_t rows, int64_t n, float scale) {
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
