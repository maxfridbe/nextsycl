// qil.cpp: the Qwen-Image-Layered engine's own small kernels - what the shared diffusion kernels (nsd) do not have: the VAE's
// activation, upsampling and padding, the attention softmax, the half / float conversions and the picture's bytes. Elementwise, on
// the GPU's queue.
#include "ns.h"
#include "ns_internal.hpp"
#include "qil.h"

#include <sycl/sycl.hpp>
#include <limits>

namespace {
using half = sycl::half;
}

extern "C" {

int ns_image_qil_quant_rows(ns_gpu* g, const float* w, int64_t N, int64_t K, int8_t* q, float* scale) {
    NS_TRY
    constexpr int WG = 256;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) N * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const size_t r = it.get_group(0);
        const int64_t l = (int64_t) it.get_local_id(0);
        const float* row = w + r * K;
        float m = 0.0f;
        for (int64_t i = l; i < K; i += WG) m = sycl::fmax(m, sycl::fabs(row[i]));
        const float s = sycl::fmax(sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>()) / 127.0f, 1e-30f);
        for (int64_t i = l; i < K; i += WG) q[r * K + i] = (int8_t) sycl::clamp(sycl::rint(row[i] / s), -127.0f, 127.0f);
        if (l == 0) scale[r] = s;
    });
    return 0;
    NS_CATCH
}

int ns_image_qil_softmax_rows(ns_gpu* g, const float* x, int64_t M, int64_t N, float scale, void* out) {
    NS_TRY
    constexpr int WG = 256;
    half* o = (half*) out;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const size_t r = it.get_group(0);
        const int64_t l = (int64_t) it.get_local_id(0);
        const float* row = x + r * N;
        float m = -std::numeric_limits<float>::infinity();
        for (int64_t i = l; i < N; i += WG) m = sycl::fmax(m, row[i] * scale);
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float s = 0.0f;
        for (int64_t i = l; i < N; i += WG) s += sycl::exp(row[i] * scale - m);
        const float inv = 1.0f / sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        for (int64_t i = l; i < N; i += WG) o[r * N + i] = (half) (sycl::exp(row[i] * scale - m) * inv);
    });
    return 0;
    NS_CATCH
}

int ns_image_qil_silu(ns_gpu* g, void* x, int64_t n) {
    NS_TRY
    half* p = (half*) x;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float v = (float) p[i];
        p[i] = (half) (v / (1.0f + sycl::exp(-v)));
    });
    return 0;
    NS_CATCH
}

int ns_image_qil_to_half(ns_gpu* g, const float* x, void* out, int64_t n) {
    NS_TRY
    half* o = (half*) out;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { o[i] = (half) x[i]; });
    return 0;
    NS_CATCH
}

int ns_image_qil_to_float(ns_gpu* g, const void* x, float* out, int64_t n) {
    NS_TRY
    const half* p = (const half*) x;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { out[i] = (float) p[i]; });
    return 0;
    NS_CATCH
}

int ns_image_qil_up2(ns_gpu* g, const void* x, int64_t H, int64_t W, int64_t C, void* out) {
    NS_TRY
    const half* s = (const half*) x;
    half* o = (half*) out;
    g->q.parallel_for(sycl::range<3>((size_t) (2 * H), (size_t) (2 * W), (size_t) C), [=](sycl::id<3> id) {
        const size_t y = id[0], xx = id[1], c = id[2];
        o[(y * 2 * W + xx) * C + c] = s[((y / 2) * W + xx / 2) * C + c];
    });
    return 0;
    NS_CATCH
}

int ns_image_qil_to_rgba8(ns_gpu* g, const void* x, int64_t H, int64_t W, uint8_t* rgba) {
    NS_TRY
    const half* s = (const half*) x;
    g->q.parallel_for(sycl::range<1>((size_t) (H * W * 4)), [=](sycl::id<1> i) {
        const float v = sycl::clamp((float) s[i], -1.0f, 1.0f) * 0.5f + 0.5f;
        rgba[i] = (uint8_t) sycl::clamp(sycl::round(v * 255.0f), 0.0f, 255.0f);
    });
    return 0;
    NS_CATCH
}

int ns_image_qil_pad_br(ns_gpu* g, const void* x, int64_t H, int64_t W, int64_t C, void* out) {
    NS_TRY
    const half* xi = (const half*) x;
    half* o = (half*) out;
    const int64_t Wo = W + 1;
    g->q.parallel_for(sycl::range<1>((size_t) ((H + 1) * Wo * C)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % C, xx = (id[0] / C) % Wo, y = id[0] / (C * Wo);
        o[id[0]] = (y < H && xx < W) ? xi[(y * W + xx) * C + c] : (half) 0.0f;
    });
    return 0;
    NS_CATCH
}

}
