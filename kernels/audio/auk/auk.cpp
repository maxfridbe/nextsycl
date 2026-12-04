// auk.cpp: the AuK engine's own kernels (auk.h): what its flow transformer, its audio encoder's front end and its
// BigVGAN decoder need beyond the shared diffusion kernels (products, norms, rotary positions, attention) and the
// MiniMax Music engine's convolutions. Sequences are a few hundred rows of 1536 features and the decoder's signals
// are channels x a few hundred thousand samples, so these are plain work-group-per-row or item-per-element kernels.
#include "ns.h"
#include "ns_internal.hpp"
#include "auk.h"

#include <sycl/sycl.hpp>
#include <cmath>

namespace {
using half = sycl::half;
constexpr int WG = 128;

inline float mish(float x) {
    // torch: x * tanh(softplus(x)), softplus beta 1 threshold 20
    const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
    return x * sycl::tanh(sp);
}

inline float load(const void* p, int dt, int64_t i) {
    return dt == 1 ? (float) ((const half*) p)[i] : ((const float*) p)[i];
}

inline void store(void* p, int dt, int64_t i, float v) {
    if (dt == 1) ((half*) p)[i] = (half) v;
    else ((float*) p)[i] = v;
}
} // namespace

extern "C" {

int ns_audio_auk_adaln(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* shift, const float* scale, float eps, void* out, int out_dt) {
    NS_TRY
    if (M <= 0 || C <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (M * WG), WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int l = it.get_local_id(0);
        const float* xr = x + r * C;
        float s = 0.0f;
        for (int64_t i = l; i < C; i += WG) s += xr[i];
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C;
        float v = 0.0f;
        for (int64_t i = l; i < C; i += WG) {
            const float d = xr[i] - mean;
            v += d * d;
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / (float) C + eps);
        for (int64_t i = l; i < C; i += WG) store(out, out_dt, r * C + i, (xr[i] - mean) * inv * (1.0f + scale[i]) + shift[i]);
    });
    return 0;
    NS_CATCH
}

int ns_audio_auk_gconv(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t groups, int64_t K, const float* w, const float* bias, int mish_after,
                       float* out) {
    NS_TRY
    if (N <= 0 || C <= 0) return 0;
    if (groups <= 0 || C % groups != 0 || K % 2 != 1) return ns_fail("ns_audio_auk_gconv: groups divide the channels, an odd kernel");
    const int64_t cg = C / groups, pad = K / 2;
    g->q.parallel_for(sycl::range<2>((size_t) N, (size_t) C), [=](sycl::id<2> id) {
        const int64_t n = id[0], co = id[1], grp = co / cg;
        float a = bias ? bias[co] : 0.0f;
        const float* wr = w + co * cg * K;
        for (int64_t k = 0; k < K; ++k) {
            const int64_t t = n + k - pad;
            if (t < 0 || t >= N) continue;
            const float* xr = x + t * C + grp * cg;
            for (int64_t ci = 0; ci < cg; ++ci) a += wr[ci * K + k] * xr[ci];
        }
        out[n * C + co] = mish_after ? mish(a) : a;
    });
    return 0;
    NS_CATCH
}

int ns_audio_auk_ln_acc(ns_gpu* g, const void* h, int dt, int64_t M, int64_t C, float wgt, float eps, float* acc, int first) {
    NS_TRY
    if (M <= 0 || C <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (M * WG), WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int l = it.get_local_id(0);
        float s = 0.0f;
        for (int64_t i = l; i < C; i += WG) s += load(h, dt, r * C + i);
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C;
        float v = 0.0f;
        for (int64_t i = l; i < C; i += WG) {
            const float d = load(h, dt, r * C + i) - mean;
            v += d * d;
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / (float) C + eps);
        for (int64_t i = l; i < C; i += WG) {
            const float n = (load(h, dt, r * C + i) - mean) * inv * wgt;
            acc[r * C + i] = first ? n : acc[r * C + i] + n;
        }
    });
    return 0;
    NS_CATCH
}

int ns_audio_auk_aa_snake(ns_gpu* g, const float* x, int64_t B, int64_t C, int64_t L, const float* log_alpha, const float* log_beta, const float* up,
                          const float* down, float* out) {
    NS_TRY
    if (B <= 0 || C <= 0 || L <= 0) return 0;
    g->q.parallel_for(sycl::range<3>((size_t) B, (size_t) C, (size_t) L), [=](sycl::id<3> id) {
        const int64_t b = id[0], ch = id[1], n = id[2];
        const float* xr = x + (b * C + ch) * L;
        const float alpha = sycl::exp(log_alpha[ch]), inv_beta = 1.0f / (sycl::exp(log_beta[ch]) + 1e-9f);
        float acc = 0.0f;
        for (int k = 0; k < 12; ++k) {
            // the filtered signal's tap k: the upsampled signal (length 2L) at 2n + k - 11, its start repeated ahead
            int64_t j = 2 * n + k - 11;
            j = j < 0 ? 0 : j;
            float u = 0.0f;
            // up[j] = 2 sum_kk f[kk] xp[(j + 15 - kk) / 2] over the kk of j + 15's parity; xp[p] = x[clamp(p - 5)]
            for (int kk = (int) ((j + 15) & 1); kk < 12; kk += 2) {
                int64_t p = (j + 15 - kk) / 2 - 5;
                p = p < 0 ? 0 : (p > L - 1 ? L - 1 : p);
                u += up[kk] * xr[p];
            }
            u *= 2.0f;
            const float s = sycl::sin(alpha * u);
            acc += down[k] * (u + inv_beta * s * s);
        }
        out[(b * C + ch) * L + n] = acc;
    });
    return 0;
    NS_CATCH
}

int ns_audio_auk_leaky(ns_gpu* g, float* x, int64_t n, float slope) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { x[i] = x[i] > 0.0f ? x[i] : slope * x[i]; });
    return 0;
    NS_CATCH
}

int ns_audio_auk_axpy(ns_gpu* g, float* acc, const float* x, int64_t n, float s) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { acc[i] += x[i] * s; });
    return 0;
    NS_CATCH
}

int ns_audio_auk_add_row(ns_gpu* g, float* x, const float* y, int64_t rows, int64_t C) {
    NS_TRY
    if (rows > 0 && C > 0) g->q.parallel_for(sycl::range<1>((size_t) (rows * C)), [=](sycl::id<1> i) { x[i] += y[i % C]; });
    return 0;
    NS_CATCH
}

int ns_audio_auk_euler(ns_gpu* g, float* x, const float* vc, const float* vu, int64_t n, float cfg, float dt) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { x[i] += dt * (vc[i] + cfg * (vc[i] - vu[i])); });
    return 0;
    NS_CATCH
}

int ns_audio_auk_pool2(ns_gpu* g, const float* x, int64_t N, int64_t C, float* out) {
    NS_TRY
    if (N >= 2 && C > 0) g->q.parallel_for(sycl::range<1>((size_t) (N / 2 * C)), [=](sycl::id<1> i) {
        const int64_t r = i[0] / C, c = i[0] % C;
        out[i] = 0.5f * (x[2 * r * C + c] + x[(2 * r + 1) * C + c]);
    });
    return 0;
    NS_CATCH
}

int ns_audio_auk_silu_half(ns_gpu* g, const float* x, int64_t n, void* out) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float v = x[i];
        ((half*) out)[i] = (half) (v / (1.0f + sycl::exp(-v)));
    });
    return 0;
    NS_CATCH
}

int ns_audio_auk_silu_f32(ns_gpu* g, const float* x, int64_t n, float* out) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float v = x[i];
        out[i] = v / (1.0f + sycl::exp(-v));
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
