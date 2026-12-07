// cv.cpp: the CosyVoice3 voice-conversion engine's own kernels (cv.h). Plain SYCL, no oneDNN: the products, the attention and the
// dense convolutions are other engines' (called by name from the Rust side); these are the steps between them.
#include "ns.h"
#include "ns_internal.hpp"
#include "cv.h"

#include <sycl/sycl.hpp>
#include <cmath>

extern "C" {

int ns_audio_cv_ln_mod(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* shift, const float* scale, float eps, void* out) {
    NS_TRY
    if (M <= 0 || C <= 0) return 0;
    sycl::half* o = (sycl::half*) out;
    constexpr int WG = 256;
    g->q.parallel_for(sycl::nd_range<1>((size_t) M * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const float* xr = x + r * C;
        float s = 0.0f;
        for (int64_t c = lid; c < C; c += WG) s += xr[c];
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C;
        float v = 0.0f;
        for (int64_t c = lid; c < C; c += WG) {
            const float d = xr[c] - mean;
            v += d * d;
        }
        const float var = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / (float) C;
        const float inv = 1.0f / sycl::sqrt(var + eps);
        for (int64_t c = lid; c < C; c += WG) o[r * C + c] = sycl::half((xr[c] - mean) * inv * (1.0f + scale[c]) + shift[c]);
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_rope_il(ns_gpu* g, void* x, int64_t xs, int64_t rows, int64_t S, int64_t H, int64_t D, const float* inv_freq) {
    NS_TRY
    if (rows <= 0) return 0;
    sycl::half* p = (sycl::half*) x;
    const int64_t pairs = D / 2;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * H * pairs)), [=](sycl::id<1> id) {
        const int64_t i = id[0] % pairs, h = (id[0] / pairs) % H, r = id[0] / (pairs * H);
        sycl::half* q = p + r * xs + h * D + 2 * i;
        const float a = (float) (r % S) * inv_freq[i], c = sycl::cos(a), s = sycl::sin(a);
        const float x0 = (float) q[0], x1 = (float) q[1];
        q[0] = sycl::half(x0 * c - x1 * s);
        q[1] = sycl::half(x1 * c + x0 * s);
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_dit_in(ns_gpu* g, const float* x, const float* cond, const float* mu, const float* spk, int64_t L, void* out) {
    NS_TRY
    if (L <= 0) return 0;
    sycl::half* o = (sycl::half*) out;
    g->q.parallel_for(sycl::range<1>((size_t) (2 * L * 320)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / 320, c = id[0] % 320, b = r / L, t = r % L, part = c / 80, k = c % 80;
        float v = 0.0f;
        if (part == 0) v = x[t * 80 + k];
        else if (b == 0) v = part == 1 ? cond[t * 80 + k] : part == 2 ? mu[t * 80 + k] : spk[k];
        o[id[0]] = sycl::half(v);
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_gconv_mish(ns_gpu* g, const float* x, int64_t B, int64_t L, int64_t C, int64_t G, int64_t K, const float* w, const float* bias,
                           const float* res, float* out) {
    NS_TRY
    if (B <= 0 || L <= 0) return 0;
    const int64_t cg = C / G;
    g->q.parallel_for(sycl::range<1>((size_t) (B * L * C)), [=](sycl::id<1> id) {
        const int64_t co = id[0] % C, t = (id[0] / C) % L, b = id[0] / (C * L);
        const int64_t g0 = (co / cg) * cg;
        float a = bias[co];
        const float* wc = w + co * K * cg;
        for (int64_t j = 0; j < K; ++j) {
            const int64_t s = t - (K - 1) + j;
            if (s < 0) continue;
            const float* xs = x + (b * L + s) * C + g0;
            const float* wj = wc + j * cg;
            float acc = 0.0f;
            for (int64_t ci = 0; ci < cg; ++ci) acc += xs[ci] * wj[ci];
            a += acc;
        }
        // mish: x * tanh(softplus(x))
        const float sp = a > 20.0f ? a : sycl::log1p(sycl::exp(a));
        float m = a * sycl::tanh(sp);
        if (res) m += res[id[0]];
        out[id[0]] = m;
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_fsmn(ns_gpu* g, const float* v, int64_t vs, int64_t L, int64_t C, int64_t K, const float* w, float* out) {
    NS_TRY
    if (L <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (L * C)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % C, t = id[0] / C;
        float a = v[t * vs + c];
        const int64_t left = (K - 1) / 2;
        for (int64_t j = 0; j < K; ++j) {
            const int64_t s = t - left + j;
            if (s >= 0 && s < L) a += w[c * K + j] * v[s * vs + c];
        }
        out[id[0]] = a;
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_lrelu_up(ns_gpu* g, const float* x, int64_t C, int64_t L, int64_t u, float slope, float* out) {
    NS_TRY
    if (C <= 0 || L <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (C * L * u)), [=](sycl::id<1> id) {
        const int64_t t = id[0] % (L * u), c = id[0] / (L * u);
        const float v = x[c * L + t / u];
        out[id[0]] = v >= 0.0f ? v : v * slope;
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_lrelu(ns_gpu* g, float* x, int64_t n, float slope) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float v = x[i];
        x[i] = v >= 0.0f ? v : v * slope;
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_elu(ns_gpu* g, float* x, int64_t n) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float v = x[i];
        x[i] = v > 0.0f ? v : sycl::expm1(v);
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_avg3(ns_gpu* g, const float* a, const float* b, const float* c, int64_t n, float* out) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { out[i] = (a[i] + b[i] + c[i]) / 3.0f; });
    return 0;
    NS_CATCH
}

int ns_audio_cv_reflect_front(ns_gpu* g, const float* x, int64_t C, int64_t L, float* out) {
    NS_TRY
    if (L < 2) return ns_fail("ns_audio_cv_reflect_front: at least 2 samples");
    g->q.parallel_for(sycl::range<1>((size_t) (C * (L + 1))), [=](sycl::id<1> id) {
        const int64_t t = id[0] % (L + 1), c = id[0] / (L + 1);
        out[id[0]] = t == 0 ? x[c * L + 1] : x[c * L + t - 1];
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_f0_head(ns_gpu* g, const float* x, int64_t C, int64_t T, const float* w, float bias, float* out) {
    NS_TRY
    if (T > 0) g->q.parallel_for(sycl::range<1>((size_t) T), [=](sycl::id<1> t) {
        float a = bias;
        for (int64_t c = 0; c < C; ++c) a += x[c * T + t[0]] * w[c];
        out[t[0]] = sycl::fabs(a);
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_repeat2(ns_gpu* g, const float* x, int64_t L, int64_t C, float* out) {
    NS_TRY
    if (L > 0) g->q.parallel_for(sycl::range<1>((size_t) (2 * L * C)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % C, r = id[0] / C;
        out[id[0]] = x[(r / 2) * C + c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_cv_istft16(ns_gpu* g, const float* x, int64_t F, float limit, float* out) {
    NS_TRY
    if (F < 2) return ns_fail("ns_audio_cv_istft16: at least 2 frames");
    const int64_t n = 4 * (F - 1);
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        // output sample o sits at p = o + 8 of the overlapped signal; frame f covers p in [4 f, 4 f + 16)
        const int64_t p = id[0] + 8;
        float num = 0.0f, den = 0.0f;
        const float TWO_PI = 6.283185307179586f;
        for (int64_t f = p / 4 - 3; f <= p / 4; ++f) {
            if (f < 0 || f >= F) continue;
            const int j = (int) (p - 4 * f);
            const float w = 0.5f - 0.5f * sycl::cos(TWO_PI * (float) j / 16.0f);
            // the frame's inverse real FFT at j
            float y = 0.0f;
            for (int k = 0; k < 9; ++k) {
                const float m = sycl::fmin(sycl::exp(x[k * F + f]), 100.0f);
                const float ph = sycl::sin(x[(9 + k) * F + f]);
                const float re = m * sycl::cos(ph), im = m * sycl::sin(ph);
                if (k == 0) y += re;
                else if (k == 8) y += (j & 1) ? -re : re;
                else {
                    const float a = TWO_PI * (float) ((k * j) & 15) / 16.0f;
                    y += 2.0f * (re * sycl::cos(a) - im * sycl::sin(a));
                }
            }
            num += w * y / 16.0f;
            den += w * w;
        }
        const float v = den > 1e-11f ? num / den : 0.0f;
        out[id[0]] = sycl::fmax(-limit, sycl::fmin(limit, v));
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
