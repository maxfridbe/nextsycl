// fr.cpp: the FireRedTTS3 engine's own kernels (fr.h). A flow evaluation is 12 rows and a patch encoder group 5, RedAE's
// sequences a few thousand rows of a 64-row window: plain work-item-per-row kernels.
#include "ns.h"
#include "ns_internal.hpp"
#include "fr.h"

#include <sycl/sycl.hpp>
#include <cmath>

extern "C" {

int ns_audio_fr_qk_rope(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t H, int64_t D, const float* w, float eps, const float* inv_freq,
                        int64_t p0) {
    NS_TRY
    const int64_t half = D / 2;
    if (rows > 0 && S > 0) g->q.parallel_for(sycl::range<1>((size_t) (rows * H)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / H, h = id[0] % H;
        float* p = x + r * xs + h * D;
        if (w) {
            float ss = 0.0f;
            for (int64_t d = 0; d < D; ++d) ss += p[d] * p[d];
            const float inv = sycl::rsqrt(ss / (float) D + eps);
            for (int64_t d = 0; d < D; ++d) p[d] = p[d] * inv * w[d];
        }
        if (inv_freq) {
            const float pos = (float) (p0 + r % S);
            for (int64_t i = 0; i < half; ++i) {
                const float a = pos * inv_freq[i], c = sycl::cos(a), s = sycl::sin(a);
                const float x1 = p[i], x2 = p[i + half];
                p[i] = x1 * c - x2 * s;
                p[i + half] = x2 * c + x1 * s;
            }
        }
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_wattn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t qs,
                      int64_t kvs, int64_t window, float* out) {
    NS_TRY
    if (B <= 0 || S <= 0) return 0;
    if (D > 128 || Hq % Hkv != 0) return ns_fail("ns_audio_fr_wattn: D <= 128, query heads a multiple of the key heads");
    const float scale = 1.0f / sycl::sqrt((float) D);
    const int64_t G = Hq / Hkv;
    g->q.parallel_for(sycl::range<1>((size_t) (B * S * Hq)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / Hq, h = id[0] % Hq, b = r / S, i = r % S, kh = h / G;
        const int64_t lo = (window > 0 && i - window + 1 > 0) ? i - window + 1 : 0;
        const float* qi = q + r * qs + h * D;
        float acc[128];
        for (int64_t d = 0; d < D; ++d) acc[d] = 0.0f;
        float mx = -INFINITY, sum = 0.0f;
        for (int64_t j = lo; j <= i; ++j) {
            const float* kj = k + (b * S + j) * kvs + kh * D;
            float s = 0.0f;
            for (int64_t d = 0; d < D; ++d) s += qi[d] * kj[d];
            s *= scale;
            const float nm = sycl::fmax(mx, s);
            const float corr = sycl::exp(mx - nm), p = sycl::exp(s - nm);
            sum = sum * corr + p;
            const float* vj = v + (b * S + j) * kvs + kh * D;
            for (int64_t d = 0; d < D; ++d) acc[d] = acc[d] * corr + p * vj[d];
            mx = nm;
        }
        float* o = out + r * (Hq * D) + h * D;
        for (int64_t d = 0; d < D; ++d) o[d] = acc[d] / sum;
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_mish(ns_gpu* g, float* x, int64_t n) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float v = x[i];
        x[i] = v > 20.0f ? v : v * sycl::tanh(sycl::log1p(sycl::exp(v)));
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_rows(ns_gpu* g, const float* src, float* dst, int64_t n, int64_t C, int64_t stride, int64_t first) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) (n * C)), [=](sycl::id<1> id) {
        const int64_t i = id[0] / C, c = id[0] % C;
        dst[id[0]] = src[(first + i * stride) * C + c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_group_in(ns_gpu* g, const float* x, const float* cls, int64_t P, int64_t k, int64_t C, int32_t cls_first, float* out) {
    NS_TRY
    if (P > 0) g->q.parallel_for(sycl::range<1>((size_t) (P * (k + 1) * C)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % C, r = (id[0] / C) % (k + 1), p = id[0] / (C * (k + 1));
        const bool is_cls = cls_first ? r == 0 : r == k;
        const int64_t src = cls_first ? r - 1 : r;
        out[id[0]] = is_cls ? cls[c] : x[(p * k + src) * C + c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_dit_in(ns_gpu* g, const float* xt, const float* bb, const float* spk, int64_t R, int64_t C1, int64_t Cb, int64_t Cs, int64_t rep, float* out) {
    NS_TRY
    const int64_t W = C1 + Cb + Cs;
    g->q.parallel_for(sycl::range<1>((size_t) (2 * R * W)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % W, r = (id[0] / W) % R, b = id[0] / (W * R);
        float v = 0.0f;
        if (c < C1) v = xt[r * C1 + c];
        else if (b == 0) v = c < C1 + Cb ? bb[(r / rep) * Cb + c - C1] : spk[c - C1 - Cb];
        out[id[0]] = v;
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_modulate(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* scale, const float* shift, float* out) {
    NS_TRY
    if (M > 0) g->q.parallel_for(sycl::range<1>((size_t) (M * C)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % C;
        out[id[0]] = x[id[0]] * (1.0f + scale[c]) + shift[c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_euler(ns_gpu* g, float* xt, const float* v, int64_t R, int64_t rows, int64_t C, float dt, float cfg) {
    NS_TRY
    if (rows > 0) g->q.parallel_for(sycl::range<1>((size_t) (rows * C)), [=](sycl::id<1> id) {
        const int64_t r = R - rows + id[0] / C, c = id[0] % C;
        const float v0 = v[r * C + c], v1 = v[(R + r) * C + c];
        xt[r * C + c] += dt * ((1.0f + cfg) * v0 - cfg * v1);
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_spec(ns_gpu* g, const float* x, int64_t T, int64_t K, float* reim) {
    NS_TRY
    if (T > 0) g->q.parallel_for(sycl::range<1>((size_t) (T * K)), [=](sycl::id<1> id) {
        const int64_t t = id[0] / K, k = id[0] % K;
        float mag = sycl::exp(x[t * 2 * K + k]);
        mag = sycl::fmin(mag, 1e2f);
        const float p = x[t * 2 * K + K + k];
        reim[id[0] * 2] = mag * sycl::cos(p);
        reim[id[0] * 2 + 1] = mag * sycl::sin(p);
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_irfft(ns_gpu* g, const float* reim, int64_t T, int64_t N, const float* window, float* frames) {
    NS_TRY
    const int64_t K = N / 2 + 1;
    if (T > 0) g->q.parallel_for(sycl::range<1>((size_t) (T * N)), [=](sycl::id<1> id) {
        const int64_t t = id[0] / N, n = id[0] % N;
        const float* z = reim + t * K * 2;
        float s = z[0] + ((n & 1) ? -1.0f : 1.0f) * z[(K - 1) * 2];
        for (int64_t k = 1; k < K - 1; ++k) {
            const float a = 6.2831853071795864769f * (float) ((k * n) % N) / (float) N;
            s += 2.0f * (z[k * 2] * sycl::cos(a) - z[k * 2 + 1] * sycl::sin(a));
        }
        frames[id[0]] = s / (float) N * window[n];
    });
    return 0;
    NS_CATCH
}

int ns_audio_fr_ola(ns_gpu* g, const float* frames, int64_t T, int64_t N, int64_t hop, int64_t pad, const float* window, float* out) {
    NS_TRY
    if (T > 0) g->q.parallel_for(sycl::range<1>((size_t) (T * hop)), [=](sycl::id<1> id) {
        const int64_t u = id[0] + pad;
        float y = 0.0f, e = 0.0f;
        for (int64_t t = (u >= N ? (u - N) / hop + 1 : 0); t < T && t * hop <= u; ++t) {
            const int64_t n = u - t * hop;
            if (n >= N) continue;
            y += frames[t * N + n];
            e += window[n] * window[n];
        }
        out[id[0]] = y / e;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
