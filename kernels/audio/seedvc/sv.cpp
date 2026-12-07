// sv.cpp: the Seed-VC singing voice-conversion engine's own kernels (sv.h). Plain SYCL, no oneDNN: the products, the attention and the
// dense convolutions are other engines' (called by name from the Rust side); these are the steps between them.
#include "ns.h"
#include "ns_internal.hpp"
#include "sv.h"

#include <sycl/sycl.hpp>
#include <cmath>

namespace {
inline float mish(float x) {
    // torch: x * tanh(softplus(x)), softplus beta 1 threshold 20
    const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
    return x * sycl::tanh(sp);
}
constexpr int NB = 256;   // the group norm's partial sums
}  // namespace

extern "C" {

int ns_audio_sv_rms_ada(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* nw, const float* mod, float eps, void* out) {
    NS_TRY
    if (M <= 0 || C <= 0) return 0;
    sycl::half* o = (sycl::half*) out;
    constexpr int WG = 256;
    g->q.parallel_for(sycl::nd_range<1>((size_t) M * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const float* xr = x + r * C;
        float s = 0.0f;
        for (int64_t c = lid; c < C; c += WG) s += xr[c] * xr[c];
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C + eps);
        for (int64_t c = lid; c < C; c += WG) o[r * C + c] = sycl::half(xr[c] * inv * nw[c] * mod[c] + mod[C + c]);
    });
    return 0;
    NS_CATCH
}

int ns_audio_sv_swiglu(ns_gpu* g, const void* x, int64_t M, int64_t F, void* out) {
    NS_TRY
    if (M <= 0 || F <= 0) return 0;
    const sycl::half* p = (const sycl::half*) x;
    sycl::half* o = (sycl::half*) out;
    g->q.parallel_for(sycl::range<1>((size_t) (M * F)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / F, c = id[0] % F;
        const float a = (float) p[r * 2 * F + c], b = (float) p[r * 2 * F + F + c];
        o[id[0]] = sycl::half(a / (1.0f + sycl::exp(-a)) * b);
    });
    return 0;
    NS_CATCH
}

int ns_audio_sv_cat2(ns_gpu* g, const float* a, int64_t ca, const float* b, int64_t cb, int64_t M, void* out, int out_dt) {
    NS_TRY
    if (M <= 0) return 0;
    const int64_t cc = ca + cb;
    g->q.parallel_for(sycl::range<1>((size_t) (M * cc)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / cc, c = id[0] % cc;
        const float v = c < ca ? a[r * ca + c] : b[r * cb + (c - ca)];
        if (out_dt == 1) ((sycl::half*) out)[id[0]] = sycl::half(v);
        else ((float*) out)[id[0]] = v;
    });
    return 0;
    NS_CATCH
}

int ns_audio_sv_cat3_row(ns_gpu* g, const float* a, int64_t ca, const float* b, int64_t cb, const float* c, int64_t cc, int64_t M, float* out) {
    NS_TRY
    if (M <= 0) return 0;
    const int64_t w = ca + cb + cc;
    g->q.parallel_for(sycl::range<1>((size_t) (M * w)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / w, k = id[0] % w;
        out[id[0]] = k < ca ? a[r * ca + k] : (k < ca + cb ? b[r * cb + (k - ca)] : c[k - ca - cb]);
    });
    return 0;
    NS_CATCH
}

int ns_audio_sv_step_in(ns_gpu* g, const float* xp, const float* cc, const float* cn, int64_t L, int64_t N, float* out) {
    NS_TRY
    if (L <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (L * N)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % N;
        out[id[0]] = xp[id[0]] + cc[id[0]];
        out[L * N + id[0]] = xp[id[0]] + cn[c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_sv_gn_mish(ns_gpu* g, float* x, int64_t C, int64_t T, const float* gamma, const float* beta, float eps, float* scratch) {
    NS_TRY
    if (C <= 0 || T <= 0) return 0;
    const int64_t n = C * T;
    constexpr int WG = 256;
    // 1: the sum of each block's slice
    g->q.parallel_for(sycl::nd_range<1>((size_t) NB * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t b = it.get_group(0);
        const int64_t per = (n + NB - 1) / NB, lo = b * per, hi = sycl::min(n, lo + per);
        float s = 0.0f;
        for (int64_t i = lo + (int64_t) it.get_local_id(0); i < hi; i += WG) s += x[i];
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        if (it.get_local_id(0) == 0) scratch[b] = s;
    });
    // 2: the mean (one item), then each block's squared deviations
    g->q.single_task([=]() {
        float s = 0.0f;
        for (int b = 0; b < NB; ++b) s += scratch[b];
        scratch[2 * NB] = s / (float) n;
    });
    g->q.parallel_for(sycl::nd_range<1>((size_t) NB * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t b = it.get_group(0);
        const float mean = scratch[2 * NB];
        const int64_t per = (n + NB - 1) / NB, lo = b * per, hi = sycl::min(n, lo + per);
        float s = 0.0f;
        for (int64_t i = lo + (int64_t) it.get_local_id(0); i < hi; i += WG) {
            const float d = x[i] - mean;
            s += d * d;
        }
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        if (it.get_local_id(0) == 0) scratch[NB + b] = s;
    });
    g->q.single_task([=]() {
        float s = 0.0f;
        for (int b = 0; b < NB; ++b) s += scratch[NB + b];
        scratch[2 * NB + 1] = 1.0f / sycl::sqrt(s / (float) n + eps);
    });
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t c = id[0] / T;
        const float v = (x[id[0]] - scratch[2 * NB]) * scratch[2 * NB + 1] * gamma[c] + beta[c];
        x[id[0]] = mish(v);
    });
    return 0;
    NS_CATCH
}

int ns_audio_sv_avgpool2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, float* out) {
    NS_TRY
    const int64_t Ho = H / 2, Wo = W / 2;
    if (Ho <= 0 || Wo <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (Ho * Wo * C)), [=](sycl::id<1> id) {
        const int64_t c = id[0] % C, p = id[0] / C, xo = p % Wo, yo = p / Wo;
        const float* a = x + ((2 * yo) * W + 2 * xo) * C + c;
        out[id[0]] = (a[0] + a[C] + a[W * C] + a[W * C + C]) * 0.25f;
    });
    return 0;
    NS_CATCH
}

int ns_audio_sv_convt2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t Ci, const float* w, int64_t Co, const float* bias, float* out) {
    NS_TRY
    if (H <= 0 || W <= 0) return 0;
    const int64_t Ho = 2 * H, Wo = 2 * W;
    g->q.parallel_for(sycl::range<1>((size_t) (Ho * Wo * Co)), [=](sycl::id<1> id) {
        const int64_t co = id[0] % Co, p = id[0] / Co, X = p % Wo, Y = p / Wo;
        float acc = bias ? bias[co] : 0.0f;
        // out position = in position * 2 - 1 + k
        for (int ky = 0; ky < 3; ++ky) {
            const int64_t ty = Y + 1 - ky;
            if (ty < 0 || (ty & 1) || ty / 2 >= H) continue;
            for (int kx = 0; kx < 3; ++kx) {
                const int64_t tx = X + 1 - kx;
                if (tx < 0 || (tx & 1) || tx / 2 >= W) continue;
                const float* xi = x + ((ty / 2) * W + tx / 2) * Ci;
                const float* wi = w + (co * 3 + ky) * 3 + kx;
                for (int64_t ci = 0; ci < Ci; ++ci) acc += xi[ci] * wi[ci * Co * 9];
            }
        }
        out[id[0]] = acc;
    });
    return 0;
    NS_CATCH
}

int ns_audio_sv_aa_snake(ns_gpu* g, const float* x, int64_t B, int64_t C, int64_t L, const float* log_alpha, const float* log_beta, const float* up,
                         const float* down, float* out) {
    NS_TRY
    if (B <= 0 || C <= 0 || L <= 0) return 0;
    g->q.parallel_for(sycl::range<3>((size_t) B, (size_t) C, (size_t) L), [=](sycl::id<3> id) {
        const int64_t b = id[0], ch = id[1], n = id[2];
        const float* xr = x + (b * C + ch) * L;
        const float alpha = sycl::exp(log_alpha[ch]), inv_beta = 1.0f / (sycl::exp(log_beta[ch]) + 1e-9f);
        float acc = 0.0f;
        for (int k = 0; k < 12; ++k) {
            // the upsampled signal (length 2L) at j, replicate-padded by 5 on the left
            int64_t j = 2 * n + k - 5;
            j = j < 0 ? 0 : (j > 2 * L - 1 ? 2 * L - 1 : j);
            float u = 0.0f;
            // up[j] = 2 sum_k' f[k'] xp[(j + 15 - k') / 2] over even j + 15 - k'; xp[p] = x[clamp(p - 5)]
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

}  // extern "C"
