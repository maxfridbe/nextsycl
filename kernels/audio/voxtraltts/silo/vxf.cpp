// vxf.cpp: Voxtral TTS's enrolment kernels (vxf.h) - the codec decoder's forward pass with its activations kept, the
// backward pass to the activations, and the STFT / mel losses with their gradients, float32. Written for this fit alone
// (a clip of up to 15 s: a few hundred frames, ~1,500 decoder rows, windows of 2 to 16 keys): plain kernels, a
// work-group a row (or a row and head), the products oneMKL's.
#include "ns.h"
#include "ns_internal.hpp"
#include "vxf.h"

#include <oneapi/mkl.hpp>
#include <sycl/sycl.hpp>
#include <cmath>
#include <limits>

namespace {
constexpr int WG = 256;         // a row's work-group
constexpr int SUM_WG = 512;     // the one work-group of a sum
constexpr int64_t WMAX = 64;    // the widest window (its scores in private memory)
constexpr int64_t SMAX = WMAX + 1;

using oneapi::mkl::blas::compute_mode;

float sum_wg(sycl::nd_item<1>& it, float v) { return sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()); }
float sgn(float x) { return (float) ((x > 0.0f) - (x < 0.0f)); }
}  // namespace

extern "C" {

int ns_audio_vxt_fit_supported(int64_t head, int64_t window) {
    return head > 0 && head % 16 == 0 && head <= 256 && window >= 0 && window <= WMAX ? 1 : 0;
}

int ns_audio_vxt_fit_gemm(ns_gpu* g, int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha, const float* a, int64_t lda, const float* b,
                          int64_t ldb, float beta, float* c, int64_t ldc, int mode) {
    NS_TRY
    if (M <= 0 || N <= 0) return 0;
    if (K <= 0) return ns_fail("ns_audio_vxt_fit_gemm: K must be positive");
    using oneapi::mkl::transpose;
    const transpose oa = ta ? transpose::trans : transpose::nontrans, ob = tb ? transpose::trans : transpose::nontrans;
    switch (mode) {
        case 0: oneapi::mkl::blas::row_major::gemm(g->q, oa, ob, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc); break;
        case 1: oneapi::mkl::blas::row_major::gemm(g->q, oa, ob, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc, compute_mode::float_to_bf16x3); break;
        case 2: oneapi::mkl::blas::row_major::gemm(g->q, oa, ob, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc, compute_mode::float_to_bf16x2); break;
        case 3: oneapi::mkl::blas::row_major::gemm(g->q, oa, ob, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc, compute_mode::float_to_tf32); break;
        default: return ns_fail("ns_audio_vxt_fit_gemm: mode 0 to 3");
    }
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_rms(ns_gpu* g, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w, float eps, float* y, int64_t ldy, float* rstd) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int t = (int) it.get_local_id(0);
        const float* xr = x + r * ldx;
        float s = 0.0f;
        for (int64_t k = t; k < n; k += WG) s += xr[k] * xr[k];
        s = sum_wg(it, s);
        const float rs = 1.0f / sycl::sqrt(s / (float) n + eps);
        for (int64_t k = t; k < n; k += WG) y[r * ldy + k] = xr[k] * rs * w[k];
        if (t == 0) rstd[r] = rs;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_rms_bwd(ns_gpu* g, const float* dy, int64_t ldy, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w,
                             const float* rstd, float* dx, int64_t ldd, int acc) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int t = (int) it.get_local_id(0);
        const float *xr = x + r * ldx, *dr = dy + r * ldy;
        float s = 0.0f;
        for (int64_t k = t; k < n; k += WG) s += xr[k] * w[k] * dr[k];
        s = sum_wg(it, s);
        const float rs = rstd[r], c = rs * rs * rs * s / (float) n;
        for (int64_t k = t; k < n; k += WG) {
            const float v = rs * w[k] * dr[k] - xr[k] * c;
            if (acc) dx[r * ldd + k] += v;
            else dx[r * ldd + k] = v;
        }
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_attn(ns_gpu* g, const float* q, int64_t qs, const float* k, int64_t ks, const float* v, int64_t vs, int64_t L, int64_t H,
                          int64_t D, int64_t W, float* p, float* out) {
    NS_TRY
    if (!ns_audio_vxt_fit_supported(D, W)) return ns_fail("ns_audio_vxt_fit_attn: heads a multiple of 16 up to 256, a window of 0 to 64");
    if (L <= 0 || H <= 0) return 0;
    const float scale = 1.0f / sycl::sqrt((float) D);
    const int64_t S = W + 1;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (L * H * D)), sycl::range<1>((size_t) D)), [=](sycl::nd_item<1> it) {
        const int64_t row = it.get_group(0), i = row / H, h = row % H, d = it.get_local_id(0);
        // upstream's get_alibi_slopes for a power of two: r^h, r = 2^(-8 / H)
        const float slope = sycl::exp2(-8.0f * (float) h / (float) H);
        const float qd = q[i * qs + h * D + d];
        const int64_t j0 = i - W > 0 ? i - W : 0;
        float sc[SMAX];
        float mx = -INFINITY;
        for (int64_t j = j0; j <= i; ++j) {
            const float s = sycl::reduce_over_group(it.get_group(), qd * k[j * ks + h * D + d], sycl::plus<float>()) * scale + slope * (float) (j - i);
            sc[j - j0] = s;
            mx = sycl::fmax(mx, s);
        }
        float sum = 0.0f;
        for (int64_t j = j0; j <= i; ++j) {
            sc[j - j0] = sycl::exp(sc[j - j0] - mx);
            sum += sc[j - j0];
        }
        const float inv = 1.0f / sum;
        float acc = 0.0f;
        for (int64_t j = j0; j <= i; ++j) acc += sc[j - j0] * inv * v[j * vs + h * D + d];
        out[i * H * D + h * D + d] = acc;
        for (int64_t t = d; t < S; t += D) {
            const int64_t j = i - W + t;
            p[(i * H + h) * S + t] = j >= j0 ? sc[j - j0] * inv : 0.0f;
        }
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_attn_bwd(ns_gpu* g, const float* dout, const float* q, int64_t qs, const float* k, int64_t ks, const float* v, int64_t vs,
                              const float* p, int64_t L, int64_t H, int64_t D, int64_t W, float* ds, float* dq, int64_t dqs, float* dk, int64_t dks,
                              float* dv, int64_t dvs) {
    NS_TRY
    if (!ns_audio_vxt_fit_supported(D, W)) return ns_fail("ns_audio_vxt_fit_attn_bwd: heads a multiple of 16 up to 256, a window of 0 to 64");
    if (L <= 0 || H <= 0) return 0;
    const float scale = 1.0f / sycl::sqrt((float) D);
    const int64_t S = W + 1;
    const sycl::nd_range<1> rg(sycl::range<1>((size_t) (L * H * D)), sycl::range<1>((size_t) D));
    // each query: the softmax's backward (ds) and dq
    g->q.parallel_for(rg, [=](sycl::nd_item<1> it) {
        const int64_t row = it.get_group(0), i = row / H, h = row % H, d = it.get_local_id(0);
        const float od = dout[i * H * D + h * D + d];
        const int64_t j0 = i - W > 0 ? i - W : 0;
        const float* pr = p + (i * H + h) * S;
        float dp[SMAX];
        float di = 0.0f;
        for (int64_t j = j0; j <= i; ++j) {
            const float x = sycl::reduce_over_group(it.get_group(), od * v[j * vs + h * D + d], sycl::plus<float>());
            dp[j - j0] = x;
            di += pr[j - i + W] * x;
        }
        float acc = 0.0f;
        for (int64_t j = j0; j <= i; ++j) {
            const float s = pr[j - i + W] * (dp[j - j0] - di);
            dp[j - j0] = s;
            acc += s * k[j * ks + h * D + d];
        }
        dq[i * dqs + h * D + d] = acc * scale;
        for (int64_t t = d; t < S; t += D) {
            const int64_t j = i - W + t;
            ds[(i * H + h) * S + t] = j >= j0 ? dp[j - j0] : 0.0f;
        }
    });
    // each key: the queries that saw it (i in [j, j + W])
    g->q.parallel_for(rg, [=](sycl::nd_item<1> it) {
        const int64_t row = it.get_group(0), j = row / H, h = row % H, d = it.get_local_id(0);
        const int64_t i1 = j + W < L - 1 ? j + W : L - 1;
        float ak = 0.0f, av = 0.0f;
        for (int64_t i = j; i <= i1; ++i) {
            const int64_t at = (i * H + h) * S + (j - i + W);
            ak += ds[at] * q[i * qs + h * D + d];
            av += p[at] * dout[i * H * D + h * D + d];
        }
        dk[j * dks + h * D + d] = ak * scale;
        dv[j * dvs + h * D + d] = av;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_swiglu(ns_gpu* g, const float* gu, int64_t rows, int64_t n, float* act) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * n)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / n, i = id[0] % n;
        const float x = gu[r * 2 * n + i];
        act[id[0]] = x / (1.0f + sycl::exp(-x)) * gu[r * 2 * n + n + i];
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_swiglu_bwd(ns_gpu* g, const float* dact, const float* gu, int64_t rows, int64_t n, float* dgu) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * n)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / n, i = id[0] % n;
        const float x = gu[r * 2 * n + i], u = gu[r * 2 * n + n + i], d = dact[id[0]];
        const float s = 1.0f / (1.0f + sycl::exp(-x));
        dgu[r * 2 * n + i] = d * u * s * (1.0f + x * (1.0f - s));
        dgu[r * 2 * n + n + i] = d * x * s;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_scale_add(ns_gpu* g, const float* x, const float* y, const float* s, int64_t rows, int64_t c, float* out) {
    NS_TRY
    if (rows <= 0 || c <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * c)), [=](sycl::id<1> id) { out[id[0]] = x[id[0]] + s[id[0] % c] * y[id[0]]; });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_scale(ns_gpu* g, const float* y, const float* s, int64_t rows, int64_t c, float* out) {
    NS_TRY
    if (rows <= 0 || c <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * c)), [=](sycl::id<1> id) { out[id[0]] = s[id[0] % c] * y[id[0]]; });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_unfold(ns_gpu* g, const float* x, int64_t L, int64_t C, int64_t K, int64_t P, int mode, float* out) {
    NS_TRY
    if (L <= 0 || K <= 0 || P < 0 || P + 1 < K || mode < 0 || mode > 1 || (mode == 1 && P >= L))
        return ns_fail("ns_audio_vxt_fit_unfold: K <= P + 1, mode 0 or 1, a reflection shorter than the signal");
    const int64_t T = L + P - K + 1, CK = C * K;
    if (C <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * CK)), [=](sycl::id<1> id) {
        const int64_t t = id[0] / CK, r = id[0] % CK, c = r / K, kk = r % K;
        const int64_t u = t + kk;
        const int64_t s = u >= P ? u - P : (mode == 0 ? 0 : P - u);
        out[id[0]] = x[s * C + c];
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_fold(ns_gpu* g, const float* d, int64_t L, int64_t C, int64_t K, int64_t P, int mode, float* dx) {
    NS_TRY
    if (L <= 0 || K <= 0 || P < 0 || P + 1 < K || mode < 0 || mode > 1 || (mode == 1 && P >= L))
        return ns_fail("ns_audio_vxt_fit_fold: K <= P + 1, mode 0 or 1, a reflection shorter than the signal");
    const int64_t T = L + P - K + 1;
    if (C <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (L * C)), [=](sycl::id<1> id) {
        const int64_t u = id[0] / C, c = id[0] % C;
        float acc = 0.0f;
        // the padded positions that read row u: its own, and the padding's copies of it
        auto at = [&](int64_t pos) {
            for (int64_t kk = 0; kk < K; ++kk) {
                const int64_t t = pos - kk;
                if (t >= 0 && t < T) acc += d[(t * C + c) * K + kk];
            }
        };
        at(u + P);
        if (mode == 0 && u == 0)
            for (int64_t pos = 0; pos < P; ++pos) at(pos);
        if (mode == 1 && u >= 1 && u <= P) at(P - u);
        dx[id[0]] = acc;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_up_fold(ns_gpu* g, const float* y, int64_t l, int64_t C, int64_t K, int64_t s, float* out) {
    NS_TRY
    if (s <= 0 || K <= 0) return ns_fail("ns_audio_vxt_fit_up_fold: a positive stride and kernel");
    if (l <= 0 || C <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (s * l * C)), [=](sycl::id<1> id) {
        const int64_t to = id[0] / C, c = id[0] % C;
        float acc = 0.0f;
        for (int64_t kk = 0; kk < K; ++kk) {
            const int64_t tk = to - kk;
            if (tk >= 0 && tk % s == 0 && tk / s < l) acc += y[(tk / s) * C * K + c * K + kk];
        }
        out[id[0]] = acc;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_up_unfold(ns_gpu* g, const float* dout, int64_t l, int64_t C, int64_t K, int64_t s, float* dy) {
    NS_TRY
    if (s <= 0 || K <= 0) return ns_fail("ns_audio_vxt_fit_up_unfold: a positive stride and kernel");
    if (l <= 0 || C <= 0) return 0;
    const int64_t CK = C * K;
    g->q.parallel_for(sycl::range<1>((size_t) (l * CK)), [=](sycl::id<1> id) {
        const int64_t t = id[0] / CK, r = id[0] % CK, c = r / K, kk = r % K;
        const int64_t to = t * s + kk;
        dy[id[0]] = to < s * l ? dout[to * C + c] : 0.0f;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_frames(ns_gpu* g, const float* x, int64_t n, int64_t N, int64_t hop, const float* win, int64_t nf, float* out) {
    NS_TRY
    if (N <= 0 || hop <= 0 || n <= N / 2 || nf <= 0 || (nf - 1) * hop > n) return ns_fail("ns_audio_vxt_fit_frames: a signal longer than half a frame, frames inside it");
    g->q.parallel_for(sycl::range<1>((size_t) (nf * N)), [=](sycl::id<1> id) {
        const int64_t f = id[0] / N, j = id[0] % N;
        int64_t m = f * hop + j - N / 2;
        m = m < 0 ? -m : (m >= n ? 2 * (n - 1) - m : m);
        out[id[0]] = win[j] * x[m];
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_frames_bwd(ns_gpu* g, const float* d, int64_t n, int64_t N, int64_t hop, const float* win, int64_t nf, float* dx, int acc) {
    NS_TRY
    if (N <= 0 || hop <= 0 || n <= N / 2 || nf <= 0 || (nf - 1) * hop > n) return ns_fail("ns_audio_vxt_fit_frames_bwd: a signal longer than half a frame, frames inside it");
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = id[0];
        float a = 0.0f;
        // the padded positions m that read sample i: its own, and its mirror in either padding
        auto at = [&](int64_t m) {
            const int64_t pp = m + N / 2, lo = pp - N + 1;
            const int64_t f0 = lo <= 0 ? 0 : (lo + hop - 1) / hop, f1 = pp / hop < nf - 1 ? pp / hop : nf - 1;
            for (int64_t f = f0; f <= f1; ++f) {
                const int64_t j = pp - f * hop;
                a += win[j] * d[f * N + j];
            }
        };
        at(i);
        if (i >= 1 && i <= N / 2) at(-i);
        if (i <= n - 2 && i >= n - 1 - N / 2) at(2 * (n - 1) - i);
        if (acc) dx[i] += a;
        else dx[i] = a;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_mag(ns_gpu* g, const float* re, const float* im, int64_t count, float floor_, float* out) {
    NS_TRY
    if (count <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) count), [=](sycl::id<1> id) {
        const float a = re[id[0]], b = im[id[0]];
        out[id[0]] = sycl::fmax(sycl::sqrt(a * a + b * b), floor_);
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_mag_bwd(ns_gpu* g, const float* re, const float* im, const float* dmag, int64_t count, float floor_, float* dre, float* dim) {
    NS_TRY
    if (count <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) count), [=](sycl::id<1> id) {
        const float a = re[id[0]], b = im[id[0]];
        const float m = sycl::sqrt(a * a + b * b);
        const float s = m > floor_ ? dmag[id[0]] / m : 0.0f;
        dre[id[0]] = s * a;
        dim[id[0]] = s * b;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_sum(ns_gpu* g, int mode, const float* a, const float* b, int64_t n, float eps, float* out) {
    NS_TRY
    if (mode < 0 || mode > 2) return ns_fail("ns_audio_vxt_fit_sum: mode 0 to 2");
    g->q.parallel_for(sycl::nd_range<1>(SUM_WG, SUM_WG), [=](sycl::nd_item<1> it) {
        const int t = (int) it.get_local_id(0);
        float s = 0.0f;
        for (int64_t i = t; i < n; i += SUM_WG) {
            const float x = mode == 2 ? sycl::log(a[i] + eps) - b[i] : a[i] - b[i];
            s += mode == 1 ? x * x : sycl::fabs(x);
        }
        s = sum_wg(it, s);
        if (t == 0) out[0] = s;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_grad(ns_gpu* g, int mode, const float* a, const float* b, int64_t n, float eps, float scale, float* d, int acc) {
    NS_TRY
    if (mode < 0 || mode > 2) return ns_fail("ns_audio_vxt_fit_grad: mode 0 to 2");
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = id[0];
        float v;
        if (mode == 0) v = sgn(a[i] - b[i]);
        else if (mode == 1) v = a[i] - b[i];
        else v = sgn(sycl::log(a[i] + eps) - b[i]) / (a[i] + eps);
        v *= scale;
        if (acc) d[i] += v;
        else d[i] = v;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_log(ns_gpu* g, const float* a, int64_t n, float eps, float* out) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { out[id[0]] = sycl::log(a[id[0]] + eps); });
    return 0;
    NS_CATCH
}

int ns_audio_vxt_fit_argmin(ns_gpu* g, const float* d, int64_t ld, int64_t rows, int64_t n, const float* cbn, int32_t* idx) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int t = (int) it.get_local_id(0);
        float best = INFINITY;
        int32_t bi = std::numeric_limits<int32_t>::max();
        for (int64_t j = t; j < n; j += WG) {
            const float v = cbn[j] - 2.0f * d[r * ld + j];
            if (v < best) {
                best = v;
                bi = (int32_t) j;
            }
        }
        const float m = sycl::reduce_over_group(it.get_group(), best, sycl::minimum<float>());
        const int32_t w = sycl::reduce_over_group(it.get_group(), best == m ? bi : std::numeric_limits<int32_t>::max(), sycl::minimum<int32_t>());
        if (t == 0) idx[r] = w;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
