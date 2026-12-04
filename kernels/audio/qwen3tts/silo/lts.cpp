// lts.cpp: Libra-TTS's enrolment kernels (lts.h) - the forward pass with its activations kept and the backward pass
// to the activations, float32. Written for this fit alone (a prompt and a clip: a few hundred positions, heads of
// 128): plain kernels, a work-group a row (or a row and head), the products oneMKL's.
#include "ns.h"
#include "ns_internal.hpp"
#include "lts.h"

#include <oneapi/mkl.hpp>
#include <sycl/sycl.hpp>
#include <cmath>
#include <limits>

namespace {
constexpr int HD = 128;        // a head's width (and the work-group of the per-head kernels)
constexpr int WG = 256;        // a row's work-group
constexpr int64_t LMAX = 4096; // the longest sequence (its scores in local memory)

using oneapi::mkl::blas::compute_mode;

float sum_wg(sycl::nd_item<1>& it, float v) { return sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()); }
float max_wg(sycl::nd_item<1>& it, float v) { return sycl::reduce_over_group(it.get_group(), v, sycl::maximum<float>()); }
}  // namespace

extern "C" {

int ns_lts_supported(int64_t head, int64_t group, int64_t len) {
    return head == HD && group >= 1 && len >= 1 && len <= LMAX ? 1 : 0;
}

int ns_lts_gemm(ns_gpu* g, int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha, const float* a, int64_t lda, const float* b, int64_t ldb,
                float beta, float* c, int64_t ldc, int mode) {
    NS_TRY
    if (M <= 0 || N <= 0) return 0;
    if (K <= 0) return ns_fail("ns_lts_gemm: K must be positive");
    using oneapi::mkl::transpose;
    const transpose oa = ta ? transpose::trans : transpose::nontrans, ob = tb ? transpose::trans : transpose::nontrans;
    switch (mode) {
        case 0: oneapi::mkl::blas::row_major::gemm(g->q, oa, ob, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc); break;
        case 1: oneapi::mkl::blas::row_major::gemm(g->q, oa, ob, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc, compute_mode::float_to_bf16x3); break;
        case 2: oneapi::mkl::blas::row_major::gemm(g->q, oa, ob, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc, compute_mode::float_to_bf16x2); break;
        case 3: oneapi::mkl::blas::row_major::gemm(g->q, oa, ob, M, N, K, alpha, a, lda, b, ldb, beta, c, ldc, compute_mode::float_to_tf32); break;
        default: return ns_fail("ns_lts_gemm: mode 0 to 3");
    }
    return 0;
    NS_CATCH
}

int ns_lts_rms(ns_gpu* g, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w, float eps, float* y, int64_t ldy, float* rstd) {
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

int ns_lts_rms_bwd(ns_gpu* g, const float* dy, int64_t ldy, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w, const float* rstd,
                   float* dx, int64_t ldd, int acc) {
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

int ns_lts_qk(ns_gpu* g, const float* x, int64_t rows, int64_t heads, const float* w, float eps, int64_t L, const float* inv_freq, float* y,
              float* rstd) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> loc(sycl::range<1>(HD), h);
        h.parallel_for(sycl::nd_range<1>(rows * heads * HD, HD), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0), r = gi / heads;
            const int d = (int) it.get_local_id(0);
            const float xv = x[gi * HD + d];
            const float ss = sum_wg(it, xv * xv);
            const float rs = 1.0f / sycl::sqrt(ss / (float) HD + eps);
            const float yn = xv * rs * w[d];
            loc[d] = yn;
            sycl::group_barrier(it.get_group());
            const float ang = (float) (r % L) * inv_freq[d & (HD / 2 - 1)];
            const float c = sycl::cos(ang), s = sycl::sin(ang);
            y[gi * HD + d] = d < HD / 2 ? yn * c - loc[d + HD / 2] * s : yn * c + loc[d - HD / 2] * s;
            if (d == 0) rstd[gi] = rs;
        });
    });
    return 0;
    NS_CATCH
}

int ns_lts_qk_bwd(ns_gpu* g, const float* dy, const float* x, int64_t rows, int64_t heads, const float* w, const float* rstd, int64_t L,
                  const float* inv_freq, float* dx) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> loc(sycl::range<1>(HD), h);
        h.parallel_for(sycl::nd_range<1>(rows * heads * HD, HD), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0), r = gi / heads;
            const int d = (int) it.get_local_id(0);
            const float dv = dy[gi * HD + d];
            loc[d] = dv;
            sycl::group_barrier(it.get_group());
            const float ang = (float) (r % L) * inv_freq[d & (HD / 2 - 1)];
            const float c = sycl::cos(ang), s = sycl::sin(ang);
            // the rotation's transpose
            const float dn = d < HD / 2 ? dv * c + loc[d + HD / 2] * s : dv * c - loc[d - HD / 2] * s;
            const float xv = x[gi * HD + d], rs = rstd[gi];
            const float sd = sum_wg(it, xv * w[d] * dn);
            dx[gi * HD + d] = rs * w[d] * dn - xv * rs * rs * rs * sd / (float) HD;
        });
    });
    return 0;
    NS_CATCH
}

int ns_lts_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t B, int64_t L, int64_t H, int64_t KV, float scale, float* p,
                float* out) {
    NS_TRY
    if (B <= 0 || L <= 0) return 0;
    if (L > LMAX || H % KV) return ns_fail("ns_lts_attn: sequences of at most 4096, H a multiple of KV");
    const int64_t grp = H / KV;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ql(sycl::range<1>(HD), h);
        sycl::local_accessor<float, 1> sc(sycl::range<1>(L), h);
        h.parallel_for(sycl::nd_range<1>(B * H * L * HD, HD), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0);
            const int64_t i = gi % L, hh = (gi / L) % H, b = gi / (L * H), kh = hh / grp;
            const int t = (int) it.get_local_id(0);
            ql[t] = q[((b * L + i) * H + hh) * HD + t] * scale;
            sycl::group_barrier(it.get_group());
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t j = t; j <= i; j += HD) {
                const float* kr = k + ((b * L + j) * KV + kh) * HD;
                float s = 0.0f;
                for (int d = 0; d < HD; ++d) s += ql[d] * kr[d];
                sc[j] = s;
                mx = sycl::fmax(mx, s);
            }
            mx = max_wg(it, mx);
            float sum = 0.0f;
            for (int64_t j = t; j <= i; j += HD) {
                const float e = sycl::exp(sc[j] - mx);
                sc[j] = e;
                sum += e;
            }
            sum = sum_wg(it, sum);
            const float inv = 1.0f / sum;
            float* pr = p + ((b * H + hh) * L + i) * L;
            for (int64_t j = t; j < L; j += HD) {
                const float pv = j <= i ? sc[j] * inv : 0.0f;
                if (j <= i) sc[j] = pv;
                pr[j] = pv;
            }
            sycl::group_barrier(it.get_group());
            float o = 0.0f;
            for (int64_t j = 0; j <= i; ++j) o += sc[j] * v[((b * L + j) * KV + kh) * HD + t];
            out[((b * L + i) * H + hh) * HD + t] = o;
        });
    });
    return 0;
    NS_CATCH
}

int ns_lts_attn_bwd(ns_gpu* g, const float* dout, const float* q, const float* k, const float* v, const float* p, int64_t B, int64_t L, int64_t H,
                    int64_t KV, float scale, float* ds, float* dq, float* dk, float* dv) {
    NS_TRY
    if (B <= 0 || L <= 0) return 0;
    if (L > LMAX || H % KV) return ns_fail("ns_lts_attn_bwd: sequences of at most 4096, H a multiple of KV");
    const int64_t grp = H / KV;
    // a query row: dP = dO . v_j, ds = p (dP - sum_j p dP), dq = scale * sum_j ds k_j
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> dol(sycl::range<1>(HD), h);
        sycl::local_accessor<float, 1> dp(sycl::range<1>(L), h);
        h.parallel_for(sycl::nd_range<1>(B * H * L * HD, HD), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0);
            const int64_t i = gi % L, hh = (gi / L) % H, b = gi / (L * H), kh = hh / grp;
            const int t = (int) it.get_local_id(0);
            dol[t] = dout[((b * L + i) * H + hh) * HD + t];
            sycl::group_barrier(it.get_group());
            const float* pr = p + ((b * H + hh) * L + i) * L;
            float di = 0.0f;
            for (int64_t j = t; j <= i; j += HD) {
                const float* vr = v + ((b * L + j) * KV + kh) * HD;
                float s = 0.0f;
                for (int d = 0; d < HD; ++d) s += dol[d] * vr[d];
                dp[j] = s;
                di += pr[j] * s;
            }
            di = sum_wg(it, di);
            float* dr = ds + ((b * H + hh) * L + i) * L;
            for (int64_t j = t; j < L; j += HD) {
                const float d = j <= i ? pr[j] * (dp[j] - di) : 0.0f;
                if (j <= i) dp[j] = d;
                dr[j] = d;
            }
            sycl::group_barrier(it.get_group());
            float acc = 0.0f;
            for (int64_t j = 0; j <= i; ++j) acc += dp[j] * k[((b * L + j) * KV + kh) * HD + t];
            dq[((b * L + i) * H + hh) * HD + t] = acc * scale;
        });
    });
    // a key row: dk = scale * sum over its query heads and later rows of ds q_i, dv = sum of p dO_i
    g->q.parallel_for(sycl::nd_range<1>(B * KV * L * HD, HD), [=](sycl::nd_item<1> it) {
        const int64_t gi = it.get_group(0);
        const int64_t j = gi % L, kh = (gi / L) % KV, b = gi / (L * KV);
        const int t = (int) it.get_local_id(0);
        float ak = 0.0f, av = 0.0f;
        for (int64_t e = 0; e < grp; ++e) {
            const int64_t hh = kh * grp + e;
            const float* dsc = ds + (b * H + hh) * L * L + j;
            const float* pc = p + (b * H + hh) * L * L + j;
            for (int64_t i = j; i < L; ++i) {
                const int64_t row = ((b * L + i) * H + hh) * HD + t;
                ak += dsc[i * L] * q[row];
                av += pc[i * L] * dout[row];
            }
        }
        dk[((b * L + j) * KV + kh) * HD + t] = ak * scale;
        dv[((b * L + j) * KV + kh) * HD + t] = av;
    });
    return 0;
    NS_CATCH
}

int ns_lts_swiglu(ns_gpu* g, const float* gate, const float* up, int64_t n, float* act) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float x = gate[i];
        act[i] = x / (1.0f + sycl::exp(-x)) * up[i];
    });
    return 0;
    NS_CATCH
}

int ns_lts_swiglu_bwd(ns_gpu* g, const float* dact, const float* gate, const float* up, int64_t n, float* dgate, float* dup) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float x = gate[i], s = 1.0f / (1.0f + sycl::exp(-x)), d = dact[i];
        dup[i] = d * x * s;
        dgate[i] = d * up[i] * s * (1.0f + x * (1.0f - s));
    });
    return 0;
    NS_CATCH
}

int ns_lts_xent(ns_gpu* g, float* logits, int64_t ld, int64_t rows, int64_t V, const int32_t* targets, float weight, float* loss) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int t = (int) it.get_local_id(0);
        float* x = logits + r * ld;
        const int32_t tg = targets[r];
        const float xt = x[tg];
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t j = t; j < V; j += WG) mx = sycl::fmax(mx, x[j]);
        mx = max_wg(it, mx);
        float s = 0.0f;
        for (int64_t j = t; j < V; j += WG) s += sycl::exp(x[j] - mx);
        s = sum_wg(it, s);
        if (t == 0) loss[r] = sycl::log(s) + mx - xt;
        const float inv = 1.0f / s;
        for (int64_t j = t; j < V; j += WG) x[j] = weight * (sycl::exp(x[j] - mx) * inv - (j == tg ? 1.0f : 0.0f));
    });
    return 0;
    NS_CATCH
}

int ns_lts_scatter(ns_gpu* g, float* dst, int64_t ldd, const float* src, int64_t lds, const int32_t* idx, int64_t n, int64_t width, int acc) {
    NS_TRY
    if (n <= 0 || width <= 0) return 0;
    g->q.parallel_for(sycl::range<2>(n, width), [=](sycl::id<2> id) {
        const int64_t i = id[0], c = id[1];
        float* d = dst + (int64_t) idx[i] * ldd + c;
        const float v = src[i * lds + c];
        if (acc) *d += v;
        else *d = v;
    });
    return 0;
    NS_CATCH
}

int ns_lts_gather(ns_gpu* g, float* dst, int64_t ldd, const float* src, int64_t lds, const int32_t* idx, int64_t n, int64_t width) {
    NS_TRY
    if (n <= 0 || width <= 0) return 0;
    g->q.parallel_for(sycl::range<2>(n, width), [=](sycl::id<2> id) {
        const int64_t i = id[0], c = id[1];
        dst[i * ldd + c] = src[(int64_t) idx[i] * lds + c];
    });
    return 0;
    NS_CATCH
}

int ns_lts_add_row(ns_gpu* g, float* y, int64_t ldy, int64_t rows, int64_t n, const float* x, float a) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    g->q.parallel_for(sycl::range<2>(rows, n), [=](sycl::id<2> id) { y[id[0] * ldy + id[1]] += a * x[id[1]]; });
    return 0;
    NS_CATCH
}

int ns_lts_copy(ns_gpu* g, float* dst, int64_t ldd, const float* src, int64_t lds, int64_t rows, int64_t n) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    g->q.parallel_for(sycl::range<2>(rows, n), [=](sycl::id<2> id) { dst[id[0] * ldd + id[1]] = src[id[0] * lds + id[1]]; });
    return 0;
    NS_CATCH
}

int ns_lts_fill(ns_gpu* g, float* x, int64_t n, float v) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] = v; });
    return 0;
    NS_CATCH
}

int ns_lts_axpy(ns_gpu* g, float* y, const float* x, int64_t n, float a) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { y[i] += a * x[i]; });
    return 0;
    NS_CATCH
}

int ns_lts_silu(ns_gpu* g, float* x, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float v = x[i];
        x[i] = v / (1.0f + sycl::exp(-v));
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
