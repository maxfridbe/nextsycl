// vi.cpp: the voice isolator engine's own kernels (vi.h) - the plain, correct ops of its network in float32: oneMKL's
// products, row kernels (norms, softmax), the band encoders' inputs, rotary positions, attention over a frame's bands,
// Mamba's convolution and selective scan, the decoder's outputs gathered into bins. The engine's silo
// (silo/vis.h) has the tuned ones it takes when it is there.
#include "ns.h"
#include "ns_internal.hpp"
#include "vi.h"

#include <oneapi/mkl.hpp>
#include <sycl/sycl.hpp>
#include <cmath>

// the audio kernels build with the compiler's fast floating point; these are checked against PyTorch's float32 on the
// CPU, so they round as written (no reassociation, the library's accurate exp / log / erf / tanh)
#pragma float_control(precise, on, push)

namespace {

// the token row of sequence q's element t (vi.h's geometry)
inline int64_t seq_row(int64_t q, int64_t t, int64_t nc, int64_t sa, int64_t sc, int64_t st) {
    return (q / nc) * sa + (q % nc) * sc + t * st;
}

// a work-group's sum of v (lanes of one group; every lane gets it)
inline float group_sum(const sycl::nd_item<1>& it, float v) {
    return sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
}

}  // namespace

extern "C" {

int ns_audio_vi_gemm(ns_gpu* g, int trans_b, int64_t M, int64_t N, int64_t K, const float* a, int64_t lda, int64_t sa,
                     const float* b, int64_t ldb, int64_t sb, float* c, int64_t ldc, int64_t sc, float beta, int64_t batch) {
    NS_TRY
    if (M <= 0 || N <= 0 || batch <= 0) return 0;
    if (K <= 0) return ns_fail("ns_audio_vi_gemm: K must be positive");
    using oneapi::mkl::transpose;
    const transpose tb = trans_b ? transpose::trans : transpose::nontrans;
    if (batch == 1)
        oneapi::mkl::blas::row_major::gemm(g->q, transpose::nontrans, tb, M, N, K, 1.0f, a, lda, b, ldb, beta, c, ldc);
    else
        oneapi::mkl::blas::row_major::gemm_batch(g->q, transpose::nontrans, tb, M, N, K, 1.0f, a, lda, sa, b, ldb, sb, beta, c, ldc, sc, batch);
    return 0;
    NS_CATCH
}

int ns_audio_vi_fill_bias(ns_gpu* g, float* out, int64_t batch, int64_t rows, int64_t n, int64_t ldo, int64_t sout, const float* bias,
                          int64_t sbias) {
    NS_TRY
    if (batch <= 0 || rows <= 0 || n <= 0) return 0;
    g->q.parallel_for(sycl::range<3>((size_t) batch, (size_t) rows, (size_t) n), [=](sycl::id<3> id) {
        out[id[0] * sout + id[1] * ldo + id[2]] = bias[id[0] * sbias + id[2]];
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_layer_norm(ns_gpu* g, const float* x, int64_t ldx, int64_t rows, int64_t C, const float* w, const float* b, int64_t group_rows,
                           float eps, const float* pre_scale, const float* pre_shift, float* out, int64_t ldo) {
    NS_TRY
    if (rows <= 0) return 0;
    if (C <= 0 || C > 4096 || group_rows <= 0) return ns_fail("ns_audio_vi_layer_norm: 1 to 4,096 columns, positive group rows");
    constexpr int WG = 256;
    g->q.parallel_for(sycl::nd_range<1>((size_t) rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const float* xr = x + r * ldx;
        auto val = [&](int64_t j) { return pre_scale ? xr[j] * (1.0f + pre_scale[j]) + pre_shift[j] : xr[j]; };
        float s = 0.0f;
        for (int64_t j = lid; j < C; j += WG) s += val(j);
        const float mean = group_sum(it, s) / (float) C;
        float v = 0.0f;
        for (int64_t j = lid; j < C; j += WG) {
            const float d = val(j) - mean;
            v += d * d;
        }
        const float rstd = 1.0f / sycl::sqrt(group_sum(it, v) / (float) C + eps);
        const int64_t gi = r / group_rows;
        const float* wr = w + gi * C;
        const float* br = b + gi * C;
        // every lane read its values before any writes (in place): the sums above are barriers
        float* o = out + r * ldo;
        for (int64_t j = lid; j < C; j += WG) o[j] = (val(j) - mean) * rstd * wr[j] + br[j];
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_band_in(ns_gpu* g, const float* spec, int64_t frames, int64_t bins, int64_t bands, const int32_t* edges, const float* lnw,
                        const float* lnb, int64_t kmax, float eps, float* out) {
    NS_TRY
    if (frames <= 0 || bands <= 0) return 0;
    if (kmax <= 0 || kmax > 1024) return ns_fail("ns_audio_vi_band_in: 1 to 1,024 inputs a band");
    constexpr int WG = 64;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (frames * bands) * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t gi = it.get_group(0), b = gi / frames, f = gi % frames;
        const int lid = (int) it.get_local_id(0);
        const int64_t start = edges[b], n = 2 * (int64_t) (edges[b + 1] - edges[b]);
        const float* src = spec + (f * bins + start) * 2;
        float s = 0.0f;
        for (int64_t j = lid; j < n; j += WG) s += src[j];
        const float mean = group_sum(it, s) / (float) n;
        float v = 0.0f;
        for (int64_t j = lid; j < n; j += WG) {
            const float d = src[j] - mean;
            v += d * d;
        }
        const float rstd = 1.0f / sycl::sqrt(group_sum(it, v) / (float) n + eps);
        float* o = out + (b * frames + f) * kmax;
        for (int64_t j = lid; j < kmax; j += WG) o[j] = j < n ? (src[j] - mean) * rstd * lnw[b * kmax + j] + lnb[b * kmax + j] : 0.0f;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_rope(ns_gpu* g, float* qkv, int64_t ld, int64_t rows, int64_t len, int64_t heads, int64_t D, int64_t width, const float* cs) {
    NS_TRY
    if (rows <= 0) return 0;
    if (len <= 0 || D % 2) return ns_fail("ns_audio_vi_rope: a positive length, an even head size");
    const int64_t half = D / 2;
    g->q.parallel_for(sycl::range<3>((size_t) rows, (size_t) (2 * heads), (size_t) half), [=](sycl::id<3> id) {
        const int64_t r = id[0], qk = id[1] / heads, h = id[1] % heads, i = id[2];
        const int64_t t = r % len;
        float* p = qkv + r * ld + qk * width + h * D;
        const float c = cs[(t * half + i) * 2], s = cs[(t * half + i) * 2 + 1];
        const float x1 = p[i], x2 = p[i + half];
        p[i] = x1 * c - x2 * s;
        p[i + half] = x1 * s + x2 * c;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_softmax(ns_gpu* g, float* s, int64_t ld, int64_t rows, int64_t n, float scale, int causal) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    constexpr int WG = 256;
    g->q.parallel_for(sycl::nd_range<1>((size_t) rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        float* row = s + r * ld;
        const int64_t upto = causal ? r % n + 1 : n;
        float m = -INFINITY;
        for (int64_t j = lid; j < upto; j += WG) m = sycl::fmax(m, row[j] * scale);
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float sum = 0.0f;
        for (int64_t j = lid; j < upto; j += WG) sum += sycl::exp(row[j] * scale - m);
        sum = group_sum(it, sum);
        for (int64_t j = lid; j < n; j += WG) row[j] = j < upto ? sycl::exp(row[j] * scale - m) / sum : 0.0f;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_exclusive(ns_gpu* g, float* o, int64_t ldo, const float* v, int64_t ldv, int64_t rows, int64_t heads, int64_t D) {
    NS_TRY
    if (rows <= 0) return 0;
    if (D != 64) return ns_fail("ns_audio_vi_exclusive: heads of 64");
    // a sub-group of 16 a (token, head): 4 values a lane
    constexpr int SG = 16;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (rows * heads) * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int64_t gi = it.get_group(0), r = gi / heads, h = gi % heads;
        const int lid = (int) it.get_local_id(0);
        float* op = o + r * ldo + h * D;
        const float* vp = v + r * ldv + h * D;
        float ov = 0.0f, vv = 0.0f;
        for (int j = lid; j < D; j += SG) {
            ov += op[j] * vp[j];
            vv += vp[j] * vp[j];
        }
        ov = group_sum(it, ov);
        vv = group_sum(it, vv);
        const float coef = ov / sycl::fmax(vv, 1e-6f);
        for (int j = lid; j < D; j += SG) op[j] = op[j] - coef * vp[j];
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_attention_short(ns_gpu* g, const float* qkv, int64_t ld, int64_t width, float* out, int64_t ldo, int64_t na, int64_t sa,
                                int64_t nc, int64_t sc, int64_t len, int64_t st, int64_t heads, int64_t D, float scale, int exclusive) {
    NS_TRY
    constexpr int L = 64, DD = 64;
    if (na * nc <= 0 || len <= 0) return 0;
    if (len > L || D != DD) return ns_fail("ns_audio_vi_attention_short: sequences of at most 64, heads of 64");
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv(sycl::range<1>(2 * L * DD), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (na * nc * heads) * L, L), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0), q = gi / heads, hh = gi % heads;
            const int t = (int) it.get_local_id(0);
            float* ks = &kv[0];
            float* vs = &kv[L * DD];
            for (int i = t; i < len * DD; i += L) {
                const int j = i / DD, d = i % DD;
                const float* row = qkv + seq_row(q, j, nc, sa, sc, st) * ld;
                ks[i] = row[width + hh * DD + d];
                vs[i] = row[2 * width + hh * DD + d];
            }
            sycl::group_barrier(it.get_group());
            if (t >= len) return;
            const int64_t row = seq_row(q, t, nc, sa, sc, st);
            const float* qp = qkv + row * ld + hh * DD;
            float qv[DD];
            for (int d = 0; d < DD; ++d) qv[d] = qp[d];
            float p[L];
            float m = -INFINITY;
            for (int j = 0; j < len; ++j) {
                float s = 0.0f;
                for (int d = 0; d < DD; ++d) s += qv[d] * ks[j * DD + d];
                p[j] = s * scale;
                m = sycl::fmax(m, p[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < len; ++j) {
                p[j] = sycl::exp(p[j] - m);
                sum += p[j];
            }
            float* op = out + row * ldo + hh * DD;
            float ov = 0.0f, vv = 0.0f;
            const float* vself = vs + t * DD;
            for (int d = 0; d < DD; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < len; ++j) acc += p[j] * vs[j * DD + d];
                acc /= sum;
                qv[d] = acc;
                ov += acc * vself[d];
                vv += vself[d] * vself[d];
            }
            const float coef = exclusive ? ov / sycl::fmax(vv, 1e-6f) : 0.0f;
            for (int d = 0; d < DD; ++d) op[d] = exclusive ? qv[d] - coef * vself[d] : qv[d];
        });
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_gelu(ns_gpu* g, float* x, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + sycl::erf(v * 0.70710678118654752f));
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_add(ns_gpu* g, float* dst, int64_t ldd, const float* src, int64_t lds, int64_t rows, int64_t n) {
    NS_TRY
    if (rows <= 0 || n <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) rows, (size_t) n), [=](sycl::id<2> id) { dst[id[0] * ldd + id[1]] += src[id[0] * lds + id[1]]; });
    return 0;
    NS_CATCH
}

int ns_audio_vi_conv_silu(ns_gpu* g, const float* x, int64_t ldx, int64_t inner, const float* w, const float* bias, int64_t na, int64_t sa,
                          int64_t nc, int64_t sc, int64_t len, int64_t st, int reverse, const float* tail, float* out, int64_t ldo) {
    NS_TRY
    const int64_t seqs = na * nc;
    if (seqs <= 0 || len <= 0) return 0;
    g->q.parallel_for(sycl::range<3>((size_t) seqs, (size_t) len, (size_t) inner), [=](sycl::id<3> id) {
        const int64_t q = id[0], t = id[1], c = id[2];
        float acc = bias[c];
        for (int k = 0; k < 4; ++k) {
            const int64_t j = reverse ? t + 3 - k : t - 3 + k;
            float u = 0.0f;
            if (j >= 0 && j < len) u = x[seq_row(q, j, nc, sa, sc, st) * ldx + c];
            else if (j < 0 && tail && !reverse) u = tail[(q * 3 + (3 + j)) * inner + c];
            acc += w[c * 4 + k] * u;
        }
        out[seq_row(q, t, nc, sa, sc, st) * ldo + c] = acc / (1.0f + sycl::exp(-acc));
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_conv_tail(ns_gpu* g, const float* x, int64_t ldx, int64_t inner, int64_t na, int64_t sa, int64_t nc, int64_t sc, int64_t st,
                          int64_t at, float* tail) {
    NS_TRY
    const int64_t seqs = na * nc;
    if (seqs <= 0) return 0;
    g->q.parallel_for(sycl::range<3>((size_t) seqs, 3, (size_t) inner), [=](sycl::id<3> id) {
        const int64_t q = id[0], k = id[1], c = id[2];
        const int64_t j = at - 2 + k;
        tail[(q * 3 + k) * inner + c] = j >= 0 ? x[seq_row(q, j, nc, sa, sc, st) * ldx + c] : 0.0f;
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_scan(ns_gpu* g, const float* u, int64_t ldu, const float* dt, int64_t lddt, const float* xp, int64_t ldxp, int64_t r,
                     const float* z, int64_t ldz, const float* a, const float* d, int64_t inner, int64_t n, int64_t na, int64_t sa, int64_t nc,
                     int64_t sc, int64_t len, int64_t st, int reverse, const float* h_in, float* h_out, int64_t at, float* y, int64_t ldy) {
    NS_TRY
    constexpr int N = 16;
    const int64_t seqs = na * nc;
    if (seqs <= 0 || len <= 0) return 0;
    if (n < 1 || n > N) return ns_fail("ns_audio_vi_scan: a state of 1 to 16");
    g->q.parallel_for(sycl::range<2>((size_t) seqs, (size_t) inner), [=](sycl::id<2> id) {
        const int64_t q = id[0], c = id[1];
        float h[N], rate[N];
        for (int s = 0; s < N; ++s) {
            rate[s] = s < n ? a[c * n + s] : 0.0f;
            h[s] = (s < n && h_in) ? h_in[(q * inner + c) * n + s] : 0.0f;
        }
        const float skip = d[c];
        for (int64_t i = 0; i < len; ++i) {
            const int64_t t = reverse ? len - 1 - i : i;
            const int64_t row = seq_row(q, t, nc, sa, sc, st);
            const float x = dt[row * lddt + c];
            const float step = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
            const float uu = u[row * ldu + c];
            const float drive = step * uu;
            const float* bc = xp + row * ldxp + r;
            float out = 0.0f;
            for (int s = 0; s < N; ++s) {
                if (s < n) {
                    h[s] = sycl::exp(step * rate[s]) * h[s] + drive * bc[s];
                    out += h[s] * bc[n + s];
                }
            }
            const float zz = z[row * ldz + c];
            y[row * ldy + c] = (out + uu * skip) * (zz / (1.0f + sycl::exp(-zz)));
            if (h_out && t == at)
                for (int s = 0; s < N; ++s)
                    if (s < n) h_out[(q * inner + c) * n + s] = h[s];
        }
    });
    return 0;
    NS_CATCH
}

int ns_audio_vi_gather_raw(ns_gpu* g, const float* y, int64_t ld, int64_t frames, int64_t bins, int64_t bands, const int32_t* edges, float* raw) {
    NS_TRY
    if (frames <= 0 || bins <= 0) return 0;
    // the band of each bin by a search of the edges (46 bands: a few steps)
    g->q.parallel_for(sycl::range<2>((size_t) frames, (size_t) bins), [=](sycl::id<2> id) {
        const int64_t f = id[0], k = id[1];
        int64_t lo = 0, hi = bands - 1;
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (edges[mid] <= k) lo = mid; else hi = mid - 1;
        }
        const float* src = y + (lo * frames + f) * ld + (k - edges[lo]) * 4;
        float* dst = raw + (f * bins + k) * 4;
        for (int c = 0; c < 4; ++c) dst[c] = src[c];
    });
    return 0;
    NS_CATCH
}

}  // extern "C"

#pragma float_control(pop)
