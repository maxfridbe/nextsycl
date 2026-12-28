// SAM 3.1 interactive encoder and decoder. See reference/sam31 for provenance.
#include "sam31.h"
#include "ns_internal.hpp"
#include <oneapi/mkl.hpp>
#ifndef __SYCL_DEVICE_ONLY__
#pragma float_control(precise, on)
#endif
using oneapi::mkl::transpose;
namespace blas = oneapi::mkl::blas::row_major;

int ns_video_sam31_linear(ns_gpu *g, const float *x, const float *w, const float *bias, float *y, int m, int n, int k) {
    NS_TRY
    blas::gemm(g->q, transpose::nontrans, transpose::trans, m, n, k, 1.f, x, k, w, k, 0.f, y, n);
    if (bias)
        g->q.parallel_for(sycl::range<1>(m * n), [=](sycl::id<1> id) {
            int i = id[0];
            y[i] += bias[i % n];
        });
    return 0;
    NS_CATCH
}

int ns_video_sam31_add(ns_gpu *g, const float *a, const float *b, float *y, int count, int period, int act) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
        int i = id[0];
        float v = a[i] + (b ? b[i % period] : 0.f);
        y[i] = act == 1 ? 0.5f * v * (1.f + sycl::erf(v * 0.7071067811865475f)) : act == 2 ? sycl::fmax(v, 0.f) : v;
    });
    return 0;
    NS_CATCH
}

int ns_video_sam31_norm(ns_gpu *g, const float *x, const float *w, const float *bias, float *y, int rows, int c,
                        float eps) {
    NS_TRY
    g->q.parallel_for(sycl::nd_range<1>(rows * 128, 128), [=](sycl::nd_item<1> it) {
        int off = it.get_group(0) * c, lane = it.get_local_id(0);
        float a = 0;
        for (int j = lane; j < c; j += 128)
            a += x[off + j];
        float mean = sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>()) / c;
        a = 0;
        for (int j = lane; j < c; j += 128) {
            float d = x[off + j] - mean;
            a += d * d;
        }
        float r = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), a, sycl::plus<float>()) / c + eps);
        for (int j = lane; j < c; j += 128)
            y[off + j] = (x[off + j] - mean) * r * w[j] + bias[j];
    });
    return 0;
    NS_CATCH
}

int ns_video_sam31_spatial(ns_gpu *g, const float *x, float *y, int side, int c, int up) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>(side * side * c * (up ? 4 : 9)), [=](sycl::id<1> id) {
        int i = id[0];
        if (up) {
            int p = i / c, row = p / (side * 2), col = p % (side * 2);
            y[i] = x[(((row / 2) * side + col / 2) * c + i % c) * 4 + row % 2 * 2 + col % 2];
        } else {
            int p = i / (9 * c), r = p / side + i % 9 / 3 - 1, s = p % side + i % 3 - 1;
            y[i] = r < 0 || s < 0 || r >= side || s >= side ? 0.f : x[(r * side + s) * c + i / 9 % c];
        }
    });
    return 0;
    NS_CATCH
}

// Map a head-major vector in the partitioned grid back to a raster token.
static inline int raster(int batch, int t, int side) {
    if (!side)
        return t;
    int win = batch / 16;
    return (win / (72 / side) * side + t / side) * 72 + win % (72 / side) * side + t % side;
}

int ns_video_sam31_attention(ns_gpu *g, const float *q, const float *k, const float *v, float *out, float *tmp, int m,
                             int n, int d, int side) {
    NS_TRY
    int heads = side ? 16 : 8, batches = side ? 16 * 5184 / m : 8;
    int nq = batches * m * d, nk = batches * n * d;
    float *a = tmp, *b = a + nq, *c = b + nk, *z = c + nk, *s = z + nq;
    for (int part = 0; part < 3; part++) {
        int tokens = part ? n : m;
        const float *src = part == 0 ? q : part == 1 ? k : v;
        float *dst = part == 0 ? a : part == 1 ? b : c;
        g->q.parallel_for(sycl::range<1>(batches * tokens * d / 2), [=](sycl::id<1> id) {
            int i = id[0] * 2, batch = i / d / tokens, t = i / d % tokens, j = i % d;
            int row = raster(batch, t, side);
            int off = side ? row * 3072 + part * 1024 : row * d * heads;
            off += batch % heads * d + j;
            float u = src[off], w = src[off + 1];
            if (side && part != 2) {
                float theta = (j < 32 ? t % side : t / side) * (24.f / side) * sycl::pow(10000.f, -float(j % 32) / 32);
                float cs = sycl::cos(theta), sn = sycl::sin(theta);
                dst[i] = u * cs - w * sn;
                dst[i + 1] = u * sn + w * cs;
            } else {
                dst[i] = u;
                dst[i + 1] = w;
            }
        });
    }
    blas::gemm_batch(g->q, transpose::nontrans, transpose::trans, m, n, d, 1.f / std::sqrt(float(d)), a, d, m * d, b, d,
                     n * d, 0.f, s, n, m * n, batches);
    g->q.parallel_for(sycl::nd_range<1>(batches * m * 128, 128), [=](sycl::nd_item<1> it) {
        float *row = s + it.get_group(0) * n;
        int lane = it.get_local_id(0);
        float mx = -INFINITY;
        for (int j = lane; j < n; j += 128)
            mx = sycl::fmax(mx, row[j]);
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        float sum = 0;
        for (int j = lane; j < n; j += 128) {
            float e = sycl::exp(row[j] - mx);
            row[j] = e;
            sum += e;
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        for (int j = lane; j < n; j += 128)
            row[j] /= sum;
    });
    blas::gemm_batch(g->q, transpose::nontrans, transpose::nontrans, m, d, n, 1.f, s, n, m * n, c, d, n * d, 0.f, z, d,
                     m * d, batches);
    g->q.parallel_for(sycl::range<1>(nq), [=](sycl::id<1> id) {
        int i = id[0], batch = i / d / m;
        out[(raster(batch, i / d % m, side) * heads + batch % heads) * d + i % d] = z[i];
    });
    return 0;
    NS_CATCH
}
