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

int ns_video_sam31_attention_ex(ns_gpu *g, const float *q, const float *k, const float *v, float *out, float *tmp,
                                int m, int n, int d, int side, int heads, const float *bias) {
    NS_TRY
    int batches = side ? 16 * 5184 / m : heads;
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
    if (bias)
        g->q.parallel_for(sycl::range<1>(batches * m * n), [=](sycl::id<1> id) {
            int i = id[0];
            // The first decoder query is the presence token. It has no box bias.
            int row = i / n % m, col = i % n, head = i / n / m;
            if (row > 0) {
                int off = ((row - 1) * 72) * heads + head;
                s[i] += bias[off + col % 72 * heads] + bias[(m - 1) * 72 * heads + off + col / 72 * heads];
            }
        });
    if (!side && heads == 16)
        g->q.parallel_for(sycl::range<1>(batches * m * n), [=](sycl::id<1> id) {
            int i = id[0];
            if (i % n > i / n % m)
                s[i] = -INFINITY;
        });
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

int ns_video_sam31_attention(ns_gpu *g, const float *q, const float *k, const float *v, float *out, float *tmp, int m,
                             int n, int d, int side) {
    return ns_video_sam31_attention_ex(g, q, k, v, out, tmp, m, n, d, side, side ? 16 : 8, nullptr);
}
// Detector feature pyramid, nearest-neighbor upsampling with skip addition.
int ns_video_sam31_fpn(ns_gpu *g, const float *x, const float *skip, float *y, int s) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>(s * s * 256), [=](sycl::id<1> id) {
        int i = id[0], p = i / 256;
        y[i] = skip[i] + x[(p / s / 2 * (s / 2) + p % s / 2) * 256 + i % 256];
    });
    return 0;
    NS_CATCH
}
// Eight groups of 32 channels per image, channels last.
int ns_video_sam31_group(ns_gpu *g, const float *x, const float *w, const float *b, float *y, int pixels) {
    NS_TRY
    g->q.parallel_for(sycl::nd_range<1>(8 * 256, 256), [=](sycl::nd_item<1> it) {
        int off = it.get_group(0) * 32, lane = it.get_local_id(0), n = pixels * 32;
        float sum = 0;
        for (int j = lane; j < n; j += 256)
            sum += x[j / 32 * 256 + off + j % 32];
        float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / n;
        sum = 0;
        for (int j = lane; j < n; j += 256) {
            float v = x[j / 32 * 256 + off + j % 32] - mean;
            sum += v * v;
        }
        float r = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / n + 1e-5f);
        for (int j = lane; j < n; j += 256) {
            int c = off + j % 32, i = j / 32 * 256 + c;
            y[i] = sycl::fmax(0.f, (x[i] - mean) * r * w[c] + b[c]);
        }
    });
    return 0;
    NS_CATCH
}
// Stride-two 3x3 padded and non-overlapping 2x2 or 4x4 prompt convolutions.
int ns_video_sam31_down(ns_gpu *g, const float *x, float *y, int side, int c, int k) {
    NS_TRY
    const int stride = k == 3 ? 2 : k, pad = k == 3 ? 1 : 0;
    g->q.parallel_for(sycl::range<1>(side * side * c * k * k), [=](sycl::id<1> id) {
        int i = id[0], p = i / (c * k * k), r = p / side * stride + i / k % k - pad,
            s = p % side * stride + i % k - pad;
        int w = side * stride;
        y[i] = (r < 0 || r >= w || s < 0 || s >= w) ? 0.f : x[(r * w + s) * c + i / (k * k) % c];
    });
    return 0;
    NS_CATCH
}
int ns_video_sam31_depth(ns_gpu *g, const float *x, const float *w, const float *b, float *y) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>(72 * 72 * 256), [=](sycl::id<1> id) {
        int i = id[0], p = i / 256, c = i % 256;
        float sum = b[c];
        for (int j = 0; j < 49; j++) {
            int r = p / 72 + j / 7 - 3, s = p % 72 + j % 7 - 3;
            if (r >= 0 && s >= 0 && r < 72 && s < 72)
                sum += x[(r * 72 + s) * 256 + c] * w[c * 49 + j];
        }
        y[i] = sum;
    });
    return 0;
    NS_CATCH
}
int ns_video_sam31_scale(ns_gpu *g, float *x, const float *gamma) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>(72 * 72 * 256), [=](sycl::id<1> id) { x[id[0]] *= gamma[id[0] % 256]; });
    return 0;
    NS_CATCH
}
// Sample a planar square with half-pixel centers, matching align_corners=false.
static inline float sample_plane(const float *t, int src, int dst, int p) {
    float u = sycl::clamp((p % dst + .5f) * src / dst - .5f, 0.f, float(src - 1));
    float v = sycl::clamp((p / dst + .5f) * src / dst - .5f, 0.f, float(src - 1));
    int a = int(u), b = int(v), aa = sycl::min(a + 1, src - 1), bb = sycl::min(b + 1, src - 1);
    return sycl::mix(sycl::mix(t[b * src + a], t[b * src + aa], u - a),
                     sycl::mix(t[bb * src + a], t[bb * src + aa], u - a), v - b);
}
// Activate at the model's image resolution before resampling for memory.
int ns_video_sam31_mux(ns_gpu *g, const float *x, float *y, int count, int mode) {
    NS_TRY
    int size = mode == 3 ? 288 : 1008;
    g->q.parallel_for(sycl::range<1>(size * size * count), [=](sycl::id<1> id) {
        int i = id[0];
        if (mode == 3) {
            y[i] = sample_plane(x, 252, 288, i);
            return;
        }
        float z = sample_plane(x + i / (1008 * 1008) * 288 * 288, 288, 1008, i % (1008 * 1008));
        if (mode == 2)
            y[i] = z > 0 ? 1.f : 0.f;
        else
            y[i] = mode == 1 ? (z > 0 ? 1.f : -1.f) : sycl::tanh(.5f * z);
    });
    return 0;
    NS_CATCH
}
int ns_video_sam31_pack(ns_gpu *g, const float *x, float *y, int count, int first) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>(1152 * 1152 * 32), [=](sycl::id<1> id) {
        int i = id[0], j = i % 32;
        if (j >= count) {
            y[i] = (j >= 16 && j < 16 + count && first) ? 1.f : 0.f;
            return;
        }
        y[i] = sample_plane(x + j * 1008 * 1008, 1008, 1152, i / 32);
    });
    return 0;
    NS_CATCH
}
// Leave object pointer tokens after the spatial rows unrotated.
int ns_video_sam31_rope(ns_gpu *g, float *x, int rows) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>(rows * 128), [=](sycl::id<1> id) {
        int i = id[0] * 2, p = i / 256 % 5184, j = i % 32;
        float angle = (j < 16 ? p % 72 : p / 72) * sycl::pow(10000.f, -float(j % 16) / 16);
        float a = x[i], b = x[i + 1], cs = sycl::cos(angle), sn = sycl::sin(angle);
        x[i] = a * cs - b * sn;
        x[i + 1] = a * sn + b * cs;
    });
    return 0;
    NS_CATCH
}

// Sample normalized point coordinates or average an adaptive ROIAlign grid
// over each of 7x7 bins. Output uses the checkpoint's C,H,W filter order.
int ns_video_sam31_sample(ns_gpu *g, const float *x, const float *coords, float *out, int n, int boxes) {
    NS_TRY
    const int nbin = boxes ? 49 : 1;
    g->q.parallel_for(sycl::range<1>(n * 256 * nbin), [=](sycl::id<1> id) {
        int i = id[0], bin = i % nbin, c = i / nbin % 256;
        const float *a = coords + (i / nbin / 256) * (boxes ? 4 : 2);
        float u = a[0] * 72 - .5f, v = a[1] * 72 - .5f, dx = 0, dy = 0;
        int nx = 1, ny = 1;
        if (boxes) {
            dx = sycl::fmax(1.f, a[2] * 72) / 7;
            dy = sycl::fmax(1.f, a[3] * 72) / 7;
            nx = int(sycl::ceil(dx));
            ny = int(sycl::ceil(dy));
            u = (a[0] - .5f * a[2]) * 72 + bin % 7 * dx;
            v = (a[1] - .5f * a[3]) * 72 + bin / 7 * dy;
        }
        float sum = 0;
        for (int r = 0; r < ny; r++)
            for (int s = 0; s < nx; s++) {
                float xx = u + (s + .5f) * dx / nx, yy = v + (r + .5f) * dy / ny;
                if (boxes && (xx > 72 || yy > 72))
                    continue;
                int l = int(sycl::floor(xx)), t = int(sycl::floor(yy));
                for (int j = 0; j < 4; j++) {
                    int p = l + j % 2, q = t + j / 2;
                    if (!boxes && (p < 0 || q < 0 || p >= 72 || q >= 72))
                        continue;
                    float weight = (j % 2 ? xx - l : 1 - (xx - l)) * (j / 2 ? yy - t : 1 - (yy - t));
                    sum += weight * x[(sycl::clamp(q, 0, 71) * 72 + sycl::clamp(p, 0, 71)) * 256 + c];
                }
            }
        out[i] = sum / (nx * ny);
    });
    return 0;
    NS_CATCH
}
