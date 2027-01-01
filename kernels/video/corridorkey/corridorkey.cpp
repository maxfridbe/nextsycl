// CorridorKey 2.0. FP32 primitives for the offline-specialized graph.
#include "corridorkey.h"
#include "ns_internal.hpp"
#include <oneapi/mkl.hpp>
#include <string_view>
using oneapi::mkl::transpose;
namespace blas = oneapi::mkl::blas::row_major;

extern "C" int ns_video_corridorkey_run(ns_gpu *g, const char *name, float *out, const float *a, const float *b,
                                        const float *c, const int32_t *s, float scale) {
    NS_TRY
    std::string_view op(name);
    int n = s[0], na = s[1], nb = s[2], nc = s[3];
    const int *d = s + 4;
    if (op == "mm") {
        int batch = d[0], m = d[1], cols = d[2], k = d[3];
        if (batch == 1)
            blas::gemm(g->q, transpose::nontrans, transpose::nontrans, m, cols, k, 1.f, a, k, b, cols, 0.f, out,
                       cols);
        else
            blas::gemm_batch(g->q, transpose::nontrans, transpose::nontrans, m, cols, k, 1.f, a, k, m * k, b, cols,
                             k * cols, 0.f, out, cols, m * cols, batch);
    } else if (op == "map") {
        // Concatenation, window rearrangement, view materialization and zero padding.
        auto indices = reinterpret_cast<const int32_t *>(a);
        g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
            int i = id[0], j = indices[i];
            out[i] = j < 0 ? 0.f : j < nb ? b[j] : j - nb < nc ? c[j - nb] : 0.f;
        });
    } else if (op == "norm" || op == "softmax" || op == "mean") {
        int width = d[0], rows = na / width;
        bool mean = op == "mean", soft = op == "softmax";
        g->q.parallel_for(sycl::nd_range<1>(size_t(rows) * 64, 64), [=](sycl::nd_item<1> it) {
            int row = it.get_group(0), off = row * width, lane = it.get_local_id(0);
            auto group = it.get_group();
            if (soft) {
                float mx = -INFINITY;
                for (int j = off + lane; j < off + width; j += 64)
                    mx = sycl::fmax(mx, a[j] * scale + b[j % nb]);
                mx = sycl::reduce_over_group(group, mx, sycl::maximum<float>());
                float sum = 0;
                for (int j = off + lane; j < off + width; j += 64)
                    sum += sycl::exp(a[j] * scale + b[j % nb] - mx);
                sum = sycl::reduce_over_group(group, sum, sycl::plus<float>());
                for (int j = off + lane; j < off + width; j += 64)
                    out[j] = sum > 0 ? sycl::exp(a[j] * scale + b[j % nb] - mx) / sum : 0.f;
            } else {
                float sum = 0;
                for (int j = lane; j < width; j += 64)
                    sum += a[off + j];
                float mu = sycl::reduce_over_group(group, sum, sycl::plus<float>()) / width;
                if (mean) {
                    if (!lane)
                        out[row] = mu;
                } else {
                    float var = 0;
                    for (int j = lane; j < width; j += 64) {
                        float u = a[off + j] - mu;
                        var += u * u;
                    }
                    float inv =
                        sycl::rsqrt(sycl::reduce_over_group(group, var, sycl::plus<float>()) / width + scale);
                    for (int j = lane; j < width; j += 64)
                        out[off + j] = (a[off + j] - mu) * inv * b[j] + c[j];
                }
            }
        });
    } else if (op == "conv" || op == "deconv") {
        bool trans = op == "deconv";
        int ci = d[1], h = d[2], w = d[3], co = d[4], oh = d[5], ow = d[6], k = d[7], step = d[8], pad = d[9],
            groups = d[10];
        g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
            int i = id[0], x = i % ow, y = i / ow % oh, o = i / ow / oh % co, sample = i / ow / oh / co;
            int ic = ci / groups, oc = co / groups, first = o / oc * ic;
            float sum = c[o];
            for (int ky = trans ? (y + pad) % step : 0; ky < k; ky += trans ? step : 1) {
                int r = trans ? (y + pad - ky) / step : y * step + ky - pad;
                if (r < 0 || r >= h)
                    continue;
                for (int kx = trans ? (x + pad) % step : 0; kx < k; kx += trans ? step : 1) {
                    int col = trans ? (x + pad - kx) / step : x * step + kx - pad;
                    if (col < 0 || col >= w)
                        continue;
                    for (int j = 0; j < ic; j++) {
                        int f = trans ? (first + j) * oc + o % oc : o * ic + j;
                        sum += a[((sample * ci + first + j) * h + r) * w + col] * b[(f * k + ky) * k + kx];
                    }
                }
            }
            out[i] = sum;
        });
    } else {
        enum Point { Add, Sub, Mul, Div, Neg, Square, Rsqrt, Sigmoid, Silu, Gelu, GeluTanh, Tanh };
        constexpr std::string_view names[] = {"add",   "sub",     "mul",  "div",  "neg",       "square",
                                              "rsqrt", "sigmoid", "silu", "gelu", "gelu_tanh", "tanh"};
        int mode = 0;
        while (mode <= Tanh && names[mode] != op)
            ++mode;
        if (mode > Tanh)
            return ns_fail("unknown CorridorKey op");
        g->q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
            int i = id[0];
            float x = a[i % na], y = nb ? b[i % nb] : 0.f;
            switch (mode) {
            case Add:
                out[i] = x + y;
                break;
            case Sub:
                out[i] = x - y;
                break;
            case Mul:
                out[i] = x * y;
                break;
            case Div:
                out[i] = x / y;
                break;
            case Neg:
                out[i] = -x;
                break;
            case Square:
                out[i] = x * x;
                break;
            case Rsqrt:
                out[i] = sycl::rsqrt(x);
                break;
            case Sigmoid:
                out[i] = 1.f / (1.f + sycl::exp(-x));
                break;
            case Silu:
                out[i] = x / (1.f + sycl::exp(-x));
                break;
            case Gelu:
                out[i] = .5f * x * (1.f + sycl::erf(.7071067811865475f * x));
                break;
            case GeluTanh:
                out[i] = .5f * x * (1.f + sycl::tanh(.7978845608f * (x + .044715f * x * x * x)));
                break;
            case Tanh:
                out[i] = sycl::tanh(x);
                break;
            }
        });
    }
    return 0;
    NS_CATCH
}
