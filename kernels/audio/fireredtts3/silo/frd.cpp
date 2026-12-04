// frd.cpp: FireRedTTS3's silo, the flow head's kernels (frs.h): a block's small steps fused so that a guided evaluation
// of 24 rows (12 rows, guided and unguided) takes a dozen launches a block instead of three dozen - the residual's gated
// add and the next norm in one kernel that writes the product's half input directly, the rotary positions and the
// attention of a 12-row group in one, Mish and GELU written as the next product's half input (a convolution of width 3 is
// a product over K = 3 x 1,024: its input is unfolded by the kernel before it). Started from the shared kernels the
// engine called (the diffusion kernels' rms_norm_mod / gate_add / gelu / layer_norm, fr.cpp's Mish and modulate, the
// voxcpm2 engine's group attention, the rotary kernel): copied, then fused (rule 6).
#include "ns.h"
#include "ns_internal.hpp"
#include "frs.h"

#include <sycl/sycl.hpp>
#include <cmath>

namespace {
using half = sycl::half;
constexpr int WG = 128;       // a row's work-group: 8 features each
constexpr int64_t CW = 1024;  // the flow head's width

constexpr int FD = 64;        // a head's width
constexpr int FS = 12;        // rows in a group
}  // namespace

extern "C" {

int ns_frs_dit_supported(int64_t c, int64_t rows, int64_t head) {
    return c == CW && rows == FS && head == FD;
}

int ns_frs_norm_mod(ns_gpu* g, float* x, const float* y, const float* gate, const float* w, const float* scale, const float* shift, float eps, int64_t n,
                    int64_t C, void* out, int64_t unfold, int flags) {
    NS_TRY
    if (n <= 0) return 0;
    if (C != CW) return ns_fail("ns_frs_norm_mod: rows of 1,024");
    const bool ln = flags & NS_FRS_LN;
    half* o = (half*) out;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) n * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int64_t r = it.get_group(0);
        const int li = (int) it.get_local_id(0);
        float* xr = x + r * CW;
        float v[8];
        {
            const sycl::vec<float, 4> a = *reinterpret_cast<const sycl::vec<float, 4>*>(xr + li * 8);
            const sycl::vec<float, 4> b = *reinterpret_cast<const sycl::vec<float, 4>*>(xr + li * 8 + 4);
            v[0] = a[0]; v[1] = a[1]; v[2] = a[2]; v[3] = a[3];
            v[4] = b[0]; v[5] = b[1]; v[6] = b[2]; v[7] = b[3];
        }
        if (y) {
            const float* yr = y + r * CW;
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] += yr[li * 8 + j] * gate[li * 8 + j];
            sycl::vec<float, 4> a(v[0], v[1], v[2], v[3]), b(v[4], v[5], v[6], v[7]);
            *reinterpret_cast<sycl::vec<float, 4>*>(xr + li * 8) = a;
            *reinterpret_cast<sycl::vec<float, 4>*>(xr + li * 8 + 4) = b;
        }
        float mean = 0.0f;
        if (ln) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += v[j];
            mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) CW;
        }
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float d = v[j] - mean;
            ss += d * d;
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) CW + eps);
        half hv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = li * 8 + j;
            float h = ln ? (v[j] - mean) * inv : v[j] * inv * w[c];
            h = h * (1.0f + scale[c]) + shift[c];
            hv[j] = (half) h;
        }
        if (unfold <= 0) {
            half* d = o + r * CW + li * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) d[j] = hv[j];
        } else {
            // the row's features at tap 1 of its own row, tap 0 of the next row's, tap 2 of the previous row's; the group's
            // edges (zeros beyond them) written by the edge rows themselves
            const int64_t i = r % unfold;
            half* own = o + r * 3 * CW + li * 8;
            half zero[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) zero[j] = (half) 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) own[CW + j] = hv[j];
            if (i + 1 < unfold) {
#pragma unroll
                for (int j = 0; j < 8; ++j) own[3 * CW + j] = hv[j];
            }
            if (i > 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) own[-3 * CW + 2 * CW + j] = hv[j];
            }
            if (i == 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) own[j] = zero[j];
            }
            if (i == unfold - 1) {
#pragma unroll
                for (int j = 0; j < 8; ++j) own[2 * CW + j] = zero[j];
            }
        }
    });
    return 0;
    NS_CATCH
}

int ns_frs_mish_unfold(ns_gpu* g, const float* x, int64_t n, int64_t C, void* out, int64_t unfold) {
    NS_TRY
    if (n <= 0) return 0;
    half* o = (half*) out;
    g->q.parallel_for(sycl::range<1>((size_t) (n * C)), [=](sycl::id<1> id) {
        const int64_t r = id[0] / C, c = id[0] % C, i = r % unfold;
        const float v = x[id[0]];
        const half h = (half) (v > 20.0f ? v : v * sycl::tanh(sycl::log1p(sycl::exp(v))));
        half* own = o + r * 3 * C;
        own[C + c] = h;
        if (i + 1 < unfold) own[3 * C + c] = h;
        if (i > 0) own[-C + c] = h;
        if (i == 0) own[c] = (half) 0.0f;
        if (i == unfold - 1) own[2 * C + c] = (half) 0.0f;
    });
    return 0;
    NS_CATCH
}

int ns_frs_gelu_half(ns_gpu* g, const float* x, int64_t n, void* out) {
    NS_TRY
    half* o = (half*) out;
    if (n > 0) g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const float v = x[i];
        o[i] = (half) (0.5f * v * (1.0f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v))));
    });
    return 0;
    NS_CATCH
}

int ns_frs_dit_attn(ns_gpu* g, const float* qkv, const float* inv_freq, int64_t B, void* out) {
    NS_TRY
    constexpr int H = 16, QW = 3 * CW;
    if (B <= 0) return 0;
    half* o = (half*) out;
    const float scale = 1.0f / sycl::sqrt((float) FD);
    // a work-group a (group, head): its 12 rows' q, k, v into local memory, q and k rotated by the row's position (halves
    // paired, as the engine's weights are laid out), the 12 x 12 scores, each row's softmax, the weighted values
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(FS * FD), h), ks(sycl::range<1>(FS * FD), h), vs(sycl::range<1>(FS * FD), h);
        sycl::local_accessor<float, 1> sc(sycl::range<1>(FS * FS), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (B * H) * FD), sycl::range<1>(FD)), [=](sycl::nd_item<1> it) {
            const int64_t grp = it.get_group(0), b = grp / H, hd = grp % H;
            const int d = (int) it.get_local_id(0);
            for (int i = 0; i < FS; ++i) {
                const float* row = qkv + (b * FS + i) * QW + hd * FD + d;
                qs[i * FD + d] = row[0];
                ks[i * FD + d] = row[CW];
                vs[i * FD + d] = row[2 * CW];
            }
            sycl::group_barrier(it.get_group());
            if (d < FD / 2) {
                const float f = inv_freq[d];
                for (int i = 0; i < FS; ++i) {
                    const float a = (float) i * f, c = sycl::cos(a), s = sycl::sin(a);
                    const float q1 = qs[i * FD + d], q2 = qs[i * FD + d + FD / 2];
                    qs[i * FD + d] = q1 * c - q2 * s;
                    qs[i * FD + d + FD / 2] = q2 * c + q1 * s;
                    const float k1 = ks[i * FD + d], k2 = ks[i * FD + d + FD / 2];
                    ks[i * FD + d] = k1 * c - k2 * s;
                    ks[i * FD + d + FD / 2] = k2 * c + k1 * s;
                }
            }
            sycl::group_barrier(it.get_group());
            for (int idx = d; idx < FS * FS; idx += FD) {
                const int i = idx / FS, j = idx % FS;
                float s = 0.0f;
                for (int e = 0; e < FD; ++e) s += qs[i * FD + e] * ks[j * FD + e];
                sc[idx] = s * scale;
            }
            sycl::group_barrier(it.get_group());
            if (d < FS) {
                float mx = -INFINITY;
                for (int j = 0; j < FS; ++j) mx = sycl::fmax(mx, sc[d * FS + j]);
                float sum = 0.0f;
                for (int j = 0; j < FS; ++j) {
                    const float p = sycl::exp(sc[d * FS + j] - mx);
                    sc[d * FS + j] = p;
                    sum += p;
                }
                for (int j = 0; j < FS; ++j) sc[d * FS + j] /= sum;
            }
            sycl::group_barrier(it.get_group());
            for (int i = 0; i < FS; ++i) {
                float a = 0.0f;
                for (int j = 0; j < FS; ++j) a += sc[i * FS + j] * vs[j * FD + d];
                o[(b * FS + i) * CW + hd * FD + d] = (half) a;
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
