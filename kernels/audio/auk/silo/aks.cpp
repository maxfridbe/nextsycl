// aks.cpp: AuK's silo (aks.h): the flow's kernels tuned for its shapes, each started as a copy of the shared kernel
// (auk.cpp) and changed.
#include "ns.h"
#include "ns_internal.hpp"
#include "aks.h"

#include <sycl/sycl.hpp>
#include <cmath>

namespace {

inline float mish(float x) {
    // torch: x * tanh(softplus(x)), softplus beta 1 threshold 20
    const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
    return x * sycl::tanh(sp);
}

// ---- the positional convolution (a copy of ns_audio_auk_gconv, which runs an item an output over the whole kernel
// from global memory: 54 ms of a 110 ms flow step). A work-group of one 32-lane sub-group takes a group's tile of TR
// rows: the rows its taps reach (TR + K - 1 of them, the group's 96 channels) are staged in local memory once, and each
// lane keeps TR x CB sums (CB adjacent output channels) in registers, reading each weight once for TR rows and each
// input once for CB channels. The weights are laid out [group, tap, in, out] so that a lane's CB outputs are adjacent.
constexpr int GCG = 96;   // channels a group
constexpr int GTR = 4;    // rows a tile
constexpr int GCB = 3;    // output channels a lane (32 x 3 = 96)
constexpr int GLANES = 32;

}  // namespace

extern "C" {

int ns_aks_gconv_supported(int64_t C, int64_t groups, int64_t K) {
    return groups > 0 && C == groups * GCG && K > 0 && K % 2 == 1 && K <= 63 ? 1 : 0;
}

int ns_aks_gconv(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t groups, int64_t K, const float* wt, const float* bias, int mish_after,
                 float* out) {
    NS_TRY
    if (N <= 0 || C <= 0) return 0;
    if (!ns_aks_gconv_supported(C, groups, K)) return ns_fail("ns_aks_gconv: 96 channels a group, an odd kernel up to 63");
    const int64_t pad = K / 2;
    const int64_t tiles = (N + GTR - 1) / GTR;
    const int64_t rows_in = GTR + K - 1;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> tile(sycl::range<1>((size_t) (rows_in * GCG)), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (groups * tiles * GLANES), GLANES), [=](sycl::nd_item<1> it) {
            const int64_t grp = it.get_group(0) / tiles, n0 = (it.get_group(0) % tiles) * GTR;
            const int lane = it.get_local_id(0);
            const float* xg = x + grp * GCG;
            // the rows the taps reach, zero outside the signal
            for (int64_t i = lane; i < rows_in * GCG; i += GLANES) {
                const int64_t r = i / GCG, c = i % GCG, n = n0 - pad + r;
                tile[i] = (n >= 0 && n < N) ? xg[n * C + c] : 0.0f;
            }
            it.barrier(sycl::access::fence_space::local_space);
            float acc[GTR][GCB];
            for (int j = 0; j < GCB; ++j) {
                const float b = bias ? bias[grp * GCG + lane * GCB + j] : 0.0f;
                for (int r = 0; r < GTR; ++r) acc[r][j] = b;
            }
            const float* wl = wt + grp * K * GCG * GCG + lane * GCB;
            for (int64_t k = 0; k < K; ++k) {
                const float* wk = wl + k * GCG * GCG;
#pragma unroll 4
                for (int ci = 0; ci < GCG; ++ci) {
                    float w[GCB];
                    for (int j = 0; j < GCB; ++j) w[j] = wk[ci * GCG + j];
                    for (int r = 0; r < GTR; ++r) {
                        const float xv = tile[(r + k) * GCG + ci];
                        for (int j = 0; j < GCB; ++j) acc[r][j] += w[j] * xv;
                    }
                }
            }
            for (int r = 0; r < GTR; ++r) {
                const int64_t n = n0 + r;
                if (n >= N) break;
                for (int j = 0; j < GCB; ++j) {
                    const float v = acc[r][j];
                    out[n * C + grp * GCG + lane * GCB + j] = mish_after ? mish(v) : v;
                }
            }
        });
    });
    return 0;
    NS_CATCH
}

// ---- attention over short sequences: a work-group a (sequence, head), its keys and values staged in local memory as half,
// an item a query row with an online softmax (the running max, sum and the 64-wide output in registers).
constexpr int AD = 64;
constexpr int ASMAX = 128;

int ns_aks_attn_short_supported(int64_t S, int64_t D) {
    return D == AD && S >= 1 && S <= ASMAX ? 1 : 0;
}

int ns_aks_attn_short(ns_gpu* g, const void* q, const void* k, const void* v, int64_t B, int64_t S, int64_t H, int64_t D, int64_t stride, void* out) {
    NS_TRY
    if (B <= 0) return 0;
    if (!ns_aks_attn_short_supported(S, D) || H <= 0 || stride < H * D) return ns_fail("ns_aks_attn_short: heads of 64, 1 to 128 rows");
    const sycl::half* hq = (const sycl::half*) q;
    const sycl::half* hk = (const sycl::half*) k;
    const sycl::half* hv = (const sycl::half*) v;
    sycl::half* ho = (sycl::half*) out;
    const float scale = 1.0f / sycl::sqrt((float) AD);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> ks(sycl::range<1>((size_t) (ASMAX * AD)), h);
        sycl::local_accessor<sycl::half, 1> vs(sycl::range<1>((size_t) (ASMAX * AD)), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (B * H * ASMAX), ASMAX), [=](sycl::nd_item<1> it) {
            const int64_t b = it.get_group(0) / H, head = it.get_group(0) % H;
            const int i = it.get_local_id(0);
            const int64_t base = b * S * stride + head * AD;
            for (int idx = i; idx < S * AD; idx += ASMAX) {
                const int64_t r = idx / AD, d = idx % AD;
                ks[idx] = hk[base + r * stride + d];
                vs[idx] = hv[base + r * stride + d];
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (i >= S) return;
            float qr[AD], acc[AD];
            for (int d = 0; d < AD; ++d) {
                qr[d] = (float) hq[base + (int64_t) i * stride + d];
                acc[d] = 0.0f;
            }
            float m = -INFINITY, l = 0.0f;
            for (int j = 0; j < S; ++j) {
                float s = 0.0f;
                for (int d = 0; d < AD; ++d) s += qr[d] * (float) ks[j * AD + d];
                s *= scale;
                const float mn = sycl::fmax(m, s);
                const float c = sycl::exp(m - mn), p = sycl::exp(s - mn);
                l = l * c + p;
                for (int d = 0; d < AD; ++d) acc[d] = acc[d] * c + p * (float) vs[j * AD + d];
                m = mn;
            }
            const float inv = 1.0f / l;
            for (int d = 0; d < AD; ++d) ho[(b * S + i) * (H * AD) + head * AD + d] = (sycl::half) (acc[d] * inv);
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
