// aks.cpp: AuK's silo (aks.h): the flow's kernels tuned for its shapes, each started as a copy of the shared kernel
// (auk.cpp) and changed.
#include "ns.h"
#include "ns_internal.hpp"
#include "aks.h"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>

namespace {

inline float mish(float x) {
    // torch: x * tanh(softplus(x)), softplus beta 1 threshold 20
    const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
    return x * sycl::tanh(sp);
}

// ---- the positional convolution (a copy of ns_audio_auk_gconv, which runs an item an output over the whole kernel
// from global memory: 54 ms of a 110 ms flow step). Round 1: a one-sub-group work-group a (group, 4 rows): 4.6 ms for both
// convolutions of a step against ~0.4 ms of arithmetic, every tile re-reading its group's 1.1 MB of weights from L2 (1.8 GB
// a convolution) and a shared-memory read for each 3 multiply-adds. Round 2: a work-group of GNS sub-groups a (group, GTR rows);
// the rows its taps reach (GTR + K - 1 of them, the group's 96 channels) are staged in local memory once as float4, and each
// lane keeps GTR x 3 sums in registers (outputs lane, lane + 32, lane + 64: the weight and result reads are whole
// cache lines), reading 4 input channels of a row at once and each weight once for GTR rows. The sub-groups split the taps
// (sub-group s takes taps s, s + GNS, ...) and their partial sums are added in local memory: the weights are read once a
// work-group of GTR rows (4x fewer than before) and 4x the threads share the work. The weights are laid out
// [group, tap, in, out] (the checkpoint's [C, C / groups, K] reordered at load).
constexpr int GCG = 96;   // channels a group
constexpr int GTR = 16;   // rows a tile
constexpr int GNS = 4;    // sub-groups a work-group (the taps split among them)
constexpr int GLANES = 32;
constexpr int GCB = 3;    // output channels a lane (32 x 3 = 96)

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
    // the staged rows, then (reused once the taps are done) every sub-group's partial sums
    const size_t tile_f4 = (size_t) (rows_in * GCG / 4);
    const size_t red_f = (size_t) GNS * GTR * GCB * GLANES;
    const size_t slm_f = std::max(tile_f4 * 4, red_f);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_f), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (groups * tiles * GNS * GLANES), GNS * GLANES), [=](sycl::nd_item<1> it) {
            const int64_t grp = it.get_group(0) / tiles, n0 = (it.get_group(0) % tiles) * GTR;
            const int lid = it.get_local_id(0);
            const int sg = lid / GLANES, lane = lid % GLANES;
            const float* xg = x + grp * GCG;
            sycl::float4* tile = reinterpret_cast<sycl::float4*>(&slm[0]);
            // the rows the taps reach, zero outside the signal
            for (int64_t i = lid; i < rows_in * (GCG / 4); i += GNS * GLANES) {
                const int64_t r = i / (GCG / 4), c4 = i % (GCG / 4), n = n0 - pad + r;
                tile[i] = (n >= 0 && n < N) ? *reinterpret_cast<const sycl::float4*>(xg + n * C + c4 * 4) : sycl::float4(0.0f);
            }
            it.barrier(sycl::access::fence_space::local_space);
            float acc[GTR][GCB];
            for (int r = 0; r < GTR; ++r)
                for (int j = 0; j < GCB; ++j) acc[r][j] = 0.0f;
            for (int64_t k = sg; k < K; k += GNS) {
                const float* wk = wt + (grp * K + k) * GCG * GCG + lane;
                for (int c4 = 0; c4 < GCG / 4; ++c4) {
                    float w[4][GCB];
                    for (int c = 0; c < 4; ++c)
                        for (int j = 0; j < GCB; ++j) w[c][j] = wk[(c4 * 4 + c) * GCG + j * GLANES];
#pragma unroll
                    for (int r = 0; r < GTR; ++r) {
                        const sycl::float4 xv = tile[(r + k) * (GCG / 4) + c4];
#pragma unroll
                        for (int j = 0; j < GCB; ++j) {
                            float a = acc[r][j];
                            a = sycl::fma(w[0][j], xv.x(), a);
                            a = sycl::fma(w[1][j], xv.y(), a);
                            a = sycl::fma(w[2][j], xv.z(), a);
                            a = sycl::fma(w[3][j], xv.w(), a);
                            acc[r][j] = a;
                        }
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            float* red = &slm[0];
            for (int r = 0; r < GTR; ++r)
                for (int j = 0; j < GCB; ++j) red[((sg * GTR + r) * GCB + j) * GLANES + lane] = acc[r][j];
            it.barrier(sycl::access::fence_space::local_space);
            // sub-group s finishes the rows r = s, s + GNS, ...: the partial sums in order, the bias, the activation
            for (int r = sg; r < GTR; r += GNS) {
                const int64_t n = n0 + r;
                if (n >= N) break;
                for (int j = 0; j < GCB; ++j) {
                    const int co = grp * GCG + j * GLANES + lane;
                    float v = bias ? bias[co] : 0.0f;
                    for (int s2 = 0; s2 < GNS; ++s2) v += red[((s2 * GTR + r) * GCB + j) * GLANES + lane];
                    out[n * C + co] = mish_after ? mish(v) : v;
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

// ---- the flow's small element-wise ops, fused. A block's x += gate * (product's result) is followed at once by the next
// adaptive layer norm of x (the MLP's after the attention, the next block's attention's after the MLP): the shared
// kernels read and write x twice (gate add, then norm) and a launch each; here one pass reads x and the product's result,
// writes x and the normalised half rows. A work-group a row, 128 items, each 4-wide vectors (C / 512 of them) held in
// registers across the two reductions.
constexpr int FWG = 128;
constexpr int FMAXV = 8;   // 4-wide vectors an item: C up to 4096

int ns_aks_gate_adaln_supported(int64_t C) {
    return C > 0 && C % (4 * FWG) == 0 && C / (4 * FWG) <= FMAXV ? 1 : 0;
}

int ns_aks_gate_adaln(ns_gpu* g, float* x, const void* other, int other_half, const float* gate, int64_t M, int64_t C, const float* shift,
                      const float* scale, float eps, void* out) {
    NS_TRY
    if (M <= 0 || C <= 0) return 0;
    if (!ns_aks_gate_adaln_supported(C)) return ns_fail("ns_aks_gate_adaln: C a multiple of 512, up to 4096");
    const int nv = (int) (C / (4 * FWG));
    sycl::half* ho = (sycl::half*) out;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (M * FWG), FWG), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int l = it.get_local_id(0);
        sycl::float4* xr = reinterpret_cast<sycl::float4*>(x + r * C);
        const sycl::float4* gt = reinterpret_cast<const sycl::float4*>(gate);
        sycl::float4 v[FMAXV];
        float s = 0.0f;
#pragma unroll
        for (int t = 0; t < FMAXV; ++t) {
            if (t < nv) {
                const int i = l + FWG * t;
                sycl::float4 o;
                if (other_half) {
                    const sycl::vec<sycl::half, 4> h4 = *(reinterpret_cast<const sycl::vec<sycl::half, 4>*>((const sycl::half*) other + r * C) + i);
                    o = sycl::float4((float) h4[0], (float) h4[1], (float) h4[2], (float) h4[3]);
                } else {
                    o = *(reinterpret_cast<const sycl::float4*>((const float*) other + r * C) + i);
                }
                v[t] = xr[i] + o * gt[i];
                xr[i] = v[t];
                s += v[t].x() + v[t].y() + v[t].z() + v[t].w();
            }
        }
        if (!shift) return;
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C;
        float sq = 0.0f;
#pragma unroll
        for (int t = 0; t < FMAXV; ++t) {
            if (t < nv) {
                const sycl::float4 d = v[t] - mean;
                sq += d.x() * d.x() + d.y() * d.y() + d.z() * d.z() + d.w() * d.w();
            }
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>()) / (float) C + eps);
        const sycl::float4* sh = reinterpret_cast<const sycl::float4*>(shift);
        const sycl::float4* sc = reinterpret_cast<const sycl::float4*>(scale);
#pragma unroll
        for (int t = 0; t < FMAXV; ++t) {
            if (t < nv) {
                const int i = l + FWG * t;
                const sycl::float4 y = (v[t] - mean) * inv * (1.0f + sc[i]) + sh[i];
                sycl::vec<sycl::half, 4> hv(sycl::half(y.x()), sycl::half(y.y()), sycl::half(y.z()), sycl::half(y.w()));
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(ho + r * C + 4 * i) = hv;
            }
        }
    });
    return 0;
    NS_CATCH
}

// ---- q and k's RMS norm and rotary rotation in one launch (the shared kernel: a pass for the norms' scales, a pass to
// rotate, for q and again for k, for each stream: 4 launches and their scratch for a double-stream block). A sub-group
// of 32 takes 4 heads of one row's q or k, 8 lanes a head with 8 features each in a 16-byte load: the sum of squares is
// a butterfly across the 8 lanes, and a feature's rotary partner (feature + 32, the halves layout) is the lane 4
// away. Rows [0, M1) are one stream (row r at position r % period1, weights qw1 / kw1), rows [M1, M1 + M2) a second
// (position r - M1, weights qw2 / kw2).
int ns_aks_qk_rope_supported(int64_t H, int64_t D) {
    return D == 64 && H > 0 && H % 4 == 0 ? 1 : 0;
}

int ns_aks_qk_rope(ns_gpu* g, void* qkv, int64_t M1, int64_t period1, int64_t M2, int64_t H, int64_t stride, const float* qw1, const float* kw1,
                   const float* qw2, const float* kw2, float eps, const float* cs) {
    NS_TRY
    const int64_t M = M1 + M2;
    if (M <= 0) return 0;
    if (!ns_aks_qk_rope_supported(H, 64) || stride < 3 * H * 64 || period1 <= 0) return ns_fail("ns_aks_qk_rope: heads of 64, a multiple of 4 of them");
    sycl::half* x = (sycl::half*) qkv;
    const int64_t groups = H / 4;
    g->q.parallel_for(sycl::nd_range<1>((size_t) (M * 2 * groups * 32), 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        auto sg = it.get_sub_group();
        const int64_t gi = it.get_group(0);
        const int64_t r = gi / (2 * groups), rest = gi % (2 * groups);
        const int which = (int) (rest / groups);                 // 0: q, 1: k
        const int lane = (int) sg.get_local_linear_id();
        const int64_t head = (rest % groups) * 4 + lane / 8;
        const int j = lane % 8;
        const bool second = r >= M1;
        const int64_t pos = second ? r - M1 : r % period1;
        const float* w = which == 0 ? (second ? qw2 : qw1) : (second ? kw2 : kw1);
        sycl::half* p = x + r * stride + (int64_t) which * H * 64 + head * 64 + 8 * j;
        const sycl::vec<sycl::half, 8> in = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(p);
        float f[8];
        float ss = 0.0f;
        for (int e = 0; e < 8; ++e) {
            f[e] = (float) in[e];
            ss += f[e] * f[e];
        }
        ss += sycl::permute_group_by_xor(sg, ss, 1);
        ss += sycl::permute_group_by_xor(sg, ss, 2);
        ss += sycl::permute_group_by_xor(sg, ss, 4);
        const float s = sycl::rsqrt(ss / 64.0f + eps);
        sycl::vec<sycl::half, 8> o;
        for (int e = 0; e < 8; ++e) {
            const float v = f[e] * s * w[8 * j + e];
            const float other = sycl::permute_group_by_xor(sg, v, 4);
            const int i = 8 * (j & 3) + e;                        // the pair's index 0..31
            const float co = cs[(pos * 32 + i) * 2], si = cs[(pos * 32 + i) * 2 + 1];
            o[e] = (sycl::half) (j < 4 ? v * co - other * si : v * co + other * si);
        }
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(p) = o;
    });
    return 0;
    NS_CATCH
}

// ---- int8 weights (the option behind the auk-int8 card): a row of the (Hadamard-rotated) float32 matrix to int8 with a scale
// a row, a copy of the MiniMax Music engine's quantizer (mm3.cpp), here so the engine's int8 matrices need nothing but its silo.
int ns_aks_quant_rows(ns_gpu* g, const float* w, int64_t N, int64_t K, int8_t* q, float* scale) {
    NS_TRY
    constexpr int WG = 256;
    if (N <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) N * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int64_t l = (int64_t) it.get_local_id(0);
        const float* row = w + r * K;
        float mx = 0.0f;
        for (int64_t i = l; i < K; i += WG) mx = sycl::fmax(mx, sycl::fabs(row[i]));
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        const float s = sycl::fmax(mx / 127.0f, 1e-30f);
        for (int64_t i = l; i < K; i += WG) q[r * K + i] = (int8_t) sycl::clamp(sycl::rint(row[i] / s), -127.0f, 127.0f);
        if (l == 0) scale[r] = s;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
