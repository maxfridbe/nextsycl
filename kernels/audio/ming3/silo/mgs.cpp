// mgs.cpp: Ming-3.0-tts's silo (mgs.h) - a latent frame's kernels, fused where the shared ones take a launch each, and the
// command graphs a frame is recorded in. Started from mg3.cpp's product and Qwen3-TTS's silo product (q3s.cpp: copied, then
// changed: rule 6). Sub-groups of 16 (Xe2's native width).
#include "ns.h"
#include "ns_internal.hpp"
#include "mgs.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace {
using half = sycl::half;
namespace X = sycl::ext::oneapi::experimental;
constexpr int SG = 16;
constexpr int HD = 64;   // a head's width
constexpr int NSG = 8;
constexpr int64_t KMAX = 8192;
constexpr int64_t KMAX_NORM = 2048;

// ---- the product. A work-group of 8 sub-groups; each sub-group R output rows (a block) over a share of K: KS
// sub-groups split a block's K (interleaved chunks of SG * V), their sums merged through local memory. Its lanes read V
// weights at a time (16 bytes: 8 halfs). NORM: each x row's 1 / rms reduced over the work-group first (one barrier for
// all the rows), the row read normed (x * inv * weight); SWIGLU: the block is R/2 gate rows and their R/2 up rows, the
// output silu(gate) * up; GELU: the tanh form on the sum with its bias.
template <int MM, int R, int V>
void gemv(sycl::queue& q, const float* x, int M, int64_t K, const half* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
          const float* norm_w, float eps, int KS) {
    constexpr int RH = R > 1 ? R / 2 : 1;
    const bool norm = flags & NS_MGS_NORM, acc = flags & NS_MGS_ACC, swiglu = flags & NS_MGS_SWIGLU, gelu = flags & NS_MGS_GELU;
    const int64_t Nh = N / 2;
    const int64_t blocks = swiglu ? (Nh + RH - 1) / RH : (N + R - 1) / R;
    const int per_wg = NSG / KS;   // blocks a work-group
    const int64_t groups = (blocks + per_wg - 1) / per_wg;
    const int64_t step = (int64_t) KS * SG * V;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>((size_t) NSG * MM * R), h);
        sycl::local_accessor<float, 1> redn(sycl::range<1>((size_t) NSG * MM), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) groups * SG * NSG), sycl::range<1>(SG * NSG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int ks = sgi % KS, rp = sgi / KS;
            const int64_t blk = (int64_t) it.get_group(0) * per_wg + rp;
            float iv[MM];
#pragma unroll
            for (int m = 0; m < MM; ++m) iv[m] = 1.0f;
            if (norm) {
                // each row's sum of squares: 4 floats a work-item at a time, a sub-group's lanes reduced by shuffles, the
                // sub-groups' through local memory
                const int li = (int) it.get_local_id(0);
                float ss[MM];
#pragma unroll
                for (int m = 0; m < MM; ++m) ss[m] = 0.0f;
                for (int64_t k = (int64_t) li * 4; k < K; k += SG * NSG * 4) {
#pragma unroll
                    for (int m = 0; m < MM; ++m) {
                        if (m < M) {
                            const sycl::vec<float, 4> v = *reinterpret_cast<const sycl::vec<float, 4>*>(x + m * K + k);
                            ss[m] += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    const float s = sycl::reduce_over_group(sg, ss[m], sycl::plus<float>());
                    if (lane == 0) redn[sgi * MM + m] = s;
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < NSG; ++j) s += redn[j * MM + m];
                    iv[m] = sycl::rsqrt(s / (float) K + eps);
                }
            }
            // the block's rows (clamped: rows past the end compute a copy, not written)
            int64_t rows[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (swiglu) {
                    const int64_t n = sycl::min(blk * RH + (r % RH), Nh - 1);
                    rows[r] = r < RH ? n : n + Nh;
                } else {
                    rows[r] = sycl::min(blk * R + r, N - 1);
                }
            }
            float a[MM][R];
#pragma unroll
            for (int m = 0; m < MM; ++m)
#pragma unroll
                for (int r = 0; r < R; ++r) a[m][r] = 0.0f;
#pragma unroll 4
            for (int64_t k = ((int64_t) ks * SG + lane) * V; k < K; k += step) {
                sycl::vec<half, V> wv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wv[r] = *reinterpret_cast<const sycl::vec<half, V>*>(w + rows[r] * K + k);
                float xv[MM][V];
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    if (m < M) {
#pragma unroll
                        for (int i = 0; i < V; i += 4) {
                            const sycl::vec<float, 4> x4 = *reinterpret_cast<const sycl::vec<float, 4>*>(x + m * K + k + i);
                            xv[m][i] = x4[0];
                            xv[m][i + 1] = x4[1];
                            xv[m][i + 2] = x4[2];
                            xv[m][i + 3] = x4[3];
                        }
                    }
                }
                if (norm) {
#pragma unroll
                    for (int i = 0; i < V; i += 4) {
                        const sycl::vec<float, 4> n4 = *reinterpret_cast<const sycl::vec<float, 4>*>(norm_w + k + i);
#pragma unroll
                        for (int m = 0; m < MM; ++m) {
                            xv[m][i] = n4[0] * (xv[m][i] * iv[m]);
                            xv[m][i + 1] = n4[1] * (xv[m][i + 1] * iv[m]);
                            xv[m][i + 2] = n4[2] * (xv[m][i + 2] * iv[m]);
                            xv[m][i + 3] = n4[3] * (xv[m][i + 3] * iv[m]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int m = 0; m < MM; ++m) {
                        if (m < M) {
                            float s = 0.0f;
#pragma unroll
                            for (int i = 0; i < V; ++i) s += (float) wv[r][i] * xv[m][i];
                            a[m][r] += s;
                        }
                    }
                }
            }
            // the lanes' sums, then the K shares' through local memory
#pragma unroll
            for (int m = 0; m < MM; ++m)
#pragma unroll
                for (int r = 0; r < R; ++r) a[m][r] = sycl::reduce_over_group(sg, a[m][r], sycl::plus<float>());
            if (KS > 1) {
                if (lane == 0) {
#pragma unroll
                    for (int m = 0; m < MM; ++m)
#pragma unroll
                        for (int r = 0; r < R; ++r) red[(sgi * MM + m) * R + r] = a[m][r];
                }
                sycl::group_barrier(it.get_group());
                if (ks == 0 && lane == 0) {
#pragma unroll
                    for (int m = 0; m < MM; ++m)
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            float s = 0.0f;
                            for (int j = 0; j < KS; ++j) s += red[((sgi + j) * MM + m) * R + r];
                            a[m][r] = s;
                        }
                }
            }
            if (ks != 0 || lane != 0) return;
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                if (m >= M) continue;
                if (swiglu) {
#pragma unroll
                    for (int r = 0; r < RH; ++r) {
                        const int64_t n = blk * RH + r;
                        if (n >= Nh) continue;
                        float gt = a[m][r], up = a[m][r + RH];
                        if (bias) {
                            gt += bias[rows[r]];
                            up += bias[rows[r + RH]];
                        }
                        float* o = out + m * ldo + n;
                        const float v = gt / (1.0f + sycl::exp(-gt)) * up;
                        *o = acc ? *o + v : v;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int64_t n = blk * R + r;
                        if (n >= N) continue;
                        float v = a[m][r] + (bias ? bias[n] : 0.0f);
                        if (gelu) v = 0.5f * v * (1.0f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                        float* o = out + m * ldo + n;
                        *o = acc ? *o + v : v;
                    }
                }
            }
        });
    });
}

// K shares a block: enough sub-groups in flight for a narrow product (about 1,024 of them), each share at least one
// chunk of SG * V
int k_shares(int64_t blocks, int64_t K, int V, int target) {
    int ks = 1;
    while (ks < NSG && blocks * ks < target && K / ((int64_t) (ks * 2) * SG * V) >= 1) ks *= 2;
    return ks;
}

// ---- the product on the matrix engines (opt-in: NS_MG3_XMX; half activations, a precision change). C^T = W x^T: the weight
// tiles are the DPAS A operand (8 rows x 16 of K, read from memory as they lie), the activations the B operand (16 of K x 16
// tokens, the tokens past M zero), packed in local memory a chunk of K at a time - each token row norm-scaled (NORM) and
// rounded to half on the way. A sub-group owns T tiles of 8 weight rows and every KS-th block of 32 K of a chunk; the KS
// shares' float sums are added in a fixed order. Q8: the weights are int8 with a float scale a row (a weight's value exact
// in half): a tile is widened to half in local memory (a sub-group's own 8 x 32 block), multiplied by the same DPAS and
// scaled by its row's factor on the sum.
namespace jm = sycl::ext::oneapi::experimental::matrix;
template <typename P>
inline auto gpm(P* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}
template <typename P>
inline auto lpm(P* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}
// the activations for the matrix engines: x [M, K] float32 -> xs, half in the B operand's packed layout (word p * 16 + m = the pair
// (x[m][2p], x[m][2p + 1]); the columns past M are never written - tokens are independent, their results are not read), each row
// RMS-normed (NORM) on the way. A work-group a row.
void xprep(sycl::queue& q, const float* x, int M, int64_t K, const float* norm_w, float eps, uint32_t* xs, bool norm) {
    constexpr int WG = 256;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int m = (int) it.get_group(0), li = (int) it.get_local_id(0);
        float iv = 1.0f;
        if (norm) {
            float ss = 0.0f;
            for (int64_t k = (int64_t) li * 4; k < K; k += WG * 4) {
                const sycl::vec<float, 4> v = *reinterpret_cast<const sycl::vec<float, 4>*>(x + m * K + k);
                ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            iv = sycl::rsqrt(ss / (float) K + eps);
        }
        for (int64_t kg = (int64_t) li * 4; kg < K; kg += WG * 4) {
            const sycl::vec<float, 4> v = *reinterpret_cast<const sycl::vec<float, 4>*>(x + m * K + kg);
            float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
            if (norm) {
                const sycl::vec<float, 4> n4 = *reinterpret_cast<const sycl::vec<float, 4>*>(norm_w + kg);
                a0 = n4[0] * (a0 * iv);
                a1 = n4[1] * (a1 * iv);
                a2 = n4[2] * (a2 * iv);
                a3 = n4[3] * (a3 * iv);
            }
            const sycl::half2 p0((half) a0, (half) a1), p1((half) a2, (half) a3);
            const int64_t p = kg / 2;
            xs[p * 16 + m] = sycl::bit_cast<uint32_t>(p0);
            xs[(p + 1) * 16 + m] = sycl::bit_cast<uint32_t>(p1);
        }
    });
}

// The product: a sub-group owns T tiles of 8 weight rows and every KS-th group of UB blocks of 32 K; the packed activations'
// B tiles are read from xs (global, hot in cache), the weights' A tiles from memory as they lie (Q8: int8 widened to half in
// the sub-group's own local block first). The KS shares' float sums are added in a fixed order after a barrier.
template <int T, int KS, bool Q8, int UB>
void xgemv(sycl::queue& q, const uint32_t* xs, int M, int64_t K, const void* w, const float* wscale, int64_t N, const float* bias, float* out, int64_t ldo,
           int flags) {
    constexpr int RP = NSG / KS;           // row groups a work-group
    const bool acc = flags & NS_MGS_ACC, gelu = flags & NS_MGS_GELU;
    const int64_t tiles = N / 8;
    const int64_t groups = (tiles + RP * T - 1) / (RP * T);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> rd(sycl::range<1>((size_t) NSG * T * 128), h);
        sycl::local_accessor<half, 1> aq(sycl::range<1>(Q8 ? (size_t) NSG * 8 * 32 : 1), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) groups * SG * NSG), sycl::range<1>(SG * NSG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int li = (int) it.get_local_id(0);
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int ks = sgi % KS, rp = sgi / KS;
            float* rp_ = rd.get_multi_ptr<sycl::access::decorated::no>().get();
            half* ap = aq.get_multi_ptr<sycl::access::decorated::no>().get() + (Q8 ? sgi * 256 : 0);
            const int64_t tile0 = (int64_t) it.get_group(0) * (RP * T) + (int64_t) rp * T;
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> cm[T];
#pragma unroll
            for (int t = 0; t < T; ++t) jm::joint_matrix_fill(sg, cm[t], 0.0f);
            const int units = (int) (K / 32);
            for (int u0 = ks * UB; u0 < units; u0 += KS * UB) {
                if constexpr (Q8) {
#pragma unroll
                    for (int i = 0; i < UB; ++i) {
                        const int u = u0 + i;
                        const int64_t kk = (int64_t) u * 32;
                        jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                        jm::joint_matrix_load(sg, b0, gpm(reinterpret_cast<const half*>(xs + (u * 16) * 16)), (size_t) 32);
                        jm::joint_matrix_load(sg, b1, gpm(reinterpret_cast<const half*>(xs + (u * 16 + 8) * 16)), (size_t) 32);
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int64_t tile = tile0 + t;
                            if (tile * 8 >= N) break;
                            jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
                            const int row = lane / 2, hs = lane % 2;
                            const sycl::vec<int8_t, 16> qv = *reinterpret_cast<const sycl::vec<int8_t, 16>*>((const int8_t*) w + (tile * 8 + row) * K + kk + hs * 16);
                            sycl::vec<half, 16> hv;
#pragma unroll
                            for (int j = 0; j < 16; ++j) hv[j] = (half) (float) qv[j];
                            *reinterpret_cast<sycl::vec<half, 16>*>(ap + row * 32 + hs * 16) = hv;
                            sycl::group_barrier(sg);
                            jm::joint_matrix_load(sg, a0, lpm(ap), (size_t) 32);
                            jm::joint_matrix_load(sg, a1, lpm(ap + 16), (size_t) 32);
                            sycl::group_barrier(sg);
                            jm::joint_matrix_mad(sg, cm[t], a0, b0, cm[t]);
                            jm::joint_matrix_mad(sg, cm[t], a1, b1, cm[t]);
                        }
                    }
                } else {
                    jm::joint_matrix<sycl::sub_group, half, jm::use::a, 8, 16, jm::layout::row_major> a0[UB][T], a1[UB][T];
#pragma unroll
                    for (int i = 0; i < UB; ++i)
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int64_t tile = sycl::min(tile0 + t, tiles - 1);
                            const int64_t kk = (int64_t) (u0 + i) * 32;
                            jm::joint_matrix_load(sg, a0[i][t], gpm((const half*) w + tile * 8 * K + kk), (size_t) K);
                            jm::joint_matrix_load(sg, a1[i][t], gpm((const half*) w + tile * 8 * K + kk + 16), (size_t) K);
                        }
#pragma unroll
                    for (int i = 0; i < UB; ++i) {
                        const int u = u0 + i;
                        jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b0, b1;
                        jm::joint_matrix_load(sg, b0, gpm(reinterpret_cast<const half*>(xs + (u * 16) * 16)), (size_t) 32);
                        jm::joint_matrix_load(sg, b1, gpm(reinterpret_cast<const half*>(xs + (u * 16 + 8) * 16)), (size_t) 32);
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            jm::joint_matrix_mad(sg, cm[t], a0[i][t], b0, cm[t]);
                            jm::joint_matrix_mad(sg, cm[t], a1[i][t], b1, cm[t]);
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) jm::joint_matrix_store(sg, cm[t], lpm(rp_ + (sgi * T + t) * 128), (size_t) 16, jm::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int i = li; i < RP * T * 8 * M; i += SG * NSG) {
                const int m = i % M, e = (i / M) % 8, rt = i / (M * 8);
                const int r = rt / T, t = rt % T;
                const int64_t n = ((int64_t) it.get_group(0) * (RP * T) + rt) * 8 + e;
                if (n >= N) continue;
                float s = 0.0f;
                for (int j = 0; j < KS; ++j) s += rp_[((r * KS + j) * T + t) * 128 + e * 16 + m];
                if (Q8) s *= wscale[n];
                float v = s + (bias ? bias[n] : 0.0f);
                if (gelu) v = 0.5f * v * (1.0f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                float* o = out + m * ldo + n;
                *o = acc ? *o + v : v;
            }
        });
    });
}

// per-channel int8: scale a row = max |w| / 127, q = round(w / scale); a work-group a row
void quant8(sycl::queue& q, const half* w, int64_t N, int64_t K, int8_t* wq, float* sc) {
    constexpr int WG = 256;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) N * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int li = (int) it.get_local_id(0);
        float mx = 0.0f;
        for (int64_t i = li; i < K; i += WG) mx = sycl::fmax(mx, sycl::fabs((float) w[r * K + i]));
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        const float s = mx > 0.0f ? mx / 127.0f : 1.0f;
        if (li == 0) sc[r] = s;
        for (int64_t i = li; i < K; i += WG) wq[r * K + i] = (int8_t) sycl::rint(sycl::clamp((float) w[r * K + i] / s, -127.0f, 127.0f));
    });
}
}  // namespace

extern "C" {

int ns_mgs_supported(int64_t M, int64_t K, int64_t N) {
    return (M == 1 || M == 2 || M == 6) && K > 0 && K % 128 == 0 && K <= KMAX && N > 0 ? 1 : 0;
}

int ns_mgs_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
                const float* norm_w, float eps) {
    NS_TRY
    if (!ns_mgs_supported(M, K, N)) return ns_fail("ns_mgs_gemv: 1, 2 or 6 rows, K a multiple of 128");
    if ((flags & NS_MGS_NORM) && (K > KMAX_NORM || !norm_w)) return ns_fail("ns_mgs_gemv: a normed input of at most 2,048 with its weights");
    if ((flags & NS_MGS_SWIGLU) && N % 2) return ns_fail("ns_mgs_gemv: SwiGLU takes an even number of rows");
    // two rows of the matrix a sub-group (the x rows are read once for both), eight weights a lane, K split over sub-groups
    // until about 1,024 sub-groups' worth of work-items are in flight (measured: 512 .. 4,096 within 2 %, V = 4 and R = 1 or 4 slower)
    constexpr int R = 2;
    const int64_t blocks = (flags & NS_MGS_SWIGLU) ? (N / 2 + R / 2 - 1) / (R / 2) : (N + R - 1) / R;
    const int ks = k_shares(blocks, K, 8, 1024);
    if (M == 1) gemv<1, R, 8>(g->q, x, 1, K, (const half*) w, N, bias, out, ldo, flags, norm_w, eps, ks);
    else if (M == 2) gemv<2, R, 8>(g->q, x, 2, K, (const half*) w, N, bias, out, ldo, flags, norm_w, eps, ks);
    else gemv<6, R, 8>(g->q, x, 6, K, (const half*) w, N, bias, out, ldo, flags, norm_w, eps, ks);
    return 0;
    NS_CATCH
}

int ns_mgs_xsupported(int64_t M, int64_t K, int64_t N) {
    return M >= 1 && M <= 8 && K > 0 && K % 128 == 0 && K <= KMAX && N > 0 && N % 8 == 0 ? 1 : 0;
}

int ns_mgs_xgemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, const float* wscale, int64_t N, const float* bias, float* out, int64_t ldo,
                 int flags, const float* norm_w, float eps, void* xs) {
    NS_TRY
    if (!ns_mgs_xsupported(M, K, N)) return ns_fail("ns_mgs_xgemv: 1 to 8 rows, K a multiple of 128, N a multiple of 8");
    if ((flags & NS_MGS_NORM) && (K > KMAX_NORM || !norm_w)) return ns_fail("ns_mgs_xgemv: a normed input of at most 2,048 with its weights");
    if (flags & NS_MGS_SWIGLU) return ns_fail("ns_mgs_xgemv: no SwiGLU");
    if (!xs) return ns_fail("ns_mgs_xgemv: a scratch of K * 32 bytes");
    xprep(g->q, x, (int) M, K, norm_w, eps, (uint32_t*) xs, flags & NS_MGS_NORM);
    // T tiles of 8 rows a sub-group, K shared by KS sub-groups: enough sub-groups in flight (NS_MG3_XT / NS_MG3_XKS override, for tuning)
    static const int xt = std::getenv("NS_MG3_XT") ? std::atoi(std::getenv("NS_MG3_XT")) : 1;
    static const int xks = std::getenv("NS_MG3_XKS") ? std::atoi(std::getenv("NS_MG3_XKS")) : 0;
    const int64_t tiles = N / 8;
    int ks = xks;
    if (ks <= 0) {
        if (wscale == nullptr) {
            ks = 4;   // measured on the B70: the half matrices' best split of K for the flow's shapes (2: -3 %, 8: -10 %)
        } else {
            ks = 1;
            while (ks < NSG && tiles * ks < 1024 && K / ((int64_t) (ks * 2) * 32) >= 1) ks *= 2;
        }
    }
    const bool q8 = wscale != nullptr;
    static const int xub = std::getenv("NS_MG3_XUB") ? std::atoi(std::getenv("NS_MG3_XUB")) : 2;
#define NS_X(T, KS, UB) (q8 ? xgemv<T, KS, true, UB>(g->q, (const uint32_t*) xs, (int) M, K, w, wscale, N, bias, out, ldo, flags) \
                            : xgemv<T, KS, false, UB>(g->q, (const uint32_t*) xs, (int) M, K, w, wscale, N, bias, out, ldo, flags))
#define NS_XU(T, KS) do { if (xub == 1) NS_X(T, KS, 1); else if (xub == 4) NS_X(T, KS, 4); else NS_X(T, KS, 2); } while (0)
    if (xt == 2) {
        if (ks == 1) NS_XU(2, 1); else if (ks == 2) NS_XU(2, 2); else if (ks == 4) NS_XU(2, 4); else NS_XU(2, 8);
    } else {
        if (ks == 1) NS_XU(1, 1); else if (ks == 2) NS_XU(1, 2); else if (ks == 4) NS_XU(1, 4); else NS_XU(1, 8);
    }
#undef NS_XU
#undef NS_X
    return 0;
    NS_CATCH
}

int ns_mgs_quant8(ns_gpu* g, const void* w, int64_t N, int64_t K, int8_t* wq, float* sc) {
    NS_TRY
    if (N <= 0 || K <= 0) return 0;
    quant8(g->q, (const half*) w, N, K, wq, sc);
    return 0;
    NS_CATCH
}

// The language model's down projections over a prompt's rows, in float32 (their inputs reach 2e4, sums 7e4: past half
// precision): out[m, n] (+)= sum_k x[m, k] w[n, k], w half. Tiles of 64 rows x 32 outputs a work-group of 16 x 16, each
// work-item 4 x 2 of them, K in chunks of 32 through local memory (each weight read once a tile of rows, not once a group of 8).
int ns_mgs_gemm_f32(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, float* out, int acc) {
    NS_TRY
    if (M <= 0 || N <= 0) return 0;
    if (K % 32 != 0) return ns_fail("ns_mgs_gemm_f32: K a multiple of 32");
    constexpr int BM = 64, BN = 32, BK = 32, LD = BK + 1;
    const half* wh = (const half*) w;
    const int64_t tm = (M + BM - 1) / BM, tn = (N + BN - 1) / BN;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> xs(sycl::range<1>(BM * LD), h);
        sycl::local_accessor<float, 1> ws(sycl::range<1>(BN * LD), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (tm * tn) * 256), sycl::range<1>(256)), [=](sycl::nd_item<1> it) {
            const int li = (int) it.get_local_id(0);
            const int64_t m0 = (it.get_group(0) / tn) * BM, n0 = (it.get_group(0) % tn) * BN;
            const int ty = li / 16, tx = li % 16;
            float a[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i][0] = 0.0f;
                a[i][1] = 0.0f;
            }
            for (int64_t k0 = 0; k0 < K; k0 += BK) {
                sycl::group_barrier(it.get_group());
                for (int idx = li; idx < BM * BK; idx += 256) {
                    const int r = idx / BK, c = idx % BK;
                    xs[r * LD + c] = m0 + r < M ? x[(m0 + r) * K + k0 + c] : 0.0f;
                }
                for (int idx = li; idx < BN * BK; idx += 256) {
                    const int r = idx / BK, c = idx % BK;
                    ws[r * LD + c] = n0 + r < N ? (float) wh[(n0 + r) * K + k0 + c] : 0.0f;
                }
                sycl::group_barrier(it.get_group());
#pragma unroll 8
                for (int kk = 0; kk < BK; ++kk) {
                    float xr[4], wr[2];
#pragma unroll
                    for (int i = 0; i < 4; ++i) xr[i] = xs[(ty + 16 * i) * LD + kk];
#pragma unroll
                    for (int j = 0; j < 2; ++j) wr[j] = ws[(tx + 16 * j) * LD + kk];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 2; ++j) a[i][j] += xr[i] * wr[j];
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t m = m0 + ty + 16 * i;
                if (m >= M) continue;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int64_t n = n0 + tx + 16 * j;
                    if (n >= N) continue;
                    float* o = out + m * N + n;
                    *o = acc ? *o + a[i][j] : a[i][j];
                }
            }
        });
    });
    return 0;
    NS_CATCH
}

// a work-group a row
int ns_mgs_rms(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* w, float eps, float* out) {
    NS_TRY
    if (M <= 0 || C <= 0) return 0;
    constexpr int WG = 128;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int li = (int) it.get_local_id(0);
        float s = 0.0f;
        for (int64_t i = li; i < C; i += WG) {
            const float v = x[r * C + i];
            s += v * v;
        }
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        const float inv = sycl::rsqrt(s / (float) C + eps);
        for (int64_t i = li; i < C; i += WG) out[r * C + i] = x[r * C + i] * inv * w[i];
    });
    return 0;
    NS_CATCH
}

int ns_mgs_rope_store(ns_gpu* g, const float* qkv, const int32_t* pos, int64_t Hq, int64_t Hkv, const float* inv_freq, float* qrot, float* kc, float* vc,
                      int64_t T) {
    NS_TRY
    const int64_t pairs = (Hq + Hkv) * (HD / 2), total = pairs + Hkv * HD;
    g->q.parallel_for(sycl::range<1>((size_t) total), [=](sycl::id<1> id) {
        const int64_t t = id[0], p = *pos;
        if (t < pairs) {
            const int64_t h = t / (HD / 2), i = t % (HD / 2);
            const float* src = qkv + h * HD;
            const float a = (float) p * inv_freq[i], c = sycl::cos(a), s = sycl::sin(a);
            const float x1 = src[i], x2 = src[i + HD / 2];
            const float r1 = x1 * c - x2 * s, r2 = x2 * c + x1 * s;
            if (h < Hq) {
                qrot[h * HD + i] = r1;
                qrot[h * HD + i + HD / 2] = r2;
            } else {
                float* d = kc + ((h - Hq) * T + p) * HD;
                d[i] = r1;
                d[i + HD / 2] = r2;
            }
        } else {
            const int64_t j = t - pairs, kh = j / HD, d = j % HD;
            vc[(kh * T + p) * HD + d] = qkv[(Hq + Hkv) * HD + j];
        }
    });
    return 0;
    NS_CATCH
}

// a work-group of 256 a query head: its keys' scores a sub-group a key, the group's max
// and sum, then the values: a work-item a (feature, quarter of the keys), the four partials summed
int ns_mgs_attn1(ns_gpu* g, const float* qrot, const float* kc, const float* vc, int64_t T, int64_t Hq, int64_t Hkv, const int32_t* pos, float* out) {
    NS_TRY
    if (T > 1024 || Hkv <= 0 || Hq % Hkv != 0) return ns_fail("ns_mgs_attn1: at most 1,024 positions, query heads a multiple of the key heads");
    constexpr int WG = 256;
    const int64_t G = Hq / Hkv;
    const float scale = 1.0f / sycl::sqrt((float) HD);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>((size_t) T), h);
        sycl::local_accessor<float, 1> part(sycl::range<1>(4 * HD), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) Hq * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto grp = it.get_group();
            const int64_t hq = it.get_group(0), kh = hq / G;
            const int li = (int) it.get_local_id(0);
            const int64_t nk = (int64_t) *pos + 1;
            const float* kb = kc + kh * T * HD;
            const float* vb = vc + kh * T * HD;
            // the scores: a sub-group a key, its lanes 4 features each (a coalesced row), the dot reduced by shuffles
            auto sg = it.get_sub_group();
            const int l = (int) sg.get_local_linear_id(), si = li / SG;
            const sycl::vec<float, 4> q4 = *reinterpret_cast<const sycl::vec<float, 4>*>(qrot + hq * HD + l * 4);
            for (int64_t j = si; j < nk; j += WG / SG) {
                const sycl::vec<float, 4> k4 = *reinterpret_cast<const sycl::vec<float, 4>*>(kb + j * HD + l * 4);
                const float s = sycl::reduce_over_group(sg, q4[0] * k4[0] + q4[1] * k4[1] + q4[2] * k4[2] + q4[3] * k4[3], sycl::plus<float>());
                if (l == 0) sc[j] = s * scale;
            }
            sycl::group_barrier(grp);
            float mx = -INFINITY;
            for (int64_t j = li; j < nk; j += WG) mx = sycl::fmax(mx, sc[j]);
            mx = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());
            float sum = 0.0f;
            for (int64_t j = li; j < nk; j += WG) {
                const float e = sycl::exp(sc[j] - mx);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(grp, sum, sycl::plus<float>());
            sycl::group_barrier(grp);
            const int d = li % HD, jg = li / HD;
            float a = 0.0f;
            for (int64_t j = jg; j < nk; j += 4) a += sc[j] * vb[j * HD + d];
            part[jg * HD + d] = a;
            sycl::group_barrier(grp);
            if (li < HD) out[hq * HD + li] = (part[li] + part[HD + li] + part[2 * HD + li] + part[3 * HD + li]) / sum;
        });
    });
    return 0;
    NS_CATCH
}

// a sub-group a (row, head): lanes take the rotary pairs (i, i + 16) of the head's 32, the dot over the group's keys reduced
// across the lanes, the weighted values 4 features a lane. Rows of a group see every row (no mask).
int ns_mgs_dit_attn(ns_gpu* g, const float* qkv, int64_t rows, int64_t group, int64_t H, const float* inv_freq, float* out) {
    NS_TRY
    if (rows <= 0) return 0;
    if (group < 1 || group > 4 || rows % group != 0) return ns_fail("ns_mgs_dit_attn: groups of 1 to 4 rows");
    const float scale = 1.0f / sycl::sqrt((float) HD);
    const int64_t W = 3 * H * HD;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (rows * H) * SG), sycl::range<1>(SG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int l = (int) sg.get_local_linear_id();
        const int64_t r = it.get_group(0) / H, h = it.get_group(0) % H;
        const int64_t g0 = r / group * group;
        const int pr = (int) (r % group);
        const float* q = qkv + r * W + h * HD;
        float ia[2], ca[2][4], sa[2][4];
        float q1[2], q2[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            ia[t] = inv_freq[l + 16 * t];
            q1[t] = q[l + 16 * t];
            q2[t] = q[l + 16 * t + 32];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < group) {
                    const float a = (float) j * ia[t];
                    ca[t][j] = sycl::cos(a);
                    sa[t][j] = sycl::sin(a);
                }
            }
        }
        // the query's rotated pairs at its place in the group
        float qa1[2], qa2[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            float c = 1.0f, s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (j == pr) {
                    c = ca[t][j];
                    s = sa[t][j];
                }
            qa1[t] = q1[t] * c - q2[t] * s;
            qa2[t] = q2[t] * c + q1[t] * s;
        }
        float sc[4];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < group) {
                const float* k = qkv + (g0 + j) * W + H * HD + h * HD;
                float d = 0.0f;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float k1 = k[l + 16 * t], k2 = k[l + 16 * t + 32];
                    const float kr1 = k1 * ca[t][j] - k2 * sa[t][j], kr2 = k2 * ca[t][j] + k1 * sa[t][j];
                    d += qa1[t] * kr1 + qa2[t] * kr2;
                }
                sc[j] = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                mx = sycl::fmax(mx, sc[j]);
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < group) {
                sc[j] = sycl::exp(sc[j] - mx);
                sum += sc[j];
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < group) {
                const float* v = qkv + (g0 + j) * W + 2 * H * HD + h * HD;
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[t] += sc[j] * v[l + 16 * t];
            }
        }
        float* o = out + r * (H * HD) + h * HD;
#pragma unroll
        for (int t = 0; t < 4; ++t) o[l + 16 * t] = acc[t] / sum;
    });
    return 0;
    NS_CATCH
}

namespace {
// x_embedder row c over a 64-wide input: the half weights in 8 vectors
inline float dot64(const half* w, const float* x) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 64; k += 8) {
        const sycl::vec<half, 8> wv = *reinterpret_cast<const sycl::vec<half, 8>*>(w + k);
#pragma unroll
        for (int i = 0; i < 8; ++i) s += (float) wv[i] * x[k + i];
    }
    return s;
}
}  // namespace

int ns_mgs_flow_in(ns_gpu* g, const float* tm, const float* cz, const float* tu, const float* hist, const float* y, const void* xw, const float* xb,
                   float* out) {
    NS_TRY
    const half* w = (const half*) xw;
    constexpr int D = 1024;
    g->q.parallel_for(sycl::range<1>(D), [=](sycl::id<1> id) {
        const int c = (int) id[0];
        const float eh = dot64(w + c * 64, hist) + xb[c];
        const float ex = dot64(w + c * 64, y) + xb[c];
        out[c] = tm[c] + cz[c];
        out[D + c] = eh;
        out[2 * D + c] = ex;
        out[3 * D + c] = tu[c];
        out[4 * D + c] = eh;
        out[5 * D + c] = ex;
    });
    return 0;
    NS_CATCH
}

// a work-group of 64 a latent value i: its row i of the projection against rows 2 and 5 normed (each work-item 16 features)
int ns_mgs_flow_out(ns_gpu* g, const float* x, const float* nw, float eps, const void* fw, const float* fb, const float* yin, float* yout, float cfgp,
                    float dt) {
    NS_TRY
    const half* w = (const half*) fw;
    constexpr int D = 1024, WG = 64, PER = D / WG;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>(64 * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        auto grp = it.get_group();
        const int i = (int) it.get_group(0), li = (int) it.get_local_id(0);
        float s2 = 0.0f, s5 = 0.0f, p2 = 0.0f, p5 = 0.0f;
#pragma unroll
        for (int u = 0; u < PER; u += 4) {
            const int k = li * PER + u;
            const sycl::vec<float, 4> a = *reinterpret_cast<const sycl::vec<float, 4>*>(x + 2 * D + k);
            const sycl::vec<float, 4> b = *reinterpret_cast<const sycl::vec<float, 4>*>(x + 5 * D + k);
            const sycl::vec<float, 4> n = *reinterpret_cast<const sycl::vec<float, 4>*>(nw + k);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float wv = (float) w[(int64_t) i * D + k + e];
                s2 += a[e] * a[e];
                s5 += b[e] * b[e];
                p2 += wv * (a[e] * n[e]);
                p5 += wv * (b[e] * n[e]);
            }
        }
        s2 = sycl::reduce_over_group(grp, s2, sycl::plus<float>());
        s5 = sycl::reduce_over_group(grp, s5, sycl::plus<float>());
        p2 = sycl::reduce_over_group(grp, p2, sycl::plus<float>());
        p5 = sycl::reduce_over_group(grp, p5, sycl::plus<float>());
        if (li == 0) {
            const float v = sycl::rsqrt(s2 / (float) D + eps) * p2 + fb[i];
            const float vn = sycl::rsqrt(s5 / (float) D + eps) * p5 + fb[i];
            yout[i] = yin[i] + dt * (vn + cfgp * (v - vn));
        }
    });
    return 0;
    NS_CATCH
}

int ns_mgs_agg_in(ns_gpu* g, const float* cls, const float* y, const void* xw, const float* xb, float* out) {
    NS_TRY
    const half* w = (const half*) xw;
    constexpr int D = 1024;
    g->q.parallel_for(sycl::range<1>(D), [=](sycl::id<1> id) {
        const int c = (int) id[0];
        out[c] = cls[c];
        out[D + c] = dot64(w + c * 64, y) + xb[c];
    });
    return 0;
    NS_CATCH
}

int ns_mgs_finish(ns_gpu* g, const float* y, float* hist, float* res) {
    NS_TRY
    g->q.parallel_for(sycl::range<1>(64), [=](sycl::id<1> id) {
        const float v = y[id[0]];
        hist[id[0]] = v;
        res[id[0]] = v;
    });
    return 0;
    NS_CATCH
}

using Graph = X::command_graph<X::graph_state::modifiable>;
using Exec = X::command_graph<X::graph_state::executable>;

int ns_mgs_graph_begin(ns_gpu* g, void** graph) {
    NS_TRY
    auto* gr = new Graph(g->q.get_context(), g->q.get_device());
    gr->begin_recording(g->q);
    *graph = gr;
    return 0;
    NS_CATCH
}

int ns_mgs_graph_end(ns_gpu* g, void* graph, void** exec) {
    NS_TRY
    auto* gr = (Graph*) graph;
    gr->end_recording(g->q);
    *exec = new Exec(gr->finalize());
    delete gr;
    return 0;
    NS_CATCH
}

int ns_mgs_graph_launch(ns_gpu* g, void* exec) {
    NS_TRY
    g->q.ext_oneapi_graph(*(Exec*) exec);
    return 0;
    NS_CATCH
}

void ns_mgs_graph_free(void* exec) {
    delete (Exec*) exec;
}

}  // extern "C"
