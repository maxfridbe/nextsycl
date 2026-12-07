// gps.cpp: Gepard's silo (gps.h) - a frame's step as one command graph: the backbone's layers as five launches each (the
// norm read into the product, SwiGLU taken out of the gate / up product, q / k norm + rotary positions + the cache's
// store in one kernel, the scores, the softmax with the gated sum), every position read from device memory. The product
// is FireRedTTS3's silo's (frs.cpp, itself from Qwen3-TTS's q3s.cpp): copied, then changed (rule 6). Sub-groups of 16.
#include "ns.h"
#include "ns_internal.hpp"
#include "gps.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <limits>

namespace {
using half = sycl::half;
namespace X = sycl::ext::oneapi::experimental;
constexpr int SG = 16;

// ---- the decode's product. A work-group of 8 sub-groups; each sub-group R output rows (a block) over a share of K:
// KS sub-groups split a block's K (interleaved chunks of SG * V), their sums merged through local memory. Its lanes
// read V = 8 half weights at a time (16 bytes), x's V values once for all R rows. NORM: each x row's 1 / rms reduced
// over the work-group first, the row read normed (x * inv * weight); SWIGLU: the block is R/2 gate rows and their R/2
// up rows, the output silu(gate) * up.
constexpr int NSG = 8;
constexpr int64_t KMAX_NORM = 2048;   // the widest normed input (the backbone's hidden)

template <int MM, int R>
void gemv(sycl::queue& q, const float* x, int M, int64_t K, const half* w, int64_t N, const float* bias, float* out,
          int64_t ldo, int flags, const float* norm_w, float eps, int KS) {
    constexpr int V = 8, RH = R / 2;
    const bool norm = flags & NS_GPS_NORM, acc = flags & NS_GPS_ACC, swiglu = flags & NS_GPS_SWIGLU;
    const int64_t Nh = N / 2;
    const int64_t blocks = swiglu ? (Nh + RH - 1) / RH : (N + R - 1) / R;
    const int per_wg = NSG / KS;   // blocks a work-group
    const int64_t groups = (blocks + per_wg - 1) / per_wg;
    const int64_t step = (int64_t) KS * SG * V;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>((size_t) NSG * MM * R), h);
        sycl::local_accessor<float, 1> inv(sycl::range<1>(MM), h);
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
                // each row's 1 / rms over the work-group (4 floats a work-item at a time)
                const int li = (int) it.get_local_id(0);
                for (int m = 0; m < M; ++m) {
                    float ss = 0.0f;
                    for (int64_t k = (int64_t) li * 4; k < K; k += SG * NSG * 4) {
                        const sycl::vec<float, 4> v = *reinterpret_cast<const sycl::vec<float, 4>*>(x + m * K + k);
                        ss += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
                    }
                    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                    if (li == 0) inv[m] = sycl::rsqrt(ss / (float) K + eps);
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int m = 0; m < MM; ++m) iv[m] = m < M ? inv[m] : 1.0f;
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
            for (int64_t k = ((int64_t) ks * SG + lane) * V; k < K; k += step) {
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
                sycl::vec<half, V> wv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wv[r] = *reinterpret_cast<const sycl::vec<half, V>*>(w + rows[r] * K + k);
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
                        const float v = a[m][r] + (bias ? bias[n] : 0.0f);
                        float* o = out + m * ldo + n;
                        *o = acc ? *o + v : v;
                    }
                }
            }
        });
    });
}

// K shares a block: enough sub-groups in flight for a narrow product (about 2,048 of them), each share at least one
// chunk of SG * V
int k_shares(int64_t blocks, int64_t K, int V) {
    int ks = 1;
    while (ks < NSG && blocks * ks < 2048 && K / ((int64_t) (ks * 2) * SG * V) >= 1) ks *= 2;
    return ks;
}

// ---- the attention of the one row (ns_gps_attn): three kernels, the position read from device memory
constexpr int HD = 256;   // a head's width
constexpr int HALF = HD / 2;
}  // namespace

using Graph = X::command_graph<X::graph_state::modifiable>;
using Exec = X::command_graph<X::graph_state::executable>;

extern "C" {

int ns_gps_supported(int64_t head, int64_t group, int64_t k) {
    return head == HD && group >= 1 && group <= 8 && k % 256 == 0;
}

int ns_gps_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
                const float* norm_w, float eps) {
    NS_TRY
    if (M <= 0 || N <= 0) return 0;
    if (M > 8 || K % 256 != 0) return ns_fail("ns_gps_gemv: at most 8 rows, K a multiple of 256");
    if ((flags & NS_GPS_NORM) && (K > KMAX_NORM || !norm_w)) return ns_fail("ns_gps_gemv: a normed input of at most 2,048");
    if ((flags & NS_GPS_SWIGLU) && N % 2) return ns_fail("ns_gps_gemv: SwiGLU takes an even number of rows");
    constexpr int R = 2;
    const int64_t blocks = (flags & NS_GPS_SWIGLU) ? (N / 2 + R / 2 - 1) / (R / 2) : (N + R - 1) / R;
    const int ks = k_shares(blocks, K, 8);
#define GPS_GEMV(MM) gemv<MM, R>(g->q, x, (int) M, K, (const half*) w, N, bias, out, ldo, flags, norm_w, eps, ks)
    if (M == 1) GPS_GEMV(1);
    else if (M == 2) GPS_GEMV(2);
    else GPS_GEMV(8);
#undef GPS_GEMV
    return 0;
    NS_CATCH
}

int64_t ns_gps_attn_scratch(int64_t H, int64_t T) {
    return H * T;
}

int ns_gps_attn(ns_gpu* g, float* qkv, int64_t H, int64_t Hkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq,
                const int32_t* pos, void* kc, void* vc, int64_t T, float* part, float* out) {
    NS_TRY
    if (Hkv <= 0 || H % Hkv) return ns_fail("ns_gps_attn: query heads a multiple of the key heads");
    const int64_t G = H / Hkv;
    half* kh = (half*) kc;
    half* vh = (half*) vc;
    // 1. each query and key head normed and rotated in place (a work-group of 128 a head: lane i holds the pair i, i + 128);
    // the key heads, and their values, stored at the position
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((H + Hkv) * HALF)), sycl::range<1>(HALF)), [=](sycl::nd_item<1> it) {
        const int64_t hd = it.get_group(0);
        const int i = (int) it.get_local_id(0);
        const bool is_q = hd < H;
        float* p = is_q ? qkv + hd * HD : qkv + 2 * H * HD + (hd - H) * HD;
        const float* w = is_q ? q_norm : k_norm;
        const float a0 = p[i], b0 = p[i + HALF];
        const float ss = sycl::reduce_over_group(it.get_group(), a0 * a0 + b0 * b0, sycl::plus<float>());
        const float inv = sycl::rsqrt(ss / (float) HD + eps);
        const float a = a0 * inv * w[i], b = b0 * inv * w[i + HALF];
        const int32_t ps = *pos;
        const float ang = (float) ps * inv_freq[i], c = sycl::cos(ang), s = sycl::sin(ang);
        const float ra = a * c - b * s, rb = b * c + a * s;
        p[i] = ra;
        p[i + HALF] = rb;
        if (!is_q) {
            const int64_t kvh = hd - H;
            const float* v = qkv + 2 * H * HD + Hkv * HD + kvh * HD;
            const int64_t at = (kvh * T + ps) * HD;
            kh[at + i] = (half) ra;
            kh[at + i + HALF] = (half) rb;
            vh[at + i] = (half) v[i];
            vh[at + i + HALF] = (half) v[i + HALF];
        }
    });
    // 2. the scores of each query head against positions 0..*pos (a work-item each; the rest of the capacity idle)
    const float scale = 1.0f / sycl::sqrt((float) HD);
    g->q.parallel_for(sycl::range<1>((size_t) (H * T)), [=](sycl::id<1> id) {
        const int64_t h = id[0] / T, t = id[0] % T;
        if (t > *pos) return;
        const float* q = qkv + h * HD;
        const half* k = kh + ((h / G) * T + t) * HD;
        float acc = 0.0f;
        for (int d = 0; d < HD; d += 8) {
            const sycl::vec<half, 8> k8 = *reinterpret_cast<const sycl::vec<half, 8>*>(k + d);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc += q[d + j] * (float) k8[j];
        }
        part[id[0]] = acc * scale;
    });
    // 3. softmax and the weighted sum, gated: a work-group of 256 a query head (its lanes the output's features)
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (H * HD)), sycl::range<1>(HD)), [=](sycl::nd_item<1> it) {
        const int64_t h = it.get_group(0), d = it.get_local_id(0);
        const int64_t n = *pos + 1;
        float* row = part + h * T;
        auto grp = it.get_group();
        float mx = -INFINITY;
        for (int64_t t = d; t < n; t += HD) mx = sycl::fmax(mx, row[t]);
        mx = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());
        float sum = 0.0f;
        for (int64_t t = d; t < n; t += HD) {
            const float p = sycl::exp(row[t] - mx);
            row[t] = p;
            sum += p;
        }
        sum = sycl::reduce_over_group(grp, sum, sycl::plus<float>());
        sycl::group_barrier(grp);
        const half* v = vh + (h / G) * T * HD + d;
        float acc = 0.0f;
        for (int64_t t = 0; t < n; ++t) acc += row[t] * (float) v[t * HD];
        const float gt = qkv[H * HD + h * HD + d];
        out[h * HD + d] = acc / sum / (1.0f + sycl::exp(-gt));
    });
    return 0;
    NS_CATCH
}

int ns_gps_pos_add(ns_gpu* g, int32_t* pos, int32_t n) {
    NS_TRY
    g->q.single_task([=] { *pos += n; });
    return 0;
    NS_CATCH
}

int ns_gps_graph_begin(ns_gpu* g, void** graph) {
    NS_TRY
    auto* gr = new Graph(g->q.get_context(), g->q.get_device());
    gr->begin_recording(g->q);
    *graph = gr;
    return 0;
    NS_CATCH
}

int ns_gps_graph_end(ns_gpu* g, void* graph, void** exec) {
    NS_TRY
    auto* gr = (Graph*) graph;
    gr->end_recording(g->q);
    *exec = new Exec(gr->finalize());
    delete gr;
    return 0;
    NS_CATCH
}

int ns_gps_graph_launch(ns_gpu* g, void* exec) {
    NS_TRY
    g->q.ext_oneapi_graph(*(Exec*) exec);
    return 0;
    NS_CATCH
}

void ns_gps_graph_free(void* exec) {
    delete (Exec*) exec;
}

}  // extern "C"
