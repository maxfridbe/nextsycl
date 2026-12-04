// frs.cpp: FireRedTTS3's silo (frs.h) - the backbone's decode step as five launches a layer (the norm read into the
// product, SwiGLU taken out of the gate / up product, q / k norm + rotary positions + the cache's store + the attention
// in one kernel that reads its position from device memory), and the command graph a patch is recorded in. Started from
// the Qwen3-TTS silo's q3s.cpp (itself from mm3.cpp's gemv and attention): copied, then changed (rule 6). Sub-groups
// of 16 (Xe2's native width).
#include "ns.h"
#include "ns_internal.hpp"
#include "frs.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <limits>

namespace {
using half = sycl::half;
namespace X = sycl::ext::oneapi::experimental;
constexpr int SG = 16;
constexpr int HD = 128;   // a head's width

// ---- the decode's product. A work-group of 8 sub-groups; each sub-group R output rows (a block) over a share of K:
// KS sub-groups split a block's K (interleaved chunks of SG * V), their sums merged through local memory. Its lanes
// read V weights at a time (16 bytes: 8 halfs or 16 int8), x's V values once for all R rows (R large for int8, whose
// x would otherwise be read from cache twice for every weight byte). NORM: each x row's 1 / rms reduced over the
// work-group first, the row read normed (x * inv * weight); SWIGLU: the block is R/2 gate rows and their R/2 up rows,
// the output silu(gate) * up.
constexpr int NSG = 8;
constexpr int64_t KMAX_NORM = 2048;   // the widest normed input (the talker's hidden)
constexpr int64_t Q8 = 32;            // grouped int8: weights a scale

template <typename WT, int MM, int R, bool GQ>
void gemv(sycl::queue& q, const float* x, int M, int64_t K, const WT* w, const float* gscale, int64_t N, const float* bias, float* out,
          int64_t ldo, int flags, const float* norm_w, float eps, int KS) {
    constexpr int V = sizeof(WT) == 1 ? 16 : 8, RH = R / 2;
    const bool norm = flags & NS_FRS_NORM, acc = flags & NS_FRS_ACC, swiglu = flags & NS_FRS_SWIGLU;
    const int64_t Nh = N / 2;
    const int64_t blocks = swiglu ? (Nh + RH - 1) / RH : (N + R - 1) / R;
    const int per_wg = NSG / KS;   // blocks a work-group
    const int64_t groups = (blocks + per_wg - 1) / per_wg;
    const int64_t step = (int64_t) KS * SG * V;
    // GQ: int8 with a half scale every Q8 weights of a row (gscale [N, K / Q8] half); else a float scale a row (or none)
    const float* scale = GQ ? nullptr : gscale;
    const int64_t KG = K / Q8;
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
                sycl::vec<WT, V> wv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wv[r] = *reinterpret_cast<const sycl::vec<WT, V>*>(w + rows[r] * K + k);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float gs = GQ ? (float) reinterpret_cast<const half*>(gscale)[rows[r] * KG + k / Q8] : 1.0f;
#pragma unroll
                    for (int m = 0; m < MM; ++m) {
                        if (m < M) {
                            float s = 0.0f;
#pragma unroll
                            for (int i = 0; i < V; ++i) s += (float) wv[r][i] * xv[m][i];
                            a[m][r] += GQ ? s * gs : s;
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
                        if (scale) {
                            gt *= scale[rows[r]];
                            up *= scale[rows[r + RH]];
                        }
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
                        const float v = a[m][r] * (scale ? scale[n] : 1.0f) + (bias ? bias[n] : 0.0f);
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


// q / k of a row: 128 values a head over a sub-group (8 a lane, strided by 16), RMS-normed and rotated at `pos`
inline void norm_rope(float v[8], const float* weight, float eps, const float* inv_freq, float pos, int l, sycl::sub_group sg) {
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss += v[j] * v[j];
    const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, ss, sycl::plus<float>()) / 128.0f + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = weight[l + 16 * j] * (v[j] * inv);
    float o[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = l + 16 * j;
        const float a = pos * inv_freq[i], c = sycl::cos(a), s = sycl::sin(a);
        o[j] = v[j] * c - v[j + 4] * s;
        o[j + 4] = v[j + 4] * c + v[j] * s;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = o[j];
}

// the attention kernel's work-group: 8 sub-groups
constexpr int ATT_SG = 8, ATT_WG = ATT_SG * SG;

// a head's 128 values from a row (8 a lane, strided by 16) RMS-normed and rotated at `pos`, into local memory at
// their places (scaled)
inline void head_to_local(const float* src, const float* weight, float eps, const float* inv_freq, float pos, float scale, float* dst, int l,
                          sycl::sub_group sg) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = src[l + 16 * j];
    norm_rope(v, weight, eps, inv_freq, pos, l, sg);
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[l + 16 * j] = v[j] * scale;
}
}  // namespace

// the talker's attention for G query heads a key head (ns_frs_attn): G a constant, so the per-head state stays in
// registers
template <int G>
int attn_t(ns_gpu* g, float* qkv, int64_t H, int64_t Hkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq,
                const int32_t* pos, void* kc, void* vc, int64_t T, int64_t splits, float* out, float* part, int32_t* counters) {
    half* kco = (half*) kc;
    half* vco = (half*) vc;
    const int64_t ns = splits;
    const float scale = 1.0f / sycl::sqrt((float) HD);
    // a work-group per (key head, split): the G query heads (and, in the split holding the new position, the new key
    // and value, stored) normed and rotated into local memory; then the split's keys a tile of TK at a time - the
    // tile's keys and values read into local memory by the whole work-group at once, its scores a sub-group a key,
    // a running softmax a work-item a feature. The keys so far split into as many parts as give each about KS_KEYS
    // (at most `splits`; the work-groups past them leave at once); a part's partial (sum, max, total) merged with the
    // others' by the key head's last work-group to finish (a counter a key head, reset by it)
    constexpr int TK = 32, KS_KEYS = 32, MAXP = 24;
    if (splits > 64) return ns_fail("ns_frs_attn: at most 64 splits");
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>((size_t) (G + 2) * HD), h);
        sycl::local_accessor<half, 1> kt(sycl::range<1>((size_t) TK * HD), h);
        sycl::local_accessor<half, 1> vt(sycl::range<1>((size_t) TK * HD), h);
        sycl::local_accessor<float, 1> sc(sycl::range<1>((size_t) (G * TK)), h);
        sycl::local_accessor<int, 1> last(sycl::range<1>(1), h);
        sycl::local_accessor<float, 1> mls(sycl::range<1>((size_t) G * 64 * 2), h);
        sycl::local_accessor<float, 1> tm(sycl::range<1>((size_t) G * 2), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (Hkv * ns) * ATT_WG), sycl::range<1>(ATT_WG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            auto grp = it.get_group();
            const int l = (int) sg.get_local_linear_id(), si = (int) sg.get_group_linear_id(), li = (int) it.get_local_id(0);
            const int64_t sp = it.get_group(0) % ns, hk = it.get_group(0) / ns;
            const int64_t p = *pos;
            const int64_t kv_end = p + 1;
            const int64_t nu = sycl::clamp((kv_end + KS_KEYS - 1) / KS_KEYS, (int64_t) 1, sycl::min(ns, (int64_t) MAXP));   // the parts used
            if (sp >= nu) return;
            const int64_t per = (kv_end + nu - 1) / nu;
            const int64_t j0 = sp * per, j1 = sycl::min(kv_end, (sp + 1) * per);
            const bool mine = j0 <= p && p < j1;   // this split holds the new position
            float* kn = &qs[G * HD];
            float* vn = &qs[(G + 1) * HD];
            if (si < G) {
                head_to_local(qkv + (hk * G + si) * HD, q_norm, eps, inv_freq, (float) p, scale, &qs[si * HD], l, sg);
            } else if (si == G && mine) {
                head_to_local(qkv + (H + hk) * HD, k_norm, eps, inv_freq, (float) p, 1.0f, kn, l, sg);
                half* kd = kco + (hk * T + p) * HD;
                half* vd = vco + (hk * T + p) * HD;
                const float* vr = qkv + (H + Hkv + hk) * HD;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int i = l + 16 * j;
                    kd[i] = (half) kn[i];
                    vd[i] = (half) vr[i];
                    vn[i] = vr[i];
                }
            }
            const half* kb = kco + hk * T * HD;
            const half* vb = vco + hk * T * HD;
            float m[G], L[G], acc[G];
#pragma unroll
            for (int gq = 0; gq < G; ++gq) {
                m[gq] = -INFINITY;
                L[gq] = 0.0f;
                acc[gq] = 0.0f;
            }
            const int d = li;   // this work-item's feature (ATT_WG == HD)
            for (int64_t t0 = j0; t0 < j1; t0 += TK) {
                const int tn = (int) sycl::min((int64_t) TK, j1 - t0);
                sycl::group_barrier(grp);
                // the tile's keys and values: 16 pieces of 8 a row, every work-item a few, all at once (the new
                // position's from local memory, as the cache holds them: half)
                for (int idx = li; idx < tn * 16; idx += ATT_WG) {
                    const int j = idx / 16, c = (idx % 16) * 8;
                    sycl::vec<half, 8> kv, vv;
                    if (t0 + j == p) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            kv[i] = (half) kn[c + i];
                            vv[i] = (half) vn[c + i];
                        }
                    } else {
                        kv = *reinterpret_cast<const sycl::vec<half, 8>*>(kb + (t0 + j) * HD + c);
                        vv = *reinterpret_cast<const sycl::vec<half, 8>*>(vb + (t0 + j) * HD + c);
                    }
                    *reinterpret_cast<sycl::vec<half, 8>*>(&kt[j * HD + c]) = kv;
                    *reinterpret_cast<sycl::vec<half, 8>*>(&vt[j * HD + c]) = vv;
                }
                sycl::group_barrier(grp);
                // the scores: a sub-group a key
                for (int j = si; j < tn; j += ATT_SG) {
#pragma unroll
                    for (int gq = 0; gq < G; ++gq) {
                        float s = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) s += qs[gq * HD + l * 8 + i] * (float) kt[j * HD + l * 8 + i];
                        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
                        if (l == 0) sc[gq * TK + j] = s;
                    }
                }
                sycl::group_barrier(grp);
                // each head's tile max, its weights exp(s - max) and their total, a sub-group a head
                if (si < G) {
                    float mx = -INFINITY;
                    for (int j = l; j < tn; j += SG) mx = sycl::fmax(mx, sc[si * TK + j]);
                    const float mt = sycl::fmax(m[si], sycl::reduce_over_group(sg, mx, sycl::maximum<float>()));
                    float tot = 0.0f;
                    for (int j = l; j < tn; j += SG) {
                        const float e = sycl::exp(sc[si * TK + j] - mt);
                        sc[si * TK + j] = e;
                        tot += e;
                    }
                    tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
                    if (l == 0) {
                        tm[2 * si] = mt;
                        tm[2 * si + 1] = tot;
                    }
                }
                sycl::group_barrier(grp);
                // the running softmax, a work-item a feature of every head (the tile's values 8 at a time)
#pragma unroll
                for (int gq = 0; gq < G; ++gq) {
                    const float mt = tm[2 * gq];
                    const float c = sycl::exp(m[gq] - mt);
                    float at = 0.0f;
                    for (int j0 = 0; j0 < tn; j0 += 8) {
                        float vv[8], ww[8];
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const bool in = j0 + u < tn;
                            vv[u] = in ? (float) vt[(j0 + u) * HD + d] : 0.0f;
                            ww[u] = in ? sc[gq * TK + j0 + u] : 0.0f;
                        }
#pragma unroll
                        for (int u = 0; u < 8; ++u) at += ww[u] * vv[u];
                    }
                    L[gq] = L[gq] * c + tm[2 * gq + 1];
                    acc[gq] = acc[gq] * c + at;
                    m[gq] = mt;
                }
            }
#pragma unroll
            for (int gq = 0; gq < G; ++gq) {
                const int64_t hq = hk * G + gq;
                if (nu == 1) {
                    out[hq * HD + d] = L[gq] > 0.0f ? acc[gq] / L[gq] : 0.0f;
                } else {
                    float* pp = part + (hq * ns + sp) * (HD + 2);
                    pp[d] = acc[gq];
                    if (d == 0) {
                        pp[HD] = m[gq];
                        pp[HD + 1] = L[gq];
                    }
                }
            }
            if (nu == 1) return;
            // the last of the key head's parts to finish merges them
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            sycl::group_barrier(grp);
            if (li == 0) {
                sycl::atomic_ref<int32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space> cnt(counters[hk]);
                last[0] = cnt.fetch_add(1) == nu - 1;
            }
            sycl::group_barrier(grp);
            if (!last[0]) return;
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
            // the parts' (max, total) into local memory at once, then a work-item a feature its sums (loads in flight)
            for (int idx = li; idx < G * nu; idx += ATT_WG) {
                const int64_t gq = idx / nu, k = idx % nu;
                const float* pp = part + ((hk * G + gq) * ns + k) * (HD + 2);
                mls[(gq * 64 + k) * 2] = pp[HD];
                mls[(gq * 64 + k) * 2 + 1] = pp[HD + 1];
            }
            sycl::group_barrier(grp);
#pragma unroll
            for (int gq = 0; gq < G; ++gq) {
                const int64_t hq = hk * G + gq;
                const float* pp = part + hq * ns * (HD + 2);
                float mx = -INFINITY;
                for (int64_t k = 0; k < nu; ++k) mx = sycl::fmax(mx, mls[(gq * 64 + k) * 2]);
                float Lt = 0.0f, A = 0.0f;
                if (mx != -INFINITY) {
                    for (int64_t k0 = 0; k0 < nu; k0 += 8) {
                        float av[8];
#pragma unroll
                        for (int u = 0; u < 8; ++u) av[u] = k0 + u < nu ? pp[(k0 + u) * (HD + 2) + d] : 0.0f;
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            if (k0 + u < nu) {
                                const float e = sycl::exp(mls[(gq * 64 + k0 + u) * 2] - mx);
                                Lt += mls[(gq * 64 + k0 + u) * 2 + 1] * e;
                                A += av[u] * e;
                            }
                        }
                    }
                }
                out[hq * HD + d] = Lt > 0.0f ? A / Lt : 0.0f;
            }
            if (li == 0) counters[hk] = 0;
        });
    });
    return 0;
}

namespace {
using Graph = X::command_graph<X::graph_state::modifiable>;
using Exec = X::command_graph<X::graph_state::executable>;
}  // namespace

extern "C" {

int ns_frs_supported(int64_t head, int64_t group, int64_t k) {
    return head == HD && (group == 1 || group == 2 || group == 4) && k % 256 == 0;
}

int ns_frs_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
                const float* norm_w, float eps) {
    NS_TRY
    if (M <= 0 || N <= 0) return 0;
    if (M > 8 || K % 256 != 0) return ns_fail("ns_frs_gemv: at most 8 rows, K a multiple of 256");
    if ((flags & NS_FRS_NORM) && (K > KMAX_NORM || !norm_w)) return ns_fail("ns_frs_gemv: a normed input of at most 2,048");
    if ((flags & NS_FRS_SWIGLU) && N % 2) return ns_fail("ns_frs_gemv: SwiGLU takes an even number of rows");
    constexpr int R = 2;
    const int64_t blocks = (flags & NS_FRS_SWIGLU) ? (N / 2 + R / 2 - 1) / (R / 2) : (N + R - 1) / R;
    const int ks = k_shares(blocks, K, 8);
#define FRS_GEMV(MM) gemv<half, MM, R, false>(g->q, x, (int) M, K, (const half*) w, nullptr, N, bias, out, ldo, flags, norm_w, eps, ks)
    if (M == 1) FRS_GEMV(1);
    else if (M == 2) FRS_GEMV(2);
    else FRS_GEMV(8);
#undef FRS_GEMV
    return 0;
    NS_CATCH
}

int64_t ns_frs_attn_scratch(int64_t Hq, int64_t splits) {
    return splits > 1 ? Hq * splits * (HD + 2) : 0;
}

int ns_frs_attn(ns_gpu* g, float* qkv, int64_t H, int64_t Hkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq,
                const int32_t* pos, void* kc, void* vc, int64_t T, int64_t splits, float* out, float* part, int32_t* counters) {
    NS_TRY
    if (splits < 1 || (splits > 1 && (!part || !counters))) return ns_fail("ns_frs_attn: splits and their scratch");
    if (H % Hkv) return ns_fail("ns_frs_attn: query heads a multiple of the key heads");
    switch (H / Hkv) {
    case 1: return attn_t<1>(g, qkv, H, Hkv, q_norm, k_norm, eps, inv_freq, pos, kc, vc, T, splits, out, part, counters);
    case 2: return attn_t<2>(g, qkv, H, Hkv, q_norm, k_norm, eps, inv_freq, pos, kc, vc, T, splits, out, part, counters);
    case 4: return attn_t<4>(g, qkv, H, Hkv, q_norm, k_norm, eps, inv_freq, pos, kc, vc, T, splits, out, part, counters);
    default: return ns_fail("ns_frs_attn: 1, 2 or 4 query heads a key head");
    }
    NS_CATCH
}

int ns_frs_pos_add(ns_gpu* g, int32_t* pos, int32_t n) {
    NS_TRY
    g->q.single_task([=] { *pos += n; });
    return 0;
    NS_CATCH
}

int ns_frs_flow_in(ns_gpu* g, float* xt, const float* noise, int64_t rows, int64_t keep, int64_t C) {
    NS_TRY
    // one work-group: the last `keep` rows of xt [rows, C] to its first rows (all read before any is written), the rest
    // of the rows from `noise` (rows - keep rows)
    const int64_t n_keep = keep * C, n_new = (rows - keep) * C;
    if (n_keep + n_new != rows * C || n_keep > 1024 * 4) return ns_fail("ns_frs_flow_in: rows and keep");
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1024), sycl::range<1>(1024)), [=](sycl::nd_item<1> it) {
        const int li = (int) it.get_local_id(0);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t i = li + 1024 * j;
            v[j] = i < n_keep ? xt[(rows - keep) * C + i] : 0.0f;
        }
        sycl::group_barrier(it.get_group());
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t i = li + 1024 * j;
            if (i < n_keep) xt[i] = v[j];
        }
        for (int64_t i = li; i < n_new; i += 1024) xt[n_keep + i] = noise[i];
    });
    return 0;
    NS_CATCH
}

int ns_frs_ring_push(ns_gpu* g, float* ring, int64_t rows, int64_t C) {
    NS_TRY
    // one work-group: rows 1.. of ring [rows, C] to rows 0.. (the last row is left for the caller's product)
    const int64_t n = (rows - 1) * C;
    if (n > 1024 * 8) return ns_fail("ns_frs_ring_push: too many values");
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1024), sycl::range<1>(1024)), [=](sycl::nd_item<1> it) {
        const int li = (int) it.get_local_id(0);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t i = li + 1024 * j;
            v[j] = i < n ? ring[C + i] : 0.0f;
        }
        sycl::group_barrier(it.get_group());
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t i = li + 1024 * j;
            if (i < n) ring[i] = v[j];
        }
    });
    return 0;
    NS_CATCH
}

int ns_frs_graph_begin(ns_gpu* g, void** graph) {
    NS_TRY
    auto* gr = new Graph(g->q.get_context(), g->q.get_device());
    gr->begin_recording(g->q);
    *graph = gr;
    return 0;
    NS_CATCH
}

int ns_frs_graph_end(ns_gpu* g, void* graph, void** exec) {
    NS_TRY
    auto* gr = (Graph*) graph;
    gr->end_recording(g->q);
    *exec = new Exec(gr->finalize());
    delete gr;
    return 0;
    NS_CATCH
}

int ns_frs_graph_launch(ns_gpu* g, void* exec) {
    NS_TRY
    g->q.ext_oneapi_graph(*(Exec*) exec);
    return 0;
    NS_CATCH
}

void ns_frs_graph_free(void* exec) {
    delete (Exec*) exec;
}

}  // extern "C"
