// q4.cpp: the qwen4 engine's own kernels (q4.h) - Qwen4-35B-A3B's pieces that the shared ones do not have: the
// hyper-connections, DeltaNet's sigmoid-gated output norm, the router, the engram block and the QSA indexer with its
// sparse attention. After llama.cpp's qwen4exp graph (src/models/qwen4exp.cpp). Plain kernels first (the tuned ones are
// the silo's, kernels/llm/qwen4/silo).
#include "ns.h"
#include "ns_internal.hpp"
#include "q4.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <limits>

namespace {
using half = sycl::half;
constexpr int WGN = 256;
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf(float x) { return x * sigmoidf(x); }

// RMS-normalize one row of n values in place of the group's work-items: x * 1/sqrt(mean(x^2) + eps)
template <class It>
inline float row_scale(const It& it, const float* xr, int64_t n, float eps) {
    float ss = 0.0f;
    for (int64_t i = it.get_local_id(0); i < n; i += it.get_local_range(0)) ss += xr[i] * xr[i];
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    return 1.0f / sycl::sqrt(ss / (float) n + eps);
}
}  // namespace

namespace {
// ggml's rotate-half rotary cache: theta starts at the position and is multiplied by base^(-2 / n_rot) once a pair
inline void rope_pair(float pos, int64_t i, int64_t n_rot, float theta_base, float& c, float& s) {
    const float scale = sycl::pow(theta_base, -2.0f / (float) n_rot);
    float th = pos;
    for (int64_t k = 0; k < i; ++k) th *= scale;
    c = sycl::cos(th);
    s = sycl::sin(th);
}
}  // namespace

namespace {
constexpr int NSG = 4;          // sub-groups a work-group, each taking every NSG-th cell
constexpr int SGZ = 32;
constexpr int GQ = 8;           // query heads a key head
constexpr int DL = 8;           // features a lane (D 256)

template <bool DENSE>
void sattn(sycl::queue& q, const float* qp, int64_t qs, const half* kc, const half* vc, const int32_t* sel, int64_t K, int64_t T, int64_t Hkv, int64_t cap, int64_t p0, float* out) {
    constexpr int D = SGZ * DL;
    const float scale = 1.0f / sycl::sqrt((float) D);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(NSG * GQ), h);
        sycl::local_accessor<float, 1> sl(sycl::range<1>(NSG * GQ), h);
        sycl::local_accessor<float, 1> sacc(sycl::range<1>(NSG * GQ * D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * Hkv) * (NSG * SGZ), NSG * SGZ), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int64_t gi = it.get_group(0), hk = gi % Hkv, t = gi / Hkv;
            const int64_t p = p0 + t, nv = (p + 1) / 4, ntail = (p + 1) % 4;
            float qv[GQ][DL];
            for (int j = 0; j < GQ; ++j)
                for (int e = 0; e < DL; ++e) qv[j][e] = qp[t * qs + (hk * GQ + j) * D + lane * DL + e] * scale;
            float m[GQ], l[GQ], acc[GQ][DL];
            for (int j = 0; j < GQ; ++j) {
                m[j] = NEG_INF;
                l[j] = 0.0f;
                for (int e = 0; e < DL; ++e) acc[j][e] = 0.0f;
            }
            const int64_t n_items = DENSE ? p + 1 : 4 * K + ntail;
            for (int64_t idx = sgi; idx < n_items; idx += NSG) {
                int64_t cell;
                if (DENSE) {
                    cell = idx;
                } else if (idx < 4 * K) {
                    const int64_t j = sel[t * K + idx / 4];
                    if (j < 0 || j >= nv) continue;
                    cell = 4 * j + idx % 4;
                } else {
                    cell = 4 * nv + (idx - 4 * K);
                }
                const half* kr = kc + (hk * cap + cell) * D + lane * DL;
                const half* vr = vc + (hk * cap + cell) * D + lane * DL;
                float kf[DL], vf[DL];
                for (int e = 0; e < DL; ++e) { kf[e] = (float) kr[e]; vf[e] = (float) vr[e]; }
                float s[GQ];
                for (int j = 0; j < GQ; ++j) {
                    float d = 0.0f;
                    for (int e = 0; e < DL; ++e) d += qv[j][e] * kf[e];
                    s[j] = d;
                }
                for (int o = SGZ / 2; o > 0; o >>= 1)
                    for (int j = 0; j < GQ; ++j) s[j] += sycl::permute_group_by_xor(sg, s[j], o);
                for (int j = 0; j < GQ; ++j) {
                    const float mn = sycl::fmax(m[j], s[j]);
                    const float a = sycl::exp(m[j] - mn), pw = sycl::exp(s[j] - mn);
                    l[j] = l[j] * a + pw;
                    for (int e = 0; e < DL; ++e) acc[j][e] = acc[j][e] * a + pw * vf[e];
                    m[j] = mn;
                }
            }
            for (int j = 0; j < GQ; ++j) {
                if (lane == 0) { sm[sgi * GQ + j] = m[j]; sl[sgi * GQ + j] = l[j]; }
                for (int e = 0; e < DL; ++e) sacc[(sgi * GQ + j) * D + lane * DL + e] = acc[j][e];
            }
            sycl::group_barrier(it.get_group());
            const int tid = (int) it.get_local_linear_id();
            for (int o = tid; o < GQ * D; o += NSG * SGZ) {
                const int j = o / D, d = o % D;
                float M = NEG_INF;
                for (int s2 = 0; s2 < NSG; ++s2) M = sycl::fmax(M, sm[s2 * GQ + j]);
                float L = 0.0f, A = 0.0f;
                for (int s2 = 0; s2 < NSG; ++s2) {
                    const float ms = sm[s2 * GQ + j];
                    const float f = ms == NEG_INF ? 0.0f : sycl::exp(ms - M);
                    L += f * sl[s2 * GQ + j];
                    A += f * sacc[(s2 * GQ + j) * D + d];
                }
                out[t * (Hkv * GQ * D) + (hk * GQ + j) * D + d] = L > 0.0f ? A / L : 0.0f;
            }
        });
    });
}
}  // namespace

extern "C" {

int ns_q4_hc_norm(ns_gpu* g, const float* x, const float* w, float* y, int64_t T, int64_t S, int64_t N, float eps) {
    NS_TRY
    const int64_t rows = T * S;
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) rows * WGN, WGN), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const float* xr = x + r * N;
        const float sc = row_scale(it, xr, N, eps);
        const float* wr = w + (r % S) * N;
        for (int64_t i = it.get_local_id(0); i < N; i += WGN) y[r * N + i] = xr[i] * sc * wr[i];
    });
    return 0;
    NS_CATCH
}

int ns_q4_hc_lo(ns_gpu* g, const float* li, int64_t ld, float* lo, float* inj, int64_t T, int64_t R, int64_t S) {
    NS_TRY
    if (T <= 0) return 0;
    const float inv = 1.0f / (float) S;
    const int64_t W = inj ? R + S : R;
    g->q.parallel_for(sycl::range<1>((size_t) (T * W)), [=](sycl::id<1> id) {
        const int64_t i = id[0], t = i / W, c = i % W;
        const float v = li[t * ld + c] * inv;
        if (c < R) lo[t * R + c] = siluf(v);
        else inj[t * S + (c - R)] = v;
    });
    return 0;
    NS_CATCH
}

int ns_q4_hc_mix(ns_gpu* g, const float* xn, const float* gate, float* mixed, int64_t T, int64_t S, int64_t N) {
    NS_TRY
    if (T <= 0) return 0;
    const float inv = 1.0f / (float) S;
    g->q.parallel_for(sycl::range<1>((size_t) (T * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0], t = i / N, c = i % N;
        float acc = 0.0f;
        for (int64_t s = 0; s < S; ++s) {
            const int64_t o = (t * S + s) * N + c;
            acc += xn[o] * sigmoidf(gate[o]);
        }
        mixed[i] = acc * inv;
    });
    return 0;
    NS_CATCH
}

int ns_q4_hc_combine(ns_gpu* g, float* R, const float* blk, const float* inj, int64_t T, int64_t S, int64_t N) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * S * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0], c = i % N, ts = i / N, t = ts / S;
        R[i] += blk[t * N + c] * (2.0f * sigmoidf(inj[ts]));
    });
    return 0;
    NS_CATCH
}

int ns_q4_bcast(ns_gpu* g, const float* e, float* R, int64_t T, int64_t S, int64_t N) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * S * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0], c = i % N, t = i / (S * N);
        R[i] = e[t * N + c];
    });
    return 0;
    NS_CATCH
}

int ns_q4_gdn_out(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps) {
    NS_TRY
    const int64_t rows = T * H;
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) rows * 128, 128), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0), t = r / H, h = r % H;
        const float* orow = o + r * d;
        float ss = 0.0f;
        for (int64_t i = it.get_local_id(0); i < d; i += 128) ss += orow[i] * orow[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float sc = 1.0f / sycl::sqrt(ss / (float) d + eps);
        for (int64_t i = it.get_local_id(0); i < d; i += 128) y[r * d + i] = orow[i] * sc * w[i] * sigmoidf(z[t * zs + h * d + i]);
    });
    return 0;
    NS_CATCH
}

int ns_q4_route(ns_gpu* g, const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K) {
    NS_TRY
    if (T <= 0) return 0;
    if (E > 256 || K > 16) return ns_fail("ns_q4_route: at most 256 experts, 16 used");
    g->q.parallel_for(sycl::range<1>((size_t) T), [=](sycl::id<1> id) {
        const int64_t t = id[0];
        const float* l = logits + t * E;
        uint32_t taken[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float mx = NEG_INF;
        for (int64_t e = 0; e < E; ++e) mx = sycl::fmax(mx, l[e]);
        float pick_p[16];
        float sum = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            int64_t best = -1;
            float bv = NEG_INF;
            for (int64_t e = 0; e < E; ++e) {
                if (taken[e >> 5] & (1u << (e & 31))) continue;
                if (best < 0 || l[e] > bv) { best = e; bv = l[e]; }
            }
            taken[best >> 5] |= 1u << (best & 31);
            ids[t * K + k] = (int32_t) best;
            pick_p[k] = sycl::exp(bv - mx);
            sum += pick_p[k];
        }
        for (int64_t k = 0; k < K; ++k) w[t * K + k] = pick_p[k] / sum;
    });
    return 0;
    NS_CATCH
}

int ns_q4_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { out[id[0]] = siluf(gate[id[0]]) * up[id[0]]; });
    return 0;
    NS_CATCH
}

int ns_q4_moe_combine(ns_gpu* g, float* out, const float* ys, const float* w, int64_t T, int64_t K, int64_t N) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0], t = i / N, c = i % N;
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) acc += w[t * K + k] * ys[(t * K + k) * N + c];
        out[i] += acc;
    });
    return 0;
    NS_CATCH
}

int ns_q4_dot_rows(ns_gpu* g, const float* x, const float* w, float* out, int64_t T, int64_t N) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) T * WGN, WGN), [=](sycl::nd_item<1> it) {
        const int64_t t = it.get_group(0);
        float s = 0.0f;
        for (int64_t i = it.get_local_id(0); i < N; i += WGN) s += x[t * N + i] * w[i];
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        if (it.get_local_id(0) == 0) out[t] = s;
    });
    return 0;
    NS_CATCH
}

int ns_q4_shared_add(ns_gpu* g, float* y, const float* sh, const float* gl, int64_t T, int64_t N) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * N)), [=](sycl::id<1> id) { y[id[0]] += sigmoidf(gl[id[0] / N]) * sh[id[0]]; });
    return 0;
    NS_CATCH
}

int ns_q4_add(ns_gpu* g, float* y, const float* x, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { y[id[0]] += x[id[0]]; });
    return 0;
    NS_CATCH
}

// y = x rounded to half (mode 0) or bfloat16 (mode 1, round to nearest even, as ggml's fp32 -> bf16), kept as float32
int ns_q4_round(ns_gpu* g, const float* x, float* y, int64_t n, int mode) {
    NS_TRY
    if (n <= 0) return 0;
    if (mode == 0) {
        g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { y[id[0]] = (float) (half) x[id[0]]; });
    } else {
        g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
            uint32_t u = sycl::bit_cast<uint32_t>(x[id[0]]);
            if ((u & 0x7fffffffu) <= 0x7f800000u) u = (u + (0x7fffu + ((u >> 16) & 1u))) & 0xffff0000u;   // (NaN kept)
            y[id[0]] = sycl::bit_cast<float>(u);
        });
    }
    return 0;
    NS_CATCH
}

// ---- a Basalt pack's matrices, plainly (q4.h)

int ns_q4_pack_expand(ns_gpu* g, int form, const void* src, int64_t n, void* dst, int to_half) {
    NS_TRY
    if (n <= 0) return 0;
    if (form != 24 && form != 1043 && form != 1 && form != 40 && form != 42) return ns_fail("ns_q4_pack_expand: form " + std::to_string(form));
    if ((form == 40 || form == 42) && n % 64 != 0) return ns_fail("ns_q4_pack_expand: whole blocks of 64");
    const auto* p = static_cast<const uint8_t*>(src);
    auto* h = static_cast<half*>(dst);
    auto* f = static_cast<float*>(dst);
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        // an 8-bit float with 4 exponent bits (bias 7) and 3 of mantissa, no sign
        auto fp8 = [](uint32_t x) {
            const int e = (int) ((x >> 3) & 15u), m = (int) (x & 7u);
            return e == 0 ? sycl::ldexp((float) m, -9) : sycl::ldexp((float) (8 + m), e - 10);
        };
        float v;
        if (form == 24) {
            v = (float) static_cast<int8_t>(p[i]);
        } else if (form == 1043) {
            v = fp8(p[i] & 127u);
            if (p[i] & 128u) v = -v;
        } else if (form == 1) {
            v = (float) reinterpret_cast<const half*>(p)[i];
        } else if (form == 40) {
            const uint8_t* b = p + i / 64 * 36;
            const int j = (int) (i % 64), q = j / 16, c = j % 16;
            const uint32_t s = b[q] & 127u, by = b[4 + 8 * q + (c & 7)], nib = c < 8 ? (by & 15u) : (by >> 4);
            constexpr float lv[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
            v = lv[nib & 7u] * (s == 127u ? 0.0f : fp8(s));
            if (nib & 8u) v = -v;
        } else {
            const uint8_t* b = p + i / 64 * 18;
            const int j = (int) (i % 64);
            const float d = (float) sycl::bit_cast<half>((uint16_t) (b[0] | (b[1] << 8)));
            v = d * ((float) ((b[2 + j / 4] >> (2 * (j % 4))) & 3u) - 1.0f);
        }
        if (to_half) h[i] = (half) v;
        else f[i] = v;
    });
    return 0;
    NS_CATCH
}

int ns_q4_scale_rows(ns_gpu* g, float* y, int64_t T, int64_t ys, int64_t rows, const float* s, int one) {
    NS_TRY
    if (T <= 0 || rows <= 0) return 0;
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) rows), [=](sycl::id<2> id) { y[id[0] * ys + id[1]] *= s[one ? 0 : id[1]]; });
    return 0;
    NS_CATCH
}

// ---- the engram block

int ns_q4_ple_gate(ns_gpu* g, const float* key, const float* hid, const float* nk, const float* nq, float* gate, int64_t T, int64_t S, int64_t N, float eps) {
    NS_TRY
    const int64_t rows = T * S;
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>((size_t) rows * WGN, WGN), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0), s = r % S;
        const float* kr = key + r * N;
        const float* hr = hid + r * N;
        const float kscale = row_scale(it, kr, N, eps);
        const float hscale = row_scale(it, hr, N, eps);
        float acc = 0.0f;
        for (int64_t i = it.get_local_id(0); i < N; i += WGN) acc += (kr[i] * kscale * nk[s * N + i]) * (hr[i] * hscale * nq[s * N + i]);
        acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
        if (it.get_local_id(0) == 0) {
            const float sc = acc / sycl::sqrt((float) N);
            const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(sc), 1e-6f));
            const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
            gate[r] = sigmoidf(sgn * mag);
        }
    });
    return 0;
    NS_CATCH
}

int ns_q4_ple_gated(ns_gpu* g, const float* value, const float* gate, float* gated, int64_t T, int64_t S, int64_t N) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * S * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0], c = i % N, ts = i / N, t = ts / S;
        gated[i] = value[t * N + c] * gate[ts];
    });
    return 0;
    NS_CATCH
}

int ns_q4_ple_conv(ns_gpu* g, const float* x, float* hist, float* hist2, const float* w, float* out, int64_t T, int64_t C, int64_t kern, int64_t dil) {
    NS_TRY
    if (T <= 0) return 0;
    const int64_t H = (kern - 1) * dil;
    g->q.parallel_for(sycl::range<1>((size_t) (T * C)), [=](sycl::id<1> id) {
        const int64_t i = id[0], t = i / C, c = i % C;
        float acc = 0.0f;
        for (int64_t k = 0; k < kern; ++k) {
            const int64_t tau = t - (kern - 1 - k) * dil;
            const float v = tau >= 0 ? x[tau * C + c] : hist[(H + tau) * C + c];
            acc += w[c * kern + k] * v;
        }
        out[i] = siluf(acc);
    });
    // the history after these rows: the last H rows of (history, x)
    g->q.parallel_for(sycl::range<1>((size_t) (H * C)), [=](sycl::id<1> id) {
        const int64_t i = id[0], j = i / C, c = i % C;
        hist2[i] = j + T < H ? hist[(j + T) * C + c] : x[(j + T - H) * C + c];
    });
    g->q.memcpy(hist, hist2, (size_t) (H * C) * sizeof(float));
    return 0;
    NS_CATCH
}

int ns_q4_ple_add(ns_gpu* g, float* hid, const float* gated, const float* conv, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { hid[id[0]] += gated[id[0]] + conv[id[0]]; });
    return 0;
    NS_CATCH
}

// ---- the QSA indexer


int ns_q4_idx_pool(ns_gpu* g, const float* kraw, const float* ring, const float* kw, void* pooled, int64_t T, int64_t p0, int64_t D, float eps, int64_t n_rot, float theta) {
    NS_TRY
    const int64_t b0 = p0 / 4, b1 = (p0 + T) / 4 - 1;   // blocks completed by these cells: [b0, b1]
    if (b1 < b0) return 0;
    if (D > 256) return ns_fail("ns_q4_idx_pool: key dim at most 256");
    half* out = static_cast<half*>(pooled);
    const int64_t nb = b1 - b0 + 1;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> xs(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>((size_t) nb * 128, 128), [=](sycl::nd_item<1> it) {
            const int64_t b = b0 + (int64_t) it.get_group(0);
            const int lid = it.get_local_id(0);
            float m[2];
            float ss = 0.0f;
            for (int u = 0; u < 2; ++u) {
                const int64_t i = lid + 128 * u;
                m[u] = 0.0f;
                if (i < D) {
                    for (int c = 0; c < 4; ++c) {
                        const int64_t cell = 4 * b + c;
                        m[u] += cell >= p0 ? kraw[(cell - p0) * D + i] : ring[(cell & 3) * D + i];
                    }
                    m[u] *= 0.25f;
                    ss += m[u] * m[u];
                }
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float sc = 1.0f / sycl::sqrt(ss / (float) D + eps);
            for (int u = 0; u < 2; ++u) {
                const int64_t i = lid + 128 * u;
                if (i < D) xs[i] = m[u] * sc * kw[i];
            }
            sycl::group_barrier(it.get_group());
            const int64_t half_rot = n_rot / 2;
            for (int u = 0; u < 2; ++u) {
                const int64_t i = lid + 128 * u;
                if (i >= D) continue;
                float v = xs[i];
                if (i < half_rot) {
                    float c, s;
                    rope_pair((float) (4 * b), i, n_rot, theta, c, s);
                    v = xs[i] * c - xs[i + half_rot] * s;
                } else if (i < n_rot) {
                    float c, s;
                    rope_pair((float) (4 * b), i - half_rot, n_rot, theta, c, s);
                    v = xs[i] * c + xs[i - half_rot] * s;
                }
                out[b * D + i] = (half) v;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_q4_idx_pool_rows(ns_gpu* g, const float* kraw, const float* ring, const float* kw, void* pooled, int64_t T, int64_t p0, int64_t D, float eps, int64_t n_rot, float theta,
                        const int32_t* ppos, int64_t s0, int64_t s1, int64_t s2) {
    NS_TRY
    const int64_t b0 = p0 / 4, b1 = (p0 + T) / 4 - 1;   // blocks completed by these cells: [b0, b1]
    if (b1 < b0) return 0;
    if (s0 + s1 + s2 <= 0) return ns_fail("ns_q4_idx_pool_rows: sections");
    if (D > 256) return ns_fail("ns_q4_idx_pool_rows: key dim at most 256");
    half* out = static_cast<half*>(pooled);
    const int64_t nb = b1 - b0 + 1;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> xs(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>((size_t) nb * 128, 128), [=](sycl::nd_item<1> it) {
            const int64_t b = b0 + (int64_t) it.get_group(0);
            const int lid = it.get_local_id(0);
            float m[2];
            float ss = 0.0f;
            for (int u = 0; u < 2; ++u) {
                const int64_t i = lid + 128 * u;
                m[u] = 0.0f;
                if (i < D) {
                    for (int c = 0; c < 4; ++c) {
                        const int64_t cell = 4 * b + c;
                        m[u] += cell >= p0 ? kraw[(cell - p0) * D + i] : ring[(cell & 3) * D + i];
                    }
                    m[u] *= 0.25f;
                    ss += m[u] * m[u];
                }
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float sc = 1.0f / sycl::sqrt(ss / (float) D + eps);
            for (int u = 0; u < 2; ++u) {
                const int64_t i = lid + 128 * u;
                if (i < D) xs[i] = m[u] * sc * kw[i];
            }
            sycl::group_barrier(it.get_group());
            const int64_t half_rot = n_rot / 2, sect = s0 + s1 + s2;
            // block b's rotary positions (t, h, w: its first cell's), pair k turning by one of them as the interleaved sections choose
            const int32_t* bp = ppos + (b - b0) * 3;
            auto at = [&](int64_t k) {
                const int64_t sec = k % sect;
                const int c = (sec % 3 == 1 && sec < 3 * s1) ? 1 : (sec % 3 == 2 && sec < 3 * s2) ? 2 : 0;
                return (float) bp[c];
            };
            for (int u = 0; u < 2; ++u) {
                const int64_t i = lid + 128 * u;
                if (i >= D) continue;
                float v = xs[i];
                if (i < half_rot) {
                    float c, s;
                    rope_pair(at(i), i, n_rot, theta, c, s);
                    v = xs[i] * c - xs[i + half_rot] * s;
                } else if (i < n_rot) {
                    float c, s;
                    rope_pair(at(i - half_rot), i - half_rot, n_rot, theta, c, s);
                    v = xs[i] * c + xs[i - half_rot] * s;
                }
                out[b * D + i] = (half) v;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_q4_idx_ring(ns_gpu* g, const float* kraw, float* ring, int64_t T, int64_t p0, int64_t D) {
    NS_TRY
    const int64_t first = sycl::max<int64_t>(p0, (p0 + T) / 4 * 4);
    const int64_t n = p0 + T - first;
    if (n <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (n * D)), [=](sycl::id<1> id) {
        const int64_t i = id[0], c = first + i / D, d = i % D;
        ring[(c & 3) * D + d] = kraw[(c - p0) * D + d];
    });
    return 0;
    NS_CATCH
}

int ns_q4_idx_score(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, int64_t H, int64_t D, float scale) {
    NS_TRY
    if (T <= 0 || n <= 0) return 0;
    if (H > 8) return ns_fail("ns_q4_idx_score: at most 8 heads");
    const half* pk = static_cast<const half*>(pooled);
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) n), [=](sycl::id<2> id) {
        const int64_t t = id[0], j = id[1];
        const int64_t nv = (p0 + t + 1) / 4;
        float s = NEG_INF;
        if (j < nv) {
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const half* kr = pk + j * D;
            for (int64_t i = 0; i < D; ++i) {
                const float kv = (float) kr[i];
                for (int h = 0; h < H; ++h) acc[h] += qi[(t * H + h) * D + i] * kv;
            }
            s = 0.0f;
            for (int h = 0; h < H; ++h) s += acc[h] > 0.0f ? acc[h] : 0.0f;
            s *= scale;
        }
        score[t * ld + j] = s;
    });
    return 0;
    NS_CATCH
}

// ---- attention over the cells the indexer picked (or every cell: the check)


int ns_q4_sattn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                int64_t cap, int64_t p0, float* out) {
    NS_TRY
    if (D != 256 || Hq != Hkv * GQ) return ns_fail("ns_q4_sattn: head dim 256, 8 query heads a key head");
    if (T <= 0) return 0;
    sattn<false>(g->q, q, qs, static_cast<const half*>(kc), static_cast<const half*>(vc), sel, K, T, Hkv, cap, p0, out);
    return 0;
    NS_CATCH
}

int ns_q4_dattn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, int64_t p0, float* out) {
    NS_TRY
    if (D != 256 || Hq != Hkv * GQ) return ns_fail("ns_q4_dattn: head dim 256, 8 query heads a key head");
    if (T <= 0) return 0;
    sattn<true>(g->q, q, qs, static_cast<const half*>(kc), static_cast<const half*>(vc), nullptr, 0, T, Hkv, cap, p0, out);
    return 0;
    NS_CATCH
}

}  // extern "C"
