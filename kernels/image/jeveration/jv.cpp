// jv.cpp: the Jeveration engine's own kernels (jv.h) - what the shared diffusion kernels (nsd) do not have: CLIP's
// QuickGELU, TA-TiTok's pixel end, and Qwen3.5's gated DeltaNet and gated full attention for the backbone (copies of
// the qwen35 / glm5next engines' kernels: ns_q35_*, ns_conv_silu, ns_l2_norm, ns_kda_scan - the image library does not
// carry the llm ones, and a copy keeps this model's tuning apart). Plain and exact first: float32 activations, the
// reference's order of arithmetic; the optimisation pass tunes them in a silo.
#include "ns.h"
#include "ns_internal.hpp"
#include "jv.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

namespace {
constexpr int SG = 16;
constexpr int WG = 256;

inline size_t sz(int64_t n) { return (size_t) (n > 0 ? n : 0); }

inline uint16_t bf16_of(float f) {
    uint32_t b = sycl::bit_cast<uint32_t>(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((b >> 16) | 0x40);   // NaN stays one
    b += 0x7fffu + ((b >> 16) & 1u);
    return (uint16_t) (b >> 16);
}

// NC value columns of one head a sub-group (glm.cpp's kda_scan): they share the step's key, decay and query loads
template <int NC>
void scan(sycl::queue& q, const float* qv, const float* kv, const float* vv, const float* eg, const float* beta, float* S, float* o, int64_t T, int64_t H) {
    constexpr int SGS = 16, KPL = 128 / SGS, WGS = 8;   // lanes a column, keys a lane, sub-groups a work-group
    const int64_t groups = H * 128 / NC;
    q.parallel_for(sycl::nd_range<1>((groups + WGS - 1) / WGS * WGS * SGS, WGS * SGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGS)]] {
        const auto sg = it.get_sub_group();
        const int64_t c0 = it.get_global_id(0) / SGS * NC;   // the first column: head hd, values j0..j0 + NC
        if (c0 >= H * 128) return;
        const int64_t hd = c0 / 128;
        const int j0 = (int) (c0 % 128), lane = (int) sg.get_local_id()[0], i0 = lane * KPL;
        float* Sh = S + hd * 128 * 128;
        float col[NC][KPL];
#pragma unroll
        for (int n = 0; n < NC; ++n)
#pragma unroll
            for (int i = 0; i < KPL; ++i) col[n][i] = Sh[(i0 + i) * 128 + j0 + n];
        const float scale = 1.f / sycl::sqrt(128.f);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t base = (t * H + hd) * 128;
            const sycl::vec<float, KPL> kq = *reinterpret_cast<const sycl::vec<float, KPL>*>(kv + base + i0);
            const sycl::vec<float, KPL> gq = *reinterpret_cast<const sycl::vec<float, KPL>*>(eg + base + i0);
            const sycl::vec<float, KPL> qq = *reinterpret_cast<const sycl::vec<float, KPL>*>(qv + base + i0);
            const float bt = beta[t * H + hd];
            float dot[NC], out[NC];
#pragma unroll
            for (int n = 0; n < NC; ++n) {
                dot[n] = 0.f;
#pragma unroll
                for (int i = 0; i < KPL; ++i) { col[n][i] *= gq[i]; dot[n] += col[n][i] * kq[i]; }
            }
#pragma unroll
            for (int n = 0; n < NC; ++n) dot[n] = sycl::reduce_over_group(sg, dot[n], sycl::plus<float>());
#pragma unroll
            for (int n = 0; n < NC; ++n) {
                const float delta = (vv[base + j0 + n] - dot[n]) * bt;
                out[n] = 0.f;
#pragma unroll
                for (int i = 0; i < KPL; ++i) { col[n][i] += kq[i] * delta; out[n] += col[n][i] * qq[i]; }
            }
#pragma unroll
            for (int n = 0; n < NC; ++n) out[n] = sycl::reduce_over_group(sg, out[n], sycl::plus<float>());
            if (lane < NC) {
                float mine = out[0];
#pragma unroll
                for (int n = 1; n < NC; ++n) mine = lane == n ? out[n] : mine;
                o[base + j0 + lane] = mine * scale;
            }
        }
#pragma unroll
        for (int n = 0; n < NC; ++n)
#pragma unroll
            for (int i = 0; i < KPL; ++i) Sh[(i0 + i) * 128 + j0 + n] = col[n][i];
    });
}
}  // namespace

extern "C" {

int ns_image_jv_quick_gelu(ns_gpu* g, float* x, int64_t n) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> id) {
        const float v = x[id[0]];
        x[id[0]] = v / (1.0f + sycl::exp(-1.702f * v));
    });
    return 0;
    NS_CATCH
}

// one work-item an output pixel: its three channels from the 3 x 3 x 3 window of the unfolded picture
int ns_image_jv_unpatch_conv(ns_gpu* g, const float* lin, int64_t G, int64_t P, const float* w, const float* b, uint8_t* out, float* rgbf) {
    NS_TRY
    if (G <= 0 || P <= 0) return ns_fail("ns_image_jv_unpatch_conv: an empty picture");
    const int64_t S = G * P;
    g->q.parallel_for(sycl::range<1>(sz(S * S)), [=](sycl::id<1> id) {
        const int64_t i = id[0], y = i / S, x = i % S;
        float acc[3] = {b[0], b[1], b[2]};
        for (int ky = 0; ky < 3; ++ky) {
            const int64_t yy = y + ky - 1;
            if (yy < 0 || yy >= S) continue;
            for (int kx = 0; kx < 3; ++kx) {
                const int64_t xx = x + kx - 1;
                if (xx < 0 || xx >= S) continue;
                const float* px = lin + ((yy / P) * G + xx / P) * (P * P * 3) + ((yy % P) * P + xx % P) * 3;
                for (int ci = 0; ci < 3; ++ci) {
                    const float v = px[ci];
                    for (int co = 0; co < 3; ++co) acc[co] += w[((co * 3 + ci) * 3 + ky) * 3 + kx] * v;
                }
            }
        }
        for (int co = 0; co < 3; ++co) {
            if (rgbf) rgbf[i * 3 + co] = acc[co];
            const float v = sycl::fmin(sycl::fmax(acc[co], 0.0f), 1.0f);
            out[i * 3 + co] = (uint8_t) sycl::rint(v * 255.0f);
        }
    });
    return 0;
    NS_CATCH
}

int ns_image_jv_to_bf16(ns_gpu* g, const float* x, void* out, int64_t n) {
    NS_TRY
    uint16_t* o = (uint16_t*) out;
    if (n > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> id) { o[id[0]] = bf16_of(x[id[0]]); });
    return 0;
    NS_CATCH
}

int ns_image_jv_add(ns_gpu* g, float* x, const float* y, int64_t n) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> id) { x[id[0]] += y[id[0]]; });
    return 0;
    NS_CATCH
}

int ns_image_jv_swiglu(ns_gpu* g, const float* gate, const float* up, float* a, void* ab, int64_t n) {
    NS_TRY
    uint16_t* o = (uint16_t*) ab;
    if (n > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> id) {
        const float x = gate[id[0]];
        const float v = x / (1.0f + sycl::exp(-x)) * up[id[0]];
        a[id[0]] = v;
        o[id[0]] = bf16_of(v);
    });
    return 0;
    NS_CATCH
}

int ns_image_jv_qk_norm_rope(ns_gpu* g, const float* src, int64_t ss, int64_t hs, float* dst, int64_t ds, int64_t T, int64_t H, int64_t D,
                             const float* w, float eps, int64_t n_rot, float theta, int64_t p0) {
    NS_TRY
    if (T <= 0) return 0;
    if (D % SG != 0 || n_rot > D || n_rot % 2) return ns_fail("ns_image_jv_qk_norm_rope: D a multiple of 16, n_rot even and at most D");
    const int64_t half_rot = n_rot / 2;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>(sz(T * H) * SG), sycl::range<1>(SG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int l = (int) sg.get_local_linear_id();
        const int64_t th = it.get_group(0), t = th / H, h = th % H;
        const float* x = src + t * ss + h * hs;
        float* y = dst + t * ds + h * D;
        float s = 0.0f;
        for (int64_t i = l; i < D; i += SG) s += x[i] * x[i];
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, s, sycl::plus<float>()) / (float) D + eps);
        const float pos = (float) (p0 + t);
        for (int64_t i = l; i < D; i += SG) {
            const float v = x[i] * inv * w[i];
            if (i < n_rot) {
                // rotate-half over the first n_rot: pair (i, i + n_rot / 2)
                const int64_t k = i < half_rot ? i : i - half_rot;
                const float a = pos * sycl::pow(theta, -2.0f * (float) k / (float) n_rot);
                const float c = sycl::cos(a), sn = sycl::sin(a);
                const int64_t o = i < half_rot ? i + half_rot : i - half_rot;
                const float other = x[o] * inv * w[o];
                y[i] = i < half_rot ? v * c - other * sn : v * c + other * sn;
            } else {
                y[i] = v;
            }
        }
    });
    return 0;
    NS_CATCH
}

// A work-group a (row, head): the scores of its keys in local memory, the softmax, the weighted values
int ns_image_jv_attn(ns_gpu* g, const float* q, int64_t qs, const float* k, const float* v, int64_t kvs, int64_t T, int64_t prompt, int64_t Hq,
                     int64_t Hkv, int64_t D, float* out) {
    NS_TRY
    constexpr int LMAX = 1024;
    if (T <= 0) return 0;
    if (T > LMAX || D > WG || Hq % Hkv != 0) return ns_fail("ns_image_jv_attn: at most 1024 rows, heads of at most 256, query heads a multiple of the key heads");
    const int64_t grp = Hq / Hkv;
    const float scale = 1.0f / sycl::sqrt((float) D);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(LMAX), h);
        h.parallel_for(sycl::nd_range<1>(sz(T * Hq) * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t id = it.get_group(0), t = id / Hq, hd = id % Hq, kvh = hd / grp;
            const int lid = (int) it.get_local_id(0);
            const int64_t nk = t >= prompt ? T : t + 1;
            const float* qr = q + t * qs + hd * D;
            for (int64_t j = lid; j < nk; j += WG) {
                const float* kr = k + j * kvs + kvh * D;
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += qr[d] * kr[d];
                sc[j] = s * scale;
            }
            it.barrier(sycl::access::fence_space::local_space);
            float m = -INFINITY;
            for (int64_t j = lid; j < nk; j += WG) m = sycl::fmax(m, sc[j]);
            m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
            float sum = 0.0f;
            for (int64_t j = lid; j < nk; j += WG) {
                const float e = sycl::exp(sc[j] - m);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            it.barrier(sycl::access::fence_space::local_space);
            const float inv = 1.0f / sum;
            for (int d = lid; d < D; d += WG) {
                float acc = 0.0f;
                for (int64_t j = 0; j < nk; ++j) acc += sc[j] * v[j * kvs + kvh * D + d];
                out[(t * Hq + hd) * D + d] = acc * inv;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_image_jv_gate_mul(ns_gpu* g, float* out, const float* q_full, int64_t gs, int64_t T, int64_t H, int64_t D) {
    NS_TRY
    if (T > 0) g->q.parallel_for(sycl::range<1>(sz(T * H * D)), [=](sycl::id<1> id) {
        const int64_t i = id[0], d = i % D, h = (i / D) % H, t = i / (D * H);
        const float z = q_full[t * gs + h * 2 * D + D + d];
        out[i] *= 1.0f / (1.0f + sycl::exp(-z));
    });
    return 0;
    NS_CATCH
}

int ns_image_jv_gdn_gates(ns_gpu* g, const float* alpha, float* beta, const float* dt, const float* a, float* eg, int64_t T, int64_t H, int64_t d) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>(sz(T * H * d)), [=](sycl::id<1> id) {
        const int64_t i = id[0], h = (i / d) % H, t = i / (d * H);
        const float x = alpha[t * H + h] + dt[h];
        // ggml's softplus: x past 20 as it is
        const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
        eg[i] = sycl::exp(sp * a[h]);
    });
    g->q.parallel_for(sycl::range<1>(sz(T * H)), [=](sycl::id<1> i) { beta[i] = 1.0f / (1.0f + sycl::exp(-beta[i])); });
    return 0;
    NS_CATCH
}

int ns_image_jv_expand(ns_gpu* g, const float* src, int64_t ss, float* dst, int64_t T, int64_t Hk, int64_t Hv, int64_t d) {
    NS_TRY
    if (T > 0) g->q.parallel_for(sycl::range<1>(sz(T * Hv * d)), [=](sycl::id<1> id) {
        const int64_t i = id[0], c = i % d, h = (i / d) % Hv, t = i / (d * Hv);
        dst[i] = src[t * ss + (h % Hk) * d + c];
    });
    return 0;
    NS_CATCH
}

int ns_image_jv_gdn_out(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>(sz(T * H) * SG), sycl::range<1>(SG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int l = (int) sg.get_local_linear_id();
        const int64_t r = it.get_group(0), t = r / H, h = r % H;
        const float* x = o + r * d;
        float s = 0.0f;
        for (int64_t i = l; i < d; i += SG) s += x[i] * x[i];
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, s, sycl::plus<float>()) / (float) d + eps);
        for (int64_t i = l; i < d; i += SG) {
            const float zz = z[t * zs + h * d + i];
            y[r * d + i] = x[i] * inv * w[i] * (zz / (1.0f + sycl::exp(-zz)));
        }
    });
    return 0;
    NS_CATCH
}

int ns_image_jv_conv_silu(ns_gpu* g, const float* x, const float* w, float* out, int64_t T, int64_t D, int k) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<2>(sz(T), sz(D)), [=](sycl::id<2> id) {
        const int64_t t = id[0], c = id[1];
        float s = 0.f;
        for (int j = 0; j < k; ++j) {
            const int64_t src = t - (k - 1) + j;
            if (src >= 0) s += x[src * D + c] * w[c * k + j];
        }
        out[t * D + c] = s / (1.f + sycl::exp(-s));
    });
    return 0;
    NS_CATCH
}

int ns_image_jv_l2_norm(ns_gpu* g, float* x, int64_t rows, int64_t n, float eps) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(sz(rows) * 128, 128), [=](sycl::nd_item<1> it) {
        float* xr = x + it.get_group(0) * n;
        float s = 0.f;
        for (int64_t c = it.get_local_id(0); c < n; c += 128) s += xr[c] * xr[c];
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        const float inv = 1.f / sycl::sqrt(s + eps);
        for (int64_t c = it.get_local_id(0); c < n; c += 128) xr[c] *= inv;
    });
    return 0;
    NS_CATCH
}

int ns_image_jv_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* eg, const float* beta, float* S, float* o, int64_t T, int64_t H) {
    NS_TRY
    if (T <= 0) return 0;
    scan<4>(g->q, q, k, v, eg, beta, S, o, T, H);
    return 0;
    NS_CATCH
}

}  // extern "C"
