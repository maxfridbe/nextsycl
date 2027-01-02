// rm3.cpp: the RMBG-3.0 engine's own kernels (rm3.h). The transformer's residual steps are one pass each: a work-group
// takes a row, keeps it in registers, reads the product and x once, writes x and the next norm's half row once.
#include "ns.h"
#include "ns_internal.hpp"
#include "rm3.h"

#include <sycl/sycl.hpp>
#include <cmath>

namespace {
using half = sycl::half;
using f4 = sycl::vec<float, 4>;
using h4 = sycl::vec<half, 4>;
using h8 = sycl::vec<half, 8>;

constexpr int WG = 256;
constexpr int K = 4;     // a lane's float4 chunks of a row: rows of up to 4 x 4 x 256 = 4,096 values
constexpr int PER = 16;  // the same rows, a value at a time
constexpr int NB = 64;   // the blocks of pixels a group norm's statistics are split in

inline size_t sz(int64_t n) { return (size_t) (n > 0 ? n : 0); }
// one work-group a row; every work-item of it takes part in the reductions
inline sycl::nd_range<1> rows(int64_t M) { return sycl::nd_range<1>(sz(M) * WG, WG); }

inline float sq(const f4& v) { return v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]; }

inline h4 halves(const f4& y) {
    h4 o;
    for (int e = 0; e < 4; ++e) o[e] = (half) y[e];
    return o;
}

// out [C] half = v (a row, a lane's chunks of it) * inv * w * (1 + s)
inline void put_row(const f4* v, int l, int64_t chunks, float inv, const float* w, const float* s, half* out) {
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int64_t c = (int64_t) k * WG + l;
        if (c < chunks) {
            f4 y = v[k] * inv;
            if (w) y = y * *(const f4*) (w + 4 * c);
            if (s) y = y * (1.0f + *(const f4*) (s + 4 * c));
            *(h4*) (out + 4 * c) = halves(y);
        }
    }
}

inline bool row_ok(int64_t C) { return C % 4 == 0 && C <= 4 * K * WG; }
}  // namespace

extern "C" {

int ns_image_rm3_norm(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* w, float eps, const float* s_in, const float* s_out, int64_t r0,
                      int64_t r1, void* out, int64_t ld) {
    NS_TRY
    if (!row_ok(C)) return ns_fail("ns_image_rm3_norm: rows a multiple of 4, at most 4096 wide");
    half* o = (half*) out;
    const int64_t chunks = C / 4;
    if (M > 0) g->q.parallel_for(rows(M), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int l = (int) it.get_local_id(0);
        const float* xr = x + r * C;
        f4 v[K];
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int64_t c = (int64_t) k * WG + l;
            v[k] = c < chunks ? *(const f4*) (xr + 4 * c) : f4(0.0f);
            s += sq(v[k]);
        }
        const float inv = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C + eps);
        put_row(v, l, chunks, inv, w, r >= r0 && r < r1 ? s_in : s_out, o + r * ld);
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_residual(ns_gpu* g, const float* o, float* x, int64_t M, int64_t C, const float* wa, float eps_a, const float* g_in, const float* g_out,
                          int64_t r0, int64_t r1, const float* wb, float eps_b, const float* s_in, const float* s_out, void* out) {
    NS_TRY
    if (!row_ok(C)) return ns_fail("ns_image_rm3_residual: rows a multiple of 4, at most 4096 wide");
    half* hout = (half*) out;
    const int64_t chunks = C / 4;
    if (M > 0) g->q.parallel_for(rows(M), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int l = (int) it.get_local_id(0);
        const bool in = r >= r0 && r < r1;
        const float* ga = in ? g_in : g_out;
        float* xr = x + r * C;
        const float* orow = o + r * C;
        f4 v[K], p[K];
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int64_t c = (int64_t) k * WG + l;
            v[k] = c < chunks ? *(const f4*) (xr + 4 * c) : f4(0.0f);
            p[k] = c < chunks ? *(const f4*) (orow + 4 * c) : f4(0.0f);
            s += sq(p[k]);
        }
        float inv = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C + eps_a);
        s = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int64_t c = (int64_t) k * WG + l;
            if (c < chunks) {
                v[k] = v[k] + p[k] * inv * *(const f4*) (wa + 4 * c) * *(const f4*) (ga + 4 * c);
                *(f4*) (xr + 4 * c) = v[k];
            }
            s += sq(v[k]);
        }
        if (hout) {
            inv = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C + eps_b);
            put_row(v, l, chunks, inv, wb, in ? s_in : s_out, hout + r * C);
        }
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_qk_rope(ns_gpu* g, void* qkv, int64_t M, int64_t H, int64_t D, int64_t stride, int64_t kcol, const float* wq, const float* wk, float eps,
                         const float* cs) {
    NS_TRY
    if (M <= 0) return 0;
    if (D != 128 || stride % 8 != 0 || kcol % 8 != 0) return ns_fail("ns_image_rm3_qk_rope: heads of 128, the row stride and k's column multiples of 8");
    half* p = (half*) qkv;
    // a sub-group of 16 a head: lane l owns the pairs 4 l .. 4 l + 3 (features 4 l.. and 64 + 4 l..), 8-byte loads
    constexpr int WGS = 4 * 16;
    const int64_t heads = 2 * H;  // q's, then k's
    const int64_t total = M * heads;
    const int64_t groups = (total + 3) / 4;
    g->q.parallel_for(sycl::nd_range<1>(sz(groups * WGS), WGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        const int64_t u = it.get_group(0) * 4 + sg.get_group_id()[0];
        const int l = (int) sg.get_local_id()[0];
        if (u >= total) return;  // the same for every lane of the sub-group
        const int64_t t = u / heads, h = u % heads;
        const bool isk = h >= H;
        half* hp = p + t * stride + (isk ? kcol + (h - H) * D : h * D);
        const float* w = isk ? wk : wq;
        const h4 va = *(const h4*) (hp + 4 * l), vb = *(const h4*) (hp + 64 + 4 * l);
        float a[4], b[4], s = 0.0f;
        for (int e = 0; e < 4; ++e) {
            a[e] = (float) va[e];
            b[e] = (float) vb[e];
            s += a[e] * a[e] + b[e] * b[e];
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, s, sycl::plus<float>()) / (float) D + eps);
        const f4 wa = *(const f4*) (w + 4 * l), wb = *(const f4*) (w + 64 + 4 * l);
        const f4 c0 = *(const f4*) (cs + t * D + 8 * l), c1 = *(const f4*) (cs + t * D + 8 * l + 4);
        const float co[4] = {c0[0], c0[2], c1[0], c1[2]}, si[4] = {c0[1], c0[3], c1[1], c1[3]};
        h4 oa, ob;
        for (int e = 0; e < 4; ++e) {
            const float xx = a[e] * inv * wa[e], y = b[e] * inv * wb[e];
            oa[e] = (half) (xx * co[e] - y * si[e]);
            ob[e] = (half) (y * co[e] + xx * si[e]);
        }
        *(h4*) (hp + 4 * l) = oa;
        *(h4*) (hp + 64 + 4 * l) = ob;
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_swiglu(ns_gpu* g, const void* x, int64_t M, int64_t C, float s, void* out) {
    NS_TRY
    if (M <= 0 || C <= 0) return 0;
    if (C % 8 != 0) return ns_fail("ns_image_rm3_swiglu: C a multiple of 8");
    const half* xs = (const half*) x;
    half* o = (half*) out;
    const int64_t c8 = C / 8;
    g->q.parallel_for(sycl::range<1>(sz(M * c8)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i / c8, c = (i % c8) * 8;
        const h8 av = *(const h8*) (xs + r * 2 * C + c), bv = *(const h8*) (xs + r * 2 * C + C + c);
        h8 ov;
        for (int e = 0; e < 8; ++e) {
            const float a = (float) av[e], b = (float) bv[e];
            ov[e] = (half) (a / (1.0f + sycl::exp(-a)) * b * s);
        }
        *(h8*) (o + r * C + c) = ov;
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_ln_mod(ns_gpu* g, const float* x, int64_t M, int64_t C, float eps, const float* scale, float* out) {
    NS_TRY
    if (C > (int64_t) WG * PER) return ns_fail("ns_image_rm3_ln_mod: rows at most 4096 wide");
    if (M > 0) g->q.parallel_for(rows(M), [=](sycl::nd_item<1> it) {
        const size_t r = it.get_group(0);
        const int l = (int) it.get_local_id(0);
        float v[PER];
        float s = 0.0f;
        for (int j = 0; j < PER; ++j) {
            const int64_t i = (int64_t) j * WG + l;
            v[j] = i < C ? x[r * C + i] : 0.0f;
            s += v[j];
        }
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C;
        float s2 = 0.0f;
        for (int j = 0; j < PER; ++j) {
            const float d = (int64_t) j * WG + l < C ? v[j] - mean : 0.0f;
            s2 += d * d;
        }
        const float inv = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), s2, sycl::plus<float>()) / (float) C + eps);
        for (int j = 0; j < PER; ++j) {
            const int64_t i = (int64_t) j * WG + l;
            if (i < C) out[r * C + i] = (v[j] - mean) * inv * (1.0f + scale[i]);
        }
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_mods(ns_gpu* g, const float* emb, int64_t T, int64_t E, const float* w, const float* b, int64_t C, float* out) {
    NS_TRY
    const int64_t N = 4 * C;
    if (T > 0) g->q.parallel_for(sycl::range<2>(sz(T), sz(N)), [=](sycl::id<2> id) {
        const int64_t t = id[0], n = id[1];
        float s = 0.0f;
        for (int64_t i = 0; i < E; ++i) s += emb[t * E + i] * w[n * E + i];
        s += b[n];
        out[t * N + n] = (n / C) % 2 == 1 ? sycl::tanh(s) : s;
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_axpy(ns_gpu* g, float* x, const float* y, int64_t n, float a) {
    NS_TRY
    if (n > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> i) { x[i] += a * y[i]; });
    return 0;
    NS_CATCH
}

int ns_image_rm3_to_half(ns_gpu* g, const float* x, void* out, int64_t n) {
    NS_TRY
    half* o = (half*) out;
    if (n > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> i) { o[i] = (half) x[i]; });
    return 0;
    NS_CATCH
}

int ns_image_rm3_to_float(ns_gpu* g, const void* x, float* out, int64_t n) {
    NS_TRY
    const half* p = (const half*) x;
    if (n > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> i) { out[i] = (float) p[i]; });
    return 0;
    NS_CATCH
}

int64_t ns_image_rm3_group_norm_scratch(int64_t groups) { return groups * (NB + 2); }

int ns_image_rm3_group_norm(ns_gpu* g, const void* x, int64_t px, int64_t C, int64_t groups, float eps, const float* gamma, const float* beta, int silu,
                            void* out, float* scratch) {
    NS_TRY
    if (px <= 0) return 0;
    if (groups <= 0 || C % groups != 0) return ns_fail("ns_image_rm3_group_norm: C a multiple of the groups");
    const half* xs = (const half*) x;
    half* o = (half*) out;
    const int64_t cg = C / groups;
    float* part = scratch;                // [groups][NB]
    float* stat = scratch + groups * NB;  // [groups][2]: mean, then 1 / std
    const float n = (float) (px * cg);
    // pass 1: the partial sums, then the means; pass 2: the squared deviations', then 1 / std
    for (int pass = 0; pass < 2; ++pass) {
        g->q.parallel_for(rows(groups * NB), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0) / NB, b = it.get_group(0) % NB, l = it.get_local_id(0);
            const int64_t p0 = px * b / NB, p1 = px * (b + 1) / NB;
            const float mean = pass == 0 ? 0.0f : stat[gi * 2];
            float s = 0.0f;
            for (int64_t i = l; i < (p1 - p0) * cg; i += WG) {
                const float v = (float) xs[(p0 + i / cg) * C + gi * cg + i % cg] - mean;
                s += pass == 0 ? v : v * v;
            }
            s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
            if (l == 0) part[gi * NB + b] = s;
        });
        g->q.parallel_for(sycl::range<1>(sz(groups)), [=](sycl::id<1> id) {
            const int64_t gi = id[0];
            float s = 0.0f;
            for (int b = 0; b < NB; ++b) s += part[gi * NB + b];
            if (pass == 0) stat[gi * 2] = s / n;
            else stat[gi * 2 + 1] = 1.0f / sycl::sqrt(s / n + eps);
        });
    }
    g->q.parallel_for(sycl::range<1>(sz(px * C)), [=](sycl::id<1> id) {
        const int64_t i = id[0], c = i % C, gi = c / cg;
        float v = ((float) xs[i] - stat[gi * 2]) * stat[gi * 2 + 1] * gamma[c] + beta[c];
        if (silu) v = v / (1.0f + sycl::exp(-v));
        o[i] = (half) v;
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_softmax_rows(ns_gpu* g, const float* x, int64_t M, int64_t N, float scale, void* out) {
    NS_TRY
    half* o = (half*) out;
    if (M > 0) g->q.parallel_for(rows(M), [=](sycl::nd_item<1> it) {
        const size_t r = it.get_group(0);
        const int64_t l = (int64_t) it.get_local_id(0);
        const float* row = x + r * N;
        float m = -INFINITY;
        for (int64_t i = l; i < N; i += WG) m = sycl::fmax(m, row[i] * scale);
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float s = 0.0f;
        for (int64_t i = l; i < N; i += WG) s += sycl::exp(row[i] * scale - m);
        const float inv = 1.0f / sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        for (int64_t i = l; i < N; i += WG) o[r * N + i] = (half) (sycl::exp(row[i] * scale - m) * inv);
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_up2(ns_gpu* g, const void* x, int64_t H, int64_t W, int64_t C, void* out) {
    NS_TRY
    const half* s = (const half*) x;
    half* o = (half*) out;
    const int64_t n = 4 * H * W * C;
    if (n > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t c = i % C, xx = (i / C) % (2 * W), y = i / (C * 2 * W);
        o[i] = s[((y / 2) * W + xx / 2) * C + c];
    });
    return 0;
    NS_CATCH
}

int ns_image_rm3_pad_br(ns_gpu* g, const void* x, int64_t H, int64_t W, int64_t C, void* out) {
    NS_TRY
    const half* s = (const half*) x;
    half* o = (half*) out;
    const int64_t n = (H + 1) * (W + 1) * C;
    if (H * W * C > 0) g->q.parallel_for(sycl::range<1>(sz(n)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t c = i % C, xx = (i / C) % (W + 1), y = i / (C * (W + 1));
        o[i] = y < H && xx < W ? s[(y * W + xx) * C + c] : (half) 0.0f;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
