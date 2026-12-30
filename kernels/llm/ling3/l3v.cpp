// l3v.cpp: the ling3 engine's kernels for pictures (l3v.h): the MLA's and the indexer's rotations at M-RoPE positions.
// The same arithmetic as the text kernels they stand beside (ns_ds2_rope / ns_ds2_kv_store without YaRN, and
// ns_llm_ling3_pool_keys): the angle by repeated products, the same expressions in the same order, so a row whose three
// positions are equal comes out bit for bit as theirs.
#include "ns.h"
#include "ns_internal.hpp"
#include "l3v.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

namespace {

// the position pair i turns by: h (even) and w (odd) below sec_hw, t from there (pos: a row's [t, h, w])
inline int32_t l3v_pos(const int32_t* pos, int64_t i, int64_t sec_hw) {
    return pos[i < sec_hw ? (i % 2 == 0 ? 1 : 2) : 0];
}

// cos and sin of pair i at position p (ns_ds2_rope's rope cache without YaRN: freq_scale 1, mscale 1)
inline void l3v_cs(float p, int64_t i, int64_t n_dims, float freq_base, float& c, float& s) {
    const float theta_scale = sycl::pow(freq_base, -2.0f / (float) n_dims);
    float theta = p;
    for (int64_t k = 0; k < i; ++k) theta *= theta_scale;
    c = sycl::cos(theta);
    s = sycl::sin(theta);
}

}  // namespace

extern "C" {

int ns_llm_ling3_rope3(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t row, int64_t head, int64_t off, int64_t n_dims, const int32_t* pos,
                       int64_t sec_hw, float freq_base, float* out, int64_t out_row, int64_t out_head) {
    NS_TRY
    if (n_dims % 2 != 0) return ns_fail("ns_llm_ling3_rope3: an even rotated width");
    if (T <= 0 || H <= 0) return 0;
    const int64_t pairs = n_dims / 2;
    g->q.parallel_for(sycl::range<3>(T, H, pairs), [=](sycl::id<3> id) {
        const int64_t t = id[0], h = id[1], i = id[2];
        const int i0 = (int) (2 * i);
        float c, s;
        l3v_cs((float) l3v_pos(pos + 3 * t, i, sec_hw), i, n_dims, freq_base, c, s);
        float* v = x + t * row + h * head + off + i0;
        const float x0 = v[0], x1 = v[1];
        const float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
        v[0] = y0;
        v[1] = y1;
        if (out) {
            float* o = out + t * out_row + h * out_head + i0;
            o[0] = y0;
            o[1] = y1;
        }
    });
    return 0;
    NS_CATCH
}

int ns_llm_ling3_kv_store3(ns_gpu* g, const float* kv, const float* w, float eps, uint16_t* cache, int64_t T, int64_t L, int64_t R, int64_t pos0,
                           const int32_t* pos, int64_t sec_hw, float freq_base) {
    NS_TRY
    if (R % 2 != 0) return ns_fail("ns_llm_ling3_kv_store3: an even rotated width");
    if (T <= 0) return 0;
    constexpr int WG = 256;
    sycl::half* c16 = reinterpret_cast<sycl::half*>(cache);
    g->q.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
        const int64_t t = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const float* xr = kv + t * (L + R);
        float ss = 0.f;
        for (int64_t i = lid; i < L; i += WG) ss += xr[i] * xr[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float inv = 1.f / sycl::sqrt(ss / (float) L + eps);
        sycl::half* o = c16 + (pos0 + t) * (L + R);
        for (int64_t i = lid; i < L; i += WG) o[i] = (sycl::half) (xr[i] * inv * w[i]);
        for (int64_t i = lid; i < R / 2; i += WG) {
            const int i0 = (int) (2 * i);
            float c, s;
            l3v_cs((float) l3v_pos(pos + 3 * t, i, sec_hw), i, R, freq_base, c, s);
            const float x0 = xr[L + i0], x1 = xr[L + i0 + 1];
            o[L + i0] = (sycl::half) (x0 * c - x1 * s);
            o[L + i0 + 1] = (sycl::half) (x0 * s + x1 * c);
        }
    });
    return 0;
    NS_CATCH
}

int ns_llm_ling3_pool_keys3(ns_gpu* g, float* pooled, const float* w, const float* b, int64_t j0, int64_t n, int64_t D, int64_t n_rot, float eps,
                            float freq_base, const int32_t* ppos, int64_t sec_hw) {
    NS_TRY
    if (n <= 0) return 0;
    if (D > 1024 || n_rot > D || n_rot % 2 != 0) return ns_fail("ns_llm_ling3_pool_keys3: keys of at most 1024 values, an even rotated part within them");
    constexpr int WG = 128;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> y(sycl::range<1>((size_t) D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t jj = (int64_t) it.get_group(0), j = j0 + jj;
            const int lid = (int) it.get_local_id(0);
            float* x = pooled + j * D;
            float s = 0.f;
            for (int64_t c = lid; c < D; c += WG) s += x[c];
            const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) D;
            float v = 0.f;
            for (int64_t c = lid; c < D; c += WG) v += (x[c] - mean) * (x[c] - mean);
            const float var = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / (float) D;
            const float inv = 1.f / sycl::sqrt(var + eps);
            for (int64_t c = lid; c < D; c += WG) y[c] = (x[c] - mean) * inv * w[c] + b[c];
            sycl::group_barrier(it.get_group());
            const float theta_scale = sycl::pow(freq_base, -2.0f / (float) n_rot);
            for (int64_t c = lid; c < D; c += WG) {
                if (c < n_rot) {
                    const int64_t i = c / 2;
                    float theta = (float) l3v_pos(ppos + 3 * jj, i, sec_hw);
                    for (int64_t k = 0; k < i; ++k) theta *= theta_scale;
                    const float cs = sycl::cos(theta), sn = sycl::sin(theta);
                    const float x0 = y[2 * i], x1 = y[2 * i + 1];
                    x[c] = c % 2 == 0 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
                } else {
                    x[c] = y[c];
                }
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
