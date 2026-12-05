// gdec.cpp: the qwen4 silo's position-free decode kernels (q4s.h) - for a decode pass recorded once as a SYCL graph and
// replayed at every position, the kernels that took the position by value read it from device memory instead: the
// cache store (and its tier), the indexer's pool and ring updates and its scores. Copies of the engine's kernels
// (kernels/llm/qwen4/q4.cpp: ns_q4_idx_pool, ns_q4_idx_ring, ns_q4_idx_score) and the qwen35 engine's cache store
// (ns_q35_kv_store), the same arithmetic: a replayed pass gives the eager pass's numbers bit for bit.
#include "ns.h"
#include "ns_internal.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>
#include <limits>

namespace q4s_g {
using half = sycl::half;
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

// ggml's rotate-half rotary cache, as q4.cpp's
inline void rope_pair(float pos, int64_t i, int64_t n_rot, float theta_base, float& c, float& s) {
    const float scale = sycl::pow(theta_base, -2.0f / (float) n_rot);
    float th = pos;
    for (int64_t k = 0; k < i; ++k) th *= scale;
    c = sycl::cos(th);
    s = sycl::sin(th);
}
}  // namespace q4s_g

extern "C" {

int ns_q4s_kv_store_pos(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, const int64_t* pos, void* kd,
                        void* vd, int64_t ndev, void* kh, void* vh, int64_t hcap) {
    NS_TRY
    using namespace q4s_g;
    if (T <= 0) return 0;
    half *k0 = (half*) kd, *v0 = (half*) vd, *k1 = (half*) kh, *v1 = (half*) vh;
    g->q.parallel_for(sycl::range<1>((size_t) (T * Hkv * D)), [=](sycl::id<1> id) {
        const int64_t i = id[0], d = i % D, h = (i / D) % Hkv, t = i / (D * Hkv);
        const int64_t c = pos[0] + t;
        if (c < ndev) {
            const int64_t at = (h * ndev + c) * D + d;
            k0[at] = (half) k[t * ks + h * D + d];
            v0[at] = (half) v[t * vs + h * D + d];
        } else if (c < ndev + hcap) {
            const int64_t at = (h * hcap + c - ndev) * D + d;
            k1[at] = (half) k[t * ks + h * D + d];
            v1[at] = (half) v[t * vs + h * D + d];
        }
    });
    return 0;
    NS_CATCH
}

int ns_q4s_idx_pool_pos(ns_gpu* g, const float* kraw, const float* ring, const float* kw, void* pooled, int64_t T, const int64_t* pos, int64_t D, float eps,
                        int64_t n_rot, float theta) {
    NS_TRY
    using namespace q4s_g;
    if (T <= 0) return 0;
    if (D > 256) return ns_fail("ns_q4s_idx_pool_pos: key dim at most 256");
    half* out = static_cast<half*>(pooled);
    const int64_t most = T / 4 + 1;   // blocks a pass of T cells can complete at most
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> xs(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>((size_t) most * 128, 128), [=](sycl::nd_item<1> it) {
            const int64_t p0 = pos[0];
            const int64_t b0 = p0 / 4, b1 = (p0 + T) / 4 - 1;   // blocks completed by these cells: [b0, b1]
            const int64_t b = b0 + (int64_t) it.get_group(0);
            if (b > b1) return;   // (the whole work-group)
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

int ns_q4s_idx_ring_pos(ns_gpu* g, const float* kraw, float* ring, int64_t T, const int64_t* pos, int64_t D) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * D)), [=](sycl::id<1> id) {
        const int64_t p0 = pos[0];
        const int64_t first = sycl::max<int64_t>(p0, (p0 + T) / 4 * 4);
        const int64_t i = id[0], c = p0 + i / D, d = i % D;
        if (c < first) return;
        ring[(c & 3) * D + d] = kraw[(c - p0) * D + d];
    });
    return 0;
    NS_CATCH
}

int ns_q4s_idx_score_pos(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, const int64_t* pos, int64_t H, int64_t D,
                         float scale) {
    NS_TRY
    using namespace q4s_g;
    if (T <= 0 || n <= 0) return 0;
    if (H > 8) return ns_fail("ns_q4s_idx_score_pos: at most 8 heads");
    const half* pk = static_cast<const half*>(pooled);
    g->q.parallel_for(sycl::range<2>((size_t) T, (size_t) n), [=](sycl::id<2> id) {
        const int64_t t = id[0], j = id[1];
        const int64_t nv = (pos[0] + t + 1) / 4;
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

int ns_q4s_cat_streams(ns_gpu* g, const float* e, const float* h, float* x, int64_t T, int64_t S, int64_t N) {
    NS_TRY
    if (T <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (T * S * 2 * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0], c = i % (2 * N), ts = i / (2 * N), t = ts / S;
        x[i] = c < N ? e[t * N + c] : h[ts * N + c - N];
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
