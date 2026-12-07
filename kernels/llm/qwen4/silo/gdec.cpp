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

// ---- the router (ns_q4_route's selection and weights, q4.cpp): a sub-group a row, not a work-item - the engine's kernel
// scans a row's 256 logits 8 times in one work-item (~0.25 ms a decode layer: ~10 ms of a ~31 ms step). The same picks
// (the largest untaken logit, the lower index on a tie) and the same weights (exp(l - max), summed in pick order): bit for
// bit the engine's
extern "C" int ns_q4s_route(ns_gpu* g, const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K) {
    NS_TRY
    using namespace q4s_g;
    constexpr int RSG = 32;
    if (T <= 0) return 0;
    if (E > 8 * RSG || E % RSG != 0 || K > 16) return ns_fail("ns_q4s_route: at most 256 experts (a multiple of 32), 16 used");
    g->q.parallel_for(sycl::nd_range<1>((size_t) T * RSG, RSG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(RSG)]] {
        auto sg = it.get_sub_group();
        const int64_t t = it.get_group(0);
        const int lane = (int) sg.get_local_linear_id();
        const float* l = logits + t * E;
        const int per = (int) (E / RSG);   // the lane's logits: expert lane + 32 j
        float v[8];
        float mx = NEG_INF;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = j < per ? l[lane + RSG * j] : NEG_INF;
            if (j < per) mx = sycl::fmax(mx, v[j]);
        }
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        uint32_t taken = 0;
        float mine = 0.0f, sum = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            // the lane's best untaken (j ascending is the expert ascending within a lane: the lower index on a tie)
            float bv = NEG_INF;
            int be = -1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j >= per || (taken & (1u << j))) continue;
                if (be < 0 || v[j] > bv) { bv = v[j]; be = lane + RSG * j; }
            }
            // over the sub-group: the largest value, then the lowest expert holding it
            const float gb = sycl::reduce_over_group(sg, be >= 0 ? bv : NEG_INF, sycl::maximum<float>());
            const int cand = (be >= 0 && bv == gb) ? be : (int) E;
            const int best = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
            if (best % RSG == lane) taken |= 1u << (best / RSG);
            if (lane == 0) ids[t * K + k] = (int32_t) best;
            const float pk = sycl::exp(gb - mx);
            sum += pk;
            if (lane == k) mine = pk;
        }
        if (lane < K) w[t * K + lane] = mine / sum;
    });
    return 0;
    NS_CATCH
}

// ---- the drafter's greedy token on the card (a draft read 1 MB of logits back for a host scan): the first index of the
// largest value, as the host's scan (`v > best` from index 0) picks it. One work-group of 1,024: each item the first
// maximum of its strided values, then a tree over the items keeping the larger value, the lower index on a tie. out[1]:
// the token's softmax probability over x (float bits; 1 / sum exp(x - max)) - the drafter's confidence, which decides
// whether a draft chain goes on (NS_Q4_MTP_GATE)
extern "C" int ns_q4s_argmax(ns_gpu* g, const float* x, int64_t n, int32_t* out) {
    NS_TRY
    constexpr int WG = 1024;
    if (n <= 0) return ns_fail("ns_q4s_argmax: an empty row");
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> bv(sycl::range<1>(WG), h);
        sycl::local_accessor<int32_t, 1> bi(sycl::range<1>(WG), h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
            const int l = (int) it.get_local_id(0);
            float m = 0.0f;
            int32_t mi = -1;
            for (int64_t i = l; i < n; i += WG) {
                const float v = x[i];
                if (mi < 0 || v > m) { m = v; mi = (int32_t) i; }
            }
            bv[l] = m;
            bi[l] = mi;
            for (int s = WG / 2; s > 0; s >>= 1) {
                sycl::group_barrier(it.get_group());
                if (l < s) {
                    const float v2 = bv[l + s];
                    const int32_t i2 = bi[l + s];
                    if (i2 >= 0 && (bi[l] < 0 || v2 > bv[l] || (v2 == bv[l] && i2 < bi[l]))) { bv[l] = v2; bi[l] = i2; }
                }
            }
            sycl::group_barrier(it.get_group());
            const float mx = bv[0];
            const int32_t best = bi[0];
            float s = 0.0f;
            for (int64_t i = l; i < n; i += WG) s += sycl::exp(x[i] - mx);
            s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
            if (l == 0) {
                out[0] = best;
                out[1] = sycl::bit_cast<int32_t>(1.0f / s);
            }
        });
    });
    return 0;
    NS_CATCH
}
