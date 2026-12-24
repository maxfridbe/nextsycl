// tree.cpp: the museglimmer silo's draft-tree kernels (silo.h "Draft trees"): a verify pass over a tree of drafted
// tokens instead of one line of them (the engine's tree.rs builds it from the DFlash2 selector's lattice and the echo
// index). A node sits at slot p0 + its index in the caches and at position p0 + its depth; the tree attention
// (attn.cpp / tq.cpp TREE) shows each node the context and its own ancestors; these kernels give the nodes their
// rotary positions by depth, move the accepted path's rows down to p0, p0 + 1, .. afterwards, and hand a row's 256
// likeliest tokens to the host (sampling-exact acceptance there).
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

namespace {
constexpr int SG = 16;
}  // namespace

extern "C" {

// mg.cpp's ns_mg_qk_norm_rope, copied (the same arithmetic, the same flags: a node's rotation is its one-row pass's bit
// for bit) with row t at position p0 + dep[t]
int ns_mg_tree_rope(ns_gpu* g, const float* x, int64_t xs, float* y, int64_t ys, int64_t T, int64_t H, int64_t D, const float* w, float eps, int rope,
                    float theta, int64_t p0, const int32_t* dep) {
    NS_TRY
    if (T <= 0) return 0;
    if (D % (2 * SG) != 0) return ns_fail("ns_mg_tree_rope: D a multiple of 32");
    if (!dep) return ns_fail("ns_mg_tree_rope: no depths");
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * H) * SG), sycl::range<1>(SG)),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int l = (int) sg.get_local_linear_id();
        const int64_t th = it.get_group(0), t = th / H, h = th % H;
        const float* xr = x + t * xs + h * D;
        float* yr = y + t * ys + h * D;
        float s = 0.0f;
        for (int64_t i = l; i < D; i += SG) s += xr[i] * xr[i];
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, s, sycl::plus<float>()) / (float) D + eps);
        const float pos = (float) (p0 + dep[t]);
        // a lane a pair at a time: (2i, 2i + 1) NORM, (i, i + D / 2) NEOX
        for (int64_t i = l; i < D / 2; i += SG) {
            const int64_t i0 = rope == 2 ? i : 2 * i, i1 = rope == 2 ? i + D / 2 : 2 * i + 1;
            const float a0 = xr[i0] * inv * w[i0], a1 = xr[i1] * inv * w[i1];
            if (rope) {
                const float a = pos * sycl::pow(theta, -2.0f * (float) i / (float) D);
                const float c = sycl::cos(a), sn = sycl::sin(a);
                yr[i0] = a0 * c - a1 * sn;
                yr[i1] = a0 * sn + a1 * c;
            } else {
                yr[i0] = a0;
                yr[i1] = a1;
            }
        }
    });
    return 0;
    NS_CATCH
}

// the accepted path's rows down to their positions: for each head, row (p0 + path[i]) % cap to (p0 + i) % cap, i = 1 ..
// m - 1 in order (path ascending, path[0] = 0: a row is read before anything is written over it); keys and values of
// kb / vb bytes a row, [heads][cap] rows each
int ns_mg_keep_path(ns_gpu* g, void* kc, void* vc, int64_t heads, int64_t cap, int64_t kb, int64_t vb, int64_t p0, const int32_t* path, int64_t m) {
    NS_TRY
    if (m <= 1) return 0;
    if (kb % 4 != 0 || vb % 4 != 0) return ns_fail("ns_mg_keep_path: rows of whole words");
    const int64_t kw = kb / 4, vw = vb / 4, words = kw > vw ? kw : vw;
    uint32_t* k = (uint32_t*) kc;
    uint32_t* v = (uint32_t*) vc;
    // a work-item a (head, word) of both caches, the rows in order
    g->q.parallel_for(sycl::range<1>((size_t) (heads * words)), [=](sycl::id<1> id) {
        const int64_t h = id[0] / words, w = id[0] % words;
        for (int64_t i = 1; i < m; ++i) {
            const int64_t from = path[i];
            if (from == i) continue;
            const int64_t src = h * cap + (p0 + from) % cap, dst = h * cap + (p0 + i) % cap;
            if (w < kw) k[dst * kw + w] = k[src * kw + w];
            if (w < vw) v[dst * vw + w] = v[src * vw + w];
        }
    });
    return 0;
    NS_CATCH
}

// each row's 256 largest values and their indices, in order (a larger value first, then a lower index): ns_mg_sample's
// selection, without the draw; x [T][n] (softcapped logits), ids / vals [T][256]
int ns_mg_top256(ns_gpu* g, const float* x, int32_t* ids, float* vals, int64_t T, int64_t n) {
    NS_TRY
    constexpr int W = 1024, K = 256;
    if (T <= 0) return 0;
    if (n < K) return ns_fail("ns_mg_top256: fewer than 256 values a row");
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cv(sycl::range<1>(K), h);
        sycl::local_accessor<int32_t, 1> ci(sycl::range<1>(K), h);
        sycl::local_accessor<int32_t, 1> cnt(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) T * W), sycl::range<1>(W)), [=](sycl::nd_item<1> it) {
            auto grp = it.get_group();
            const int64_t r = it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const float* xr = x + r * n;
            auto key = [](float v) {
                const uint32_t b = sycl::bit_cast<uint32_t>(v);
                return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
            };
            // the 256th largest key, from the top bit down
            uint32_t kth = 0;
            for (int bit = 31; bit >= 0; --bit) {
                const uint32_t c = kth | (1u << bit);
                int64_t m = 0;
                for (int64_t i = tid; i < n; i += W) m += key(xr[i]) >= c;
                if (sycl::reduce_over_group(grp, m, sycl::plus<int64_t>()) >= K) kth = c;
            }
            if (tid == 0) cnt[0] = 0;
            sycl::group_barrier(grp);
            int64_t gt = 0;
            for (int64_t i = tid; i < n; i += W) gt += key(xr[i]) > kth;
            const int64_t n_gt = sycl::reduce_over_group(grp, gt, sycl::plus<int64_t>());
            for (int64_t i = tid; i < n; i += W) {
                if (key(xr[i]) > kth) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a(cnt[0]);
                    const int at = a.fetch_add(1);
                    cv[at] = xr[i];
                    ci[at] = (int32_t) i;
                }
            }
            const int64_t chunk = (n + W - 1) / W, b0 = tid * chunk, b1 = sycl::min<int64_t>(n, b0 + chunk);
            int64_t eq = 0;
            for (int64_t i = b0; i < b1; ++i) eq += key(xr[i]) == kth;
            int64_t before = sycl::exclusive_scan_over_group(grp, eq, sycl::plus<int64_t>());
            for (int64_t i = b0; i < b1 && n_gt + before < K; ++i) {
                if (key(xr[i]) == kth) {
                    cv[n_gt + before] = xr[i];
                    ci[n_gt + before] = (int32_t) i;
                    ++before;
                }
            }
            sycl::group_barrier(grp);
            for (int size = 2; size <= K; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    if (tid < K) {
                        const int partner = tid ^ stride;
                        if (partner > tid) {
                            const bool up = (tid & size) == 0;
                            const float va = cv[tid], vb = cv[partner];
                            const int32_t ia = ci[tid], ib = ci[partner];
                            const bool a_first = va > vb || (va == vb && ia < ib);
                            if (a_first != up) {
                                cv[tid] = vb;
                                cv[partner] = va;
                                ci[tid] = ib;
                                ci[partner] = ia;
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                }
            }
            if (tid < K) {
                ids[r * K + tid] = ci[tid];
                vals[r * K + tid] = cv[tid];
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
