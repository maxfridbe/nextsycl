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

// ---- the drafter's candidates (ns_mg_top16): each row's 16 largest values in ascending position, ties at the 16th
// value by the lower position - ns_topk's selection (glm5next) and ns_mg_pick's values, in four short launches over
// many work-groups instead of one work-group a row: (1) the maximum of each of NC chunks of a row; (2) the row's
// threshold, the 16th largest of those maxima (at least 16 values reach it, so every one of the 16 does), and every
// value at or above it appended to the row's candidates; (3) the candidates sorted by (value, then the lower position)
// and the first 16 put back in position order. More candidates than the buffer holds (a row of many equal values):
// the last launch selects from the whole row instead (16 rounds of the next largest). The order the candidates arrive
// in does not matter: the sort's order is total.
namespace {
constexpr int T16 = 16, NC = 128, CAP = 1024;
inline uint32_t okey(float v) {
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// (key, position) packed so a larger value is larger and, among equal values, the lower position larger
inline uint64_t pack(uint32_t k, uint32_t pos) { return ((uint64_t) k << 32) | (uint64_t) (0xffffffffu - pos); }
}  // namespace

extern "C" {

size_t ns_mg_top16_scratch(int64_t T) { return (size_t) T * (NC * 4 + 4 + CAP * 8 + 4 * 8); }

int ns_mg_top16(ns_gpu* g, const float* x, int32_t* ids, float* vals, int64_t T, int64_t n, void* scratch) {
    NS_TRY
    if (T <= 0) return 0;
    if (n < NC * T16 || n >= 0x7fffffff) return ns_fail("ns_mg_top16: a row of 2048 .. 2^31 values");
    if (!scratch) return ns_fail("ns_mg_top16: no scratch");
    uint32_t* cmax = (uint32_t*) scratch;                 // [T][NC]
    uint32_t* cnt = cmax + T * NC;                         // [T]
    uint64_t* cand = (uint64_t*) (((uintptr_t) (cnt + T) + 7) & ~(uintptr_t) 7);   // [T][CAP]
    const int64_t chunk = (n + NC - 1) / NC;
    constexpr int W = 256;
    // (1) each chunk's largest key; the counters zeroed
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * NC) * W), sycl::range<1>(W)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0) / NC, c = it.get_group(0) % NC;
        const int tid = (int) it.get_local_id(0);
        const float* xr = x + r * n;
        const int64_t b0 = c * chunk, b1 = sycl::min<int64_t>(n, b0 + chunk);
        uint32_t m = 0;
        for (int64_t i = b0 + tid; i < b1; i += W) m = sycl::max(m, okey(xr[i]));
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<uint32_t>());
        if (tid == 0) {
            cmax[r * NC + c] = m;
            if (c == 0) cnt[r] = 0;
        }
    });
    // (2) the threshold (the chunk maxima sorted, the 16th largest), then the chunk's values at or above it appended
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> mx(sycl::range<1>(NC), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * NC) * W), sycl::range<1>(W)), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0) / NC, c = it.get_group(0) % NC;
            const int tid = (int) it.get_local_id(0);
            if (tid < NC) mx[tid] = cmax[r * NC + tid];
            sycl::group_barrier(it.get_group());
            // bitonic, descending
            for (int size = 2; size <= NC; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    if (tid < NC) {
                        const int p = tid ^ stride;
                        if (p > tid) {
                            const bool down = (tid & size) == 0;
                            const uint32_t a = mx[tid], b = mx[p];
                            if ((a < b) == down) {
                                mx[tid] = b;
                                mx[p] = a;
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            const uint32_t thr = mx[T16 - 1];
            const float* xr = x + r * n;
            const int64_t b0 = c * chunk, b1 = sycl::min<int64_t>(n, b0 + chunk);
            for (int64_t i = b0 + tid; i < b1; i += W) {
                const uint32_t k = okey(xr[i]);
                if (k >= thr) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a(cnt[r]);
                    const uint32_t at = a.fetch_add(1u);
                    if (at < (uint32_t) CAP) cand[r * CAP + at] = pack(k, (uint32_t) i);
                }
            }
        });
    });
    // (3) a work-group a row: the candidates sorted (descending), the first 16 in position order
    g->q.submit([&](sycl::handler& h) {
        constexpr int WS = 1024;
        sycl::local_accessor<uint64_t, 1> s(sycl::range<1>(CAP), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) T * WS), sycl::range<1>(WS)), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const uint32_t m = cnt[r];
            const float* xr = x + r * n;
            if (m <= (uint32_t) CAP) {
                s[tid] = tid < (int) m ? cand[r * CAP + tid] : 0;
                sycl::group_barrier(it.get_group());
                for (int size = 2; size <= CAP; size <<= 1) {
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        const int p = tid ^ stride;
                        if (p > tid) {
                            const bool down = (tid & size) == 0;
                            const uint64_t a = s[tid], b = s[p];
                            if ((a < b) == down) {
                                s[tid] = b;
                                s[p] = a;
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                }
            } else {
                // too many: the 16 by rounds over the whole row, each the largest below the one before
                uint64_t last = ~(uint64_t) 0;
                for (int k = 0; k < T16; ++k) {
                    uint64_t best = 0;
                    for (int64_t i = tid; i < n; i += WS) {
                        const uint64_t v = pack(okey(xr[i]), (uint32_t) i);
                        if (v < last && v > best) best = v;
                    }
                    best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
                    if (tid == 0) s[k] = best;
                    last = best;
                }
                sycl::group_barrier(it.get_group());
            }
            // the first 16 by position (each lane of the first 16 counts the ones before it)
            if (tid < T16) {
                const uint32_t pos = 0xffffffffu - (uint32_t) (s[tid] & 0xffffffffu);
                int rank = 0;
                for (int j = 0; j < T16; ++j) {
                    const uint32_t pj = 0xffffffffu - (uint32_t) (s[j] & 0xffffffffu);
                    rank += pj < pos;
                }
                ids[r * T16 + rank] = (int32_t) pos;
                vals[r * T16 + rank] = xr[pos];
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
