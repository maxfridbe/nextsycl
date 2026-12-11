// stage.cpp: the qwen4 silo's staging of a prompt pass's host-tier cells (q4s.h: ns_q4s_kv_stage).
//
// A 1M-cell session keeps its first ~184K cells' K / V in VRAM and the rest in pinned host memory, which the prompt
// attention (xattn.cpp, the row-blocked kernel) reads in place over PCIe: every block of 8 rows reads its union of pools
// (~1,300 of them, 8 KB a pool a key-head pair), so a pool that many blocks of a pass pick crosses the bus once per block,
// in the kernel's small dependent loads (a chunk of 32 cells, then the products). Here, before the attention, the union
// of ALL the group's picks in the host tier (and the cells of the group's own incomplete pools) is found and copied once
// into a VRAM stage by a kernel that does nothing but copy (many loads in flight); the attention then reads a staged cell
// from the stage through the map. The values read are the same halves: the attention's numbers bit for bit.
//
//   1. mark: map[q] = 1 for each host pool q (relative to the tier's first, ndev / 4) a row of the group picks among its
//      complete pools, and for the pools holding the group's incomplete-pool cells (the attention's "tail");
//   2. scan (one work-group): map[q] = its slot in the stage (ascending q), or -1 (not marked, or past the stage's room:
//      read from the host as before); list[slot] = q; count[0] = the slots used;
//   3. copy: a work-group a slot, the pool's 4 cells' K and V rows of every key head into the stage
//      ([Hkv][4 * slots][D] half each, like the tiers).
#include "ns.h"
#include "ns_internal.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>
#include <cstdint>

namespace q4s_st {
using half = sycl::half;
constexpr int SCAN_WG = 1024, COPY_WG = 256;
}  // namespace q4s_st

extern "C" {

int ns_q4s_kv_stage(ns_gpu* g, const int32_t* sel, int64_t K, int64_t T, int64_t p0, int64_t ndev, const void* kh, const void* vh, int64_t hcap, int64_t Hkv,
                    int64_t D, int32_t* map, int64_t nmap, int32_t* list, int32_t* count, void* ks, void* vs, int64_t slots, int64_t launch) {
    NS_TRY
    using namespace q4s_st;
    if (D % 8 != 0 || ndev % 4 != 0 || T <= 0 || K <= 0) return ns_fail("ns_q4s_kv_stage: D a multiple of 8, ndev of 4, rows and picks");
    sycl::queue& q = g->q;
    // the host pools the group can touch: below the last row's pool (relative to the tier's first)
    const int64_t hp0 = ndev / 4, hend = sycl::min<int64_t>((p0 + T - 1) / 4 + 1 - hp0, nmap);
    if (hend <= 0) {
        q.fill(count, 0, 1);
        return 0;
    }
    q.fill(map, 0, (size_t) hend);
    // 1. mark the picks (a pick past the row's complete pools is not read: the attention masks it) and the tail pools
    const int64_t n = T * K;
    q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        const int64_t r = i[0] / K;
        const int64_t j = sel[i[0]], nv = (p0 + r + 1) / 4;
        if (j >= hp0 && j < nv && j - hp0 < hend) {
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> m(map[j - hp0]);
            m.store(1);
        }
    });
    {
        const int64_t t0 = (p0 + 1) / 4, t1 = (p0 + T - 1) / 4;   // the blocks' first incomplete pools .. the last row's
        const int64_t a = sycl::max<int64_t>(t0, hp0), b = t1;
        if (b >= a) q.parallel_for(sycl::range<1>((size_t) (b - a + 1)), [=](sycl::id<1> i) { map[a + (int64_t) i[0] - hp0] = 1; });
    }
    // 2. the slots, in pool order
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(SCAN_WG), sycl::range<1>(SCAN_WG)), [=](sycl::nd_item<1> it) {
            const int tid = (int) it.get_local_id(0);
            const int64_t per = (hend + SCAN_WG - 1) / SCAN_WG, e0 = sycl::min<int64_t>(hend, tid * per), e1 = sycl::min<int64_t>(hend, e0 + per);
            int32_t c = 0;
            for (int64_t e = e0; e < e1; ++e) c += map[e] != 0;
            int32_t at = sycl::exclusive_scan_over_group(it.get_group(), c, sycl::plus<int32_t>());
            if (tid == SCAN_WG - 1) count[0] = (int32_t) sycl::min<int64_t>(at + c, slots);
            for (int64_t e = e0; e < e1; ++e) {
                if (map[e] != 0) {
                    if (at < slots) {
                        map[e] = at;
                        list[at] = (int32_t) e;
                    } else {
                        map[e] = -1;
                    }
                    ++at;
                } else {
                    map[e] = -1;
                }
            }
        });
    });
    // 3. copy a slot's pool: 4 cells x Hkv heads x D halves of K and of V
    const int64_t nl = sycl::min<int64_t>(launch, slots);
    if (nl <= 0) return 0;
    const auto *k1 = static_cast<const sycl::uint4*>(kh), *v1 = static_cast<const sycl::uint4*>(vh);
    auto *k2 = static_cast<sycl::uint4*>(ks), *v2 = static_cast<sycl::uint4*>(vs);
    const int64_t row = D / 8, per_head = 4 * row, items = Hkv * per_head;   // uint4 a pool and key head: 4 cells x D / 8
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nl * COPY_WG), sycl::range<1>(COPY_WG)), [=](sycl::nd_item<1> it) {
        const int64_t s = it.get_group(0);
        if (s >= count[0]) return;
        const int64_t qp = list[s];
        for (int64_t i = it.get_local_id(0); i < items; i += COPY_WG) {
            const int64_t hk = i / per_head, w = i % per_head;
            if (4 * qp + w / row >= hcap) continue;   // (a last pool past the tier's end)
            const int64_t src = (hk * hcap + 4 * qp) * row + w, dst = (hk * 4 * slots + 4 * s) * row + w;
            k2[dst] = k1[src];
            v2[dst] = v1[src];
        }
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
