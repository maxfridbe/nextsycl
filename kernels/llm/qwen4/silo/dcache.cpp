// dcache.cpp: the qwen4 silo's VRAM cache of a QSA layer's recently picked host-tier pools for few-row passes (decode,
// MTP verify) - q4s.h ns_q4s_dc_prepare / ns_q4s_dc_copy, read by ns_q4s_sattn_split(_pos)_dc (attn.cpp).
//
// Past the VRAM tier a decode row's ~2 K selected cells are mostly host cells, read over PCIe in the split attention's small
// dependent loads every token. The picks change little from one token to the next, so each layer keeps the host pools it
// picked recently in VRAM slots (8 KiB a pool: 4 cells x the key heads' K and V) and only the pools new to it come over the
// bus, copied by a kernel that does nothing but copy. The attention reads a cached pool's cells from its slot: the same
// halves in the same order, so the result is bit for bit the uncached one.
//
//   prepare (one work-group): for every pick of a row that is a complete host pool written before the pass (its 4 cells
//     below p0: committed, never rewritten while the cache lives - the engine clears it when positions go back or a prompt
//     pass reuses the slots), look the pool up in the map (host pool -> slot or -1): a hit stamps its slot with this step;
//     a miss is claimed once (rows share pools) and listed. The misses then take slots in ring order from the layer's
//     pointer, skipping slots stamped this step (in use by this pass) - the slot's old pool leaves the map. Misses past the
//     room (more than the slots not in use) stay uncached (read from the host as before). Every pick is written to sel2:
//     a cached one as DC_FLAG + slot, the rest as it was.
//   copy: a work-group a listed slot copies the pool's 4 cells' K and V of every key head from the host tier.
#include "ns.h"
#include "ns_internal.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>
#include <cstdint>

namespace q4s_dc {
using half = sycl::half;
constexpr int WG = 1024, MAXM = 4096, COPY_WG = 256;
constexpr int32_t FLAG = 0x40000000;
}  // namespace q4s_dc

extern "C" {

int ns_q4s_dc_prepare(ns_gpu* g, const int32_t* sel, int64_t K, int64_t T, int64_t p0_, const int64_t* pp, int64_t ndev, int32_t* map, int64_t nmap, int32_t* owner,
                      uint32_t* stamp, uint32_t* state, int64_t slots, int32_t* sel2, int32_t* list) {
    NS_TRY
    using namespace q4s_dc;
    if (T <= 0 || K <= 0) return 0;
    if (T * K > MAXM || slots <= 0 || ndev % 4 != 0) return ns_fail("ns_q4s_dc_prepare: at most 4096 picks, slots, ndev a multiple of 4");
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> mq(sycl::range<1>(MAXM), h);
        sycl::local_accessor<uint32_t, 1> st(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0);
            const int64_t p0 = pp ? pp[0] : p0_;
            const int64_t hp = ndev / 4;
            const uint32_t step = state[1] + 1;
            if (lid == 0) st[0] = 0;
            sycl::group_barrier(it.get_group());
            // a pick the cache serves: a valid pick of the row, a host pool, all 4 cells written before the pass
            auto cacheable = [&](int64_t e, int64_t& q) {
                const int64_t r = e / K, idx = e % K;
                const int64_t nv = (p0 + r + 1) / 4, kr = sycl::min<int64_t>(K, nv);
                const int64_t j = sel[e];
                q = j - hp;
                return idx < kr && j >= hp && j < nv && 4 * j + 3 < p0 && q < nmap;
            };
            // 1. hits stamped, misses claimed and listed
            for (int64_t e = lid; e < T * K; e += WG) {
                int64_t q;
                int32_t out = sel[e];
                if (cacheable(e, q)) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> m(map[q]);
                    const int32_t s = m.load();
                    if (s >= 0) {
                        stamp[s] = step;
                        out = FLAG + s;
                    } else {
                        int32_t want = -1;
                        if (m.compare_exchange_strong(want, -2)) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> c(st[0]);
                            mq[c.fetch_add(1u)] = (int32_t) q;
                        }
                    }
                }
                sel2[e] = out;
            }
            sycl::group_barrier(it.get_group());
            // 2. the misses take slots in ring order from the pointer, skipping the slots this pass uses
            const uint32_t nm = st[0];
            uint32_t ptr = state[0] % (uint32_t) slots, done = 0, nptr = ptr;
            for (int64_t b = 0; b < slots && done < nm; b += WG) {
                const int64_t o = b + lid;
                const uint32_t s = (uint32_t) ((ptr + o) % slots);
                const bool ev = o < slots && stamp[s] != step;
                const uint32_t before = sycl::exclusive_scan_over_group(it.get_group(), ev ? 1u : 0u, sycl::plus<uint32_t>());
                const uint32_t idx = done + before;
                if (ev && idx < nm) {
                    const int32_t old = owner[s];
                    if (old >= 0) map[old] = -1;
                    const int32_t q = mq[idx];
                    owner[s] = q;
                    map[q] = (int32_t) s;
                    stamp[s] = step;
                    list[2 * idx] = (int32_t) s;
                    list[2 * idx + 1] = q;
                    if (idx == nm - 1) st[1] = (s + 1) % (uint32_t) slots;
                }
                const uint32_t tot = sycl::reduce_over_group(it.get_group(), ev ? 1u : 0u, sycl::plus<uint32_t>());
                // (the pointer past the last slot taken; a full ring without room for all: past the window scanned)
                if (done + tot >= nm) { sycl::group_barrier(it.get_group()); nptr = st[1]; }
                else nptr = (uint32_t) ((ptr + sycl::min<int64_t>(slots, b + WG)) % slots);
                done += tot;
            }
            const uint32_t taken = sycl::min(done, nm);
            // misses past the room: unclaimed (read from the host)
            for (uint32_t i = taken + lid; i < nm; i += WG) map[mq[i]] = -1;
            sycl::group_barrier(it.get_group());
            // 3. the misses' picks now point at their slots
            for (int64_t e = lid; e < T * K; e += WG) {
                int64_t q;
                if (sel2[e] < FLAG && cacheable(e, q)) {
                    const int32_t s = map[q];
                    if (s >= 0) sel2[e] = FLAG + s;
                }
            }
            if (lid == 0) {
                state[0] = nptr;
                state[1] = step;
                state[2] = taken;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_q4s_dc_copy(ns_gpu* g, const void* kh, const void* vh, int64_t hcap, int64_t Hkv, int64_t D, void* ck, void* cv, int64_t cstride, const int32_t* list,
                   const uint32_t* state, int64_t launch) {
    NS_TRY
    using namespace q4s_dc;
    if (D % 8 != 0) return ns_fail("ns_q4s_dc_copy: D a multiple of 8");
    if (launch <= 0) return 0;
    const auto *k1 = static_cast<const sycl::uint4*>(kh), *v1 = static_cast<const sycl::uint4*>(vh);
    auto *k2 = static_cast<sycl::uint4*>(ck), *v2 = static_cast<sycl::uint4*>(cv);
    const int64_t row = D / 8, per_head = 4 * row, items = Hkv * per_head;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) launch * COPY_WG), sycl::range<1>(COPY_WG)), [=](sycl::nd_item<1> it) {
        const int64_t i0 = it.get_group(0);
        if (i0 >= (int64_t) state[2]) return;
        const int64_t s = list[2 * i0], qp = list[2 * i0 + 1];
        for (int64_t i = it.get_local_id(0); i < items; i += COPY_WG) {
            const int64_t hk = i / per_head, w = i % per_head;
            if (4 * qp + w / row >= hcap) continue;
            const int64_t src = (hk * hcap + 4 * qp) * row + w, dst = (hk * 4 * cstride + 4 * s) * row + w;
            k2[dst] = k1[src];
            v2[dst] = v1[src];
        }
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
