// attn.cpp: the qwen4 silo's QSA attention (q4s.h) - the engine's ns_q4_sattn (kernels/llm/qwen4/q4.cpp) copied, then
// (1) split over each row's cells for decode rows: a decode row's ~2 K cells were one work-group's (2 work-groups a pass,
// the card nearly idle); here a work-group takes `part` of them and a second launch merges the parts' softmax states;
// (2) a cache in two tiers: cells [0, ndev) in VRAM, the rest in pinned host memory, so a 1M-cell session keeps as much of
// its K / V on the card as fits and reads only the far cells over PCIe.
#include "ns.h"
#include "ns_internal.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>
#include <limits>

namespace q4s {
using half = sycl::half;
constexpr int NSG = 4;    // sub-groups a work-group
constexpr int SGZ = 32;
constexpr int GQ = 8;     // query heads a key head
constexpr int DL = 8;     // features a lane (D 256)
constexpr int D = SGZ * DL;
constexpr int STATE = GQ * 2 + GQ * D;   // a part's floats: m [GQ], l [GQ], acc [GQ][D]
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

inline int64_t n_parts(int64_t K, int64_t part) { return (4 * K + 3 + part - 1) / part; }
// a split call's `part` argument: the cells of a part in its low 16 bits, the query heads a sub-group (HG: 8, 4, 2; 0 = 8)
// in bits 16..23 (the engine's NS_Q4_SATTN_HEADS)
inline int64_t part_cells(int64_t part) { return part & 0xffff; }
inline int part_heads(int64_t part) { const int h = int((part >> 16) & 0xff); return h == 0 ? GQ : h; }

// the two tiers of a cache: [Hkv][ndev][D] on the card, [Hkv][hcap][D] after them (pinned host); a row of cell c of head h
struct Tiers {
    const half *kd, *vd, *kh, *vh;
    int64_t ndev, hcap;
    inline const half* k(int64_t h, int64_t c) const { return c < ndev ? kd + (h * ndev + c) * D : kh + (h * hcap + c - ndev) * D; }
    inline const half* v(int64_t h, int64_t c) const { return c < ndev ? vd + (h * ndev + c) * D : vh + (h * hcap + c - ndev) * D; }
};

// one sub-group's running softmax over the cells [i0, i1) of row t's list (its first Kr selected pools' cells - the row's
// selection is K ids, K its stride - then the tail), every NSG-th cell from i0 + sgi; the work-group's sub-groups merged
// into m, l, acc of local memory. HG query heads a sub-group (of the key head's GQ): with HG < GQ the work-group has
// GQ / HG sub-groups for each of the NSG cell strides, each taking heads [hg * HG, hg * HG + HG) of the same cells - a
// head's sums are computed exactly as with HG = GQ (each head's dot, butterfly and running softmax are its own), in a
// fraction of the registers (GQ = 8 heads' queries and sums are 128 floats a lane: most likely spilled - HG 2 runs the
// B70's decode attention ~4x faster)
// DC: the selection may name a VRAM cache slot of the layer's picked host pools (dcache.cpp: DC_FLAG + slot; the cache
// [Hkv][4 * cs][D] half like the tiers) - the same halves as the host cells it holds
constexpr int32_t DC_FLAG = 0x40000000;
struct DCache {
    const half *k = nullptr, *v = nullptr;
    int64_t cs = 0;
};
template <int HG = GQ, bool DC = false, class It>
inline void attend_cells(const It& it, const Tiers& tr, const float* qp, int64_t qs, const int32_t* sel, int64_t K, int64_t Kr, int64_t t, int64_t hk, int64_t p0,
                         int64_t i0, int64_t i1, float* sm, float* sl, float* sacc, const DCache dc = DCache{}) {
    auto sg = it.get_sub_group();
    const int lane = (int) sg.get_local_linear_id(), sgl = (int) sg.get_group_linear_id();
    const int sgi = sgl % NSG, j0 = (sgl / NSG) * HG;
    const int64_t p = p0 + t, nv = (p + 1) / 4;
    const float scale = 1.0f / sycl::sqrt((float) D);
    float qv[HG][DL];
    for (int j = 0; j < HG; ++j)
        for (int e = 0; e < DL; ++e) qv[j][e] = qp[t * qs + (hk * GQ + j0 + j) * D + lane * DL + e] * scale;
    float m[HG], l[HG], acc[HG][DL];
    for (int j = 0; j < HG; ++j) {
        m[j] = NEG_INF;
        l[j] = 0.0f;
        for (int e = 0; e < DL; ++e) acc[j][e] = 0.0f;
    }
    for (int64_t idx = i0 + sgi; idx < i1; idx += NSG) {
        int64_t cell;
        const half *kr, *vr;
        if (idx < 4 * Kr) {
            const int64_t j = sel[t * K + idx / 4];
            if constexpr (DC) {
                if (j >= DC_FLAG) {
                    const int64_t at = (hk * 4 * dc.cs + 4 * (j - DC_FLAG) + idx % 4) * D + lane * DL;
                    kr = dc.k + at;
                    vr = dc.v + at;
                    goto have;
                }
            }
            if (j < 0 || j >= nv) continue;
            cell = 4 * j + idx % 4;
        } else {
            cell = 4 * nv + (idx - 4 * Kr);
        }
        kr = tr.k(hk, cell) + lane * DL;
        vr = tr.v(hk, cell) + lane * DL;
    have:
        float kf[DL], vf[DL];
        for (int e = 0; e < DL; ++e) { kf[e] = (float) kr[e]; vf[e] = (float) vr[e]; }
        float s[HG];
        for (int j = 0; j < HG; ++j) {
            float d = 0.0f;
            for (int e = 0; e < DL; ++e) d += qv[j][e] * kf[e];
            s[j] = d;
        }
        for (int o = SGZ / 2; o > 0; o >>= 1)
            for (int j = 0; j < HG; ++j) s[j] += sycl::permute_group_by_xor(sg, s[j], o);
        for (int j = 0; j < HG; ++j) {
            const float mn = sycl::fmax(m[j], s[j]);
            const float a = sycl::exp(m[j] - mn), pw = sycl::exp(s[j] - mn);
            l[j] = l[j] * a + pw;
            for (int e = 0; e < DL; ++e) acc[j][e] = acc[j][e] * a + pw * vf[e];
            m[j] = mn;
        }
    }
    for (int j = 0; j < HG; ++j) {
        if (lane == 0) { sm[sgi * GQ + j0 + j] = m[j]; sl[sgi * GQ + j0 + j] = l[j]; }
        for (int e = 0; e < DL; ++e) sacc[(sgi * GQ + j0 + j) * D + lane * DL + e] = acc[j][e];
    }
    sycl::group_barrier(it.get_group());
}

// the work-group's sub-groups' states merged for feature o = j * D + d: (max, sum, weighted value)
inline void merge_sg(const float* sm, const float* sl, const float* sacc, int o, float& M, float& L, float& A) {
    const int j = o / D, d = o % D;
    M = NEG_INF;
    for (int s2 = 0; s2 < NSG; ++s2) M = sycl::fmax(M, sm[s2 * GQ + j]);
    L = 0.0f;
    A = 0.0f;
    for (int s2 = 0; s2 < NSG; ++s2) {
        const float ms = sm[s2 * GQ + j];
        const float f = ms == NEG_INF ? 0.0f : sycl::exp(ms - M);
        L += f * sl[s2 * GQ + j];
        A += f * sacc[(s2 * GQ + j) * D + d];
    }
}

Tiers tiers(const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap) {
    return Tiers{static_cast<const half*>(kd), static_cast<const half*>(vd), static_cast<const half*>(kh), static_cast<const half*>(vh), ndev, hcap};
}
}  // namespace q4s

extern "C" {

int ns_q4s_sattn_split_supported(int64_t D, int64_t Hq, int64_t Hkv) {
    return D == q4s::D && Hkv > 0 && Hq == Hkv * q4s::GQ;
}

size_t ns_q4s_sattn_split_scratch(int64_t T, int64_t Hkv, int64_t K, int64_t part) {
    part = q4s::part_cells(part);
    return (size_t) (T * Hkv * q4s::n_parts(K, part > 0 ? part : 1) * q4s::STATE) * sizeof(float);
}

}  // extern "C"

namespace q4s {
// the split kernel's parts: a work-group a (row, key head, part), NSG x GQ / HG sub-groups (attend_cells)
template <int HG, bool DC = false>
void split_parts(sycl::queue& q, const float* qp, int64_t qs, const Tiers tr, const int32_t* sel, int64_t K, int64_t T, int64_t Hkv, int64_t p0_, const int64_t* pp, float* st,
                 int64_t part, int64_t NP, const DCache dc = DCache{}) {
    constexpr int WG = NSG * SGZ * (GQ / HG);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(NSG * GQ), h);
        sycl::local_accessor<float, 1> sl(sycl::range<1>(NSG * GQ), h);
        sycl::local_accessor<float, 1> sacc(sycl::range<1>(NSG * GQ * D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * Hkv * NP) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            const int64_t gi = it.get_group(0), pi = gi % NP, hk = (gi / NP) % Hkv, t = gi / (NP * Hkv);
            const int64_t p0 = pp ? pp[0] : p0_;
            // (as the one-head-group kernel below: the row's own selection size)
            const int64_t Kr = sycl::min<int64_t>(K, (p0 + t + 1) / 4);
            const int64_t n_items = 4 * Kr + (p0 + t + 1) % 4;
            const int64_t i0 = pi * part, i1 = sycl::min<int64_t>(n_items, i0 + part);
            float* lm = sm.get_multi_ptr<sycl::access::decorated::no>().get();
            float* ll = sl.get_multi_ptr<sycl::access::decorated::no>().get();
            float* la = sacc.get_multi_ptr<sycl::access::decorated::no>().get();
            attend_cells<HG, DC>(it, tr, qp, qs, sel, K, Kr, t, hk, p0, i0, i1, lm, ll, la, dc);
            float* ps = st + gi * STATE;
            for (int o = (int) it.get_local_linear_id(); o < GQ * D; o += WG) {
                float M, L, A;
                merge_sg(lm, ll, la, o, M, L, A);
                ps[2 * GQ + o] = A;
                if (o % D == 0) { ps[o / D] = M; ps[GQ + o / D] = L; }
            }
        });
    });
}
}  // namespace q4s

extern "C" {

// the split kernel, its first position p0 or (pp not null) read from pp[0] on the card (a pass recorded as a graph)
static int sattn_split_impl(ns_gpu* g, const float* qp, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                            const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dd, int64_t p0_, const int64_t* pp, float* out, void* scratch,
                            int64_t part, const q4s::DCache dc = q4s::DCache{}) {
    using namespace q4s;
    if (!ns_q4s_sattn_split_supported(Dd, Hq, Hkv)) return ns_fail("ns_q4s_sattn_split: head dim 256, 8 query heads a key head");
    if (T <= 0) return 0;
    const int hg = part_heads(part);
    part = part_cells(part);
    if (part < NSG) return ns_fail("ns_q4s_sattn_split: a part of at least 4 cells");
    const Tiers tr = tiers(kd, vd, ndev, kh, vh, hcap);
    float* st = static_cast<float*>(scratch);
    const int64_t NP = n_parts(K, part);
    if (dc.k) {
        // (the cached host pools: the heads a sub-group as the default, 2, or 4 / 1)
        if (hg == 4) split_parts<4, true>(g->q, qp, qs, tr, sel, K, T, Hkv, p0_, pp, st, part, NP, dc);
        else if (hg == 1) split_parts<1, true>(g->q, qp, qs, tr, sel, K, T, Hkv, p0_, pp, st, part, NP, dc);
        else if (hg == 2) split_parts<2, true>(g->q, qp, qs, tr, sel, K, T, Hkv, p0_, pp, st, part, NP, dc);
        else return ns_fail("ns_q4s_sattn_split_dc: 1, 2 or 4 query heads a sub-group");
    } else if (hg == 4) split_parts<4>(g->q, qp, qs, tr, sel, K, T, Hkv, p0_, pp, st, part, NP);
    else if (hg == 2) split_parts<2>(g->q, qp, qs, tr, sel, K, T, Hkv, p0_, pp, st, part, NP);
    else if (hg == 1) split_parts<1>(g->q, qp, qs, tr, sel, K, T, Hkv, p0_, pp, st, part, NP);
    else g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(NSG * GQ), h);
        sycl::local_accessor<float, 1> sl(sycl::range<1>(NSG * GQ), h);
        sycl::local_accessor<float, 1> sacc(sycl::range<1>(NSG * GQ * D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * Hkv * NP) * (NSG * SGZ), NSG * SGZ), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            const int64_t gi = it.get_group(0), pi = gi % NP, hk = (gi / NP) % Hkv, t = gi / (NP * Hkv);
            const int64_t p0 = pp ? pp[0] : p0_;
            // the row's own selection size: a row of a few-row pass below the indexer's first K pools has fewer complete
            // pools than the pass's last row (its extra ids are past them), and reads exactly what a one-row pass at its
            // position reads - the same items, so the same parts and sums (an MTP verify row = a decode row, bit for bit)
            const int64_t Kr = sycl::min<int64_t>(K, (p0 + t + 1) / 4);
            const int64_t n_items = 4 * Kr + (p0 + t + 1) % 4;
            const int64_t i0 = pi * part, i1 = sycl::min<int64_t>(n_items, i0 + part);
            float* lm = sm.get_multi_ptr<sycl::access::decorated::no>().get();
            float* ll = sl.get_multi_ptr<sycl::access::decorated::no>().get();
            float* la = sacc.get_multi_ptr<sycl::access::decorated::no>().get();
            attend_cells(it, tr, qp, qs, sel, K, Kr, t, hk, p0, i0, i1, lm, ll, la);
            // the part's state (an empty part: m -inf, l 0)
            float* ps = st + gi * STATE;
            for (int o = (int) it.get_local_linear_id(); o < GQ * D; o += NSG * SGZ) {
                float M, L, A;
                merge_sg(lm, ll, la, o, M, L, A);
                ps[2 * GQ + o] = A;
                if (o % D == 0) { ps[o / D] = M; ps[GQ + o / D] = L; }
            }
        });
    });
    // the parts merged: out [T, Hq x D]
    g->q.parallel_for(sycl::range<1>((size_t) (T * Hkv * GQ * D)), [=](sycl::id<1> id) {
        const int64_t i = id[0], d = i % D, j = (i / D) % GQ, hk = (i / (D * GQ)) % Hkv, t = i / (D * GQ * Hkv);
        const float* base = st + (t * Hkv + hk) * NP * STATE;
        float M = NEG_INF;
        for (int64_t pp = 0; pp < NP; ++pp) M = sycl::fmax(M, base[pp * STATE + j]);
        float L = 0.0f, A = 0.0f;
        for (int64_t pp = 0; pp < NP; ++pp) {
            const float ms = base[pp * STATE + j];
            const float f = ms == NEG_INF ? 0.0f : sycl::exp(ms - M);
            L += f * base[pp * STATE + GQ + j];
            A += f * base[pp * STATE + 2 * GQ + j * D + d];
        }
        out[t * (Hkv * GQ * D) + (hk * GQ + j) * D + d] = L > 0.0f ? A / L : 0.0f;
    });
    return 0;
}

int ns_q4s_sattn_split(ns_gpu* g, const float* qp, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                       const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dd, int64_t p0, float* out, void* scratch, int64_t part) {
    NS_TRY
    return sattn_split_impl(g, qp, qs, kd, vd, ndev, kh, vh, hcap, sel, K, T, Hq, Hkv, Dd, p0, nullptr, out, scratch, part);
    NS_CATCH
}

int ns_q4s_sattn_split_pos(ns_gpu* g, const float* qp, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                           const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dd, const int64_t* pos, float* out, void* scratch, int64_t part) {
    NS_TRY
    return sattn_split_impl(g, qp, qs, kd, vd, ndev, kh, vh, hcap, sel, K, T, Hq, Hkv, Dd, 0, pos, out, scratch, part);
    NS_CATCH
}

int ns_q4s_sattn_split_dc(ns_gpu* g, const float* qp, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                          const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dd, int64_t p0, const int64_t* pos, float* out, void* scratch, int64_t part,
                          const void* ck, const void* cv, int64_t cstride) {
    NS_TRY
    const q4s::DCache dc{static_cast<const sycl::half*>(ck), static_cast<const sycl::half*>(cv), cstride};
    return sattn_split_impl(g, qp, qs, kd, vd, ndev, kh, vh, hcap, sel, K, T, Hq, Hkv, Dd, p0, pos, out, scratch, part, dc);
    NS_CATCH
}

int ns_q4s_sattn_tiered(ns_gpu* g, const float* qp, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                        const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dd, int64_t p0, float* out) {
    NS_TRY
    using namespace q4s;
    if (!ns_q4s_sattn_split_supported(Dd, Hq, Hkv)) return ns_fail("ns_q4s_sattn_tiered: head dim 256, 8 query heads a key head");
    if (T <= 0) return 0;
    const Tiers tr = tiers(kd, vd, ndev, kh, vh, hcap);
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(NSG * GQ), h);
        sycl::local_accessor<float, 1> sl(sycl::range<1>(NSG * GQ), h);
        sycl::local_accessor<float, 1> sacc(sycl::range<1>(NSG * GQ * D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * Hkv) * (NSG * SGZ), NSG * SGZ), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGZ)]] {
            const int64_t gi = it.get_group(0), hk = gi % Hkv, t = gi / Hkv;
            const int64_t n_items = 4 * K + (p0 + t + 1) % 4;
            float* lm = sm.get_multi_ptr<sycl::access::decorated::no>().get();
            float* ll = sl.get_multi_ptr<sycl::access::decorated::no>().get();
            float* la = sacc.get_multi_ptr<sycl::access::decorated::no>().get();
            attend_cells(it, tr, qp, qs, sel, K, K, t, hk, p0, 0, n_items, lm, ll, la);
            for (int o = (int) it.get_local_linear_id(); o < GQ * D; o += NSG * SGZ) {
                float M, L, A;
                merge_sg(lm, ll, la, o, M, L, A);
                out[t * (Hkv * GQ * D) + (hk * GQ + o / D) * D + o % D] = L > 0.0f ? A / L : 0.0f;
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
