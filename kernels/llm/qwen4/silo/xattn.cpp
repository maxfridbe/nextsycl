// xattn.cpp: the qwen4 silo's prompt attention on XMX (q4s.h: ns_q4s_sattn_xmx) - the QSA attention of a prompt pass's
// rows over each row's selected cells (its indexer's pools of 4 and the incomplete pool), the cache in one or two tiers.
// The engine's kernel (and the silo's tiered copy, attn.cpp) runs the products on the vector units: a work-group a (row,
// key head), each cell's 8 head dots reduced over the sub-group (~60% of a prompt pass). Here the same work-group runs
// them on XMX, after the qwen35 silo's flash attention (kernels/llm/qwen35/silo/attn.cpp), with the 8 query heads of the
// key head as the DPAS rows (a row's cells are its own: rows of a pass do not share them):
//
//   1. a chunk of CH of the row's cells (their K and V rows, from whichever tier holds them) into local memory, in the
//      packed layouts XMX reads as its B operand;
//   2. S = Q K^T (half x half -> float, 8x16x16, sub-group 16), each of the 4 sub-groups over a quarter of the 256
//      features (the partial scores summed in step 3); Q in two halves (hi + lo = the float query to ~2^-22), so the
//      scores are the float ones to rounding;
//   3. the online softmax a row (the running max, its rescale c, the sum; exp as the plain kernel), P in two halves;
//   4. O = O c + P V, each sub-group its quarter of the features (O in registers, 4 tiles of 8x16).
//
// An accumulator tile's element e of lane l is (row e, column l) on this hardware (the qwen35 silo checked it), which the
// row rescales rely on.
#include "ns.h"
#include "ns_internal.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace q4s_x {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;
constexpr int D = 256, SG = 16, M = 8, NSG = 4, WG = NSG * SG, QD = D / NSG;   // QD: a sub-group's features
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

template <typename T>
inline auto lp(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}
template <typename T>
inline auto gp(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

// local memory in 4-byte words: K packed [D/2][CH] (a word = features 2i, 2i + 1 of a cell), V packed [CH/2][D] (a word =
// cells 2i, 2i + 1 of a feature), the partial scores [NSG][M][CH] float, P [2: hi, lo][M][CHP] half, Q [2][M][D] half,
// the chunk's cells [CH], the row stats [3][M]
template <int CH>
struct Slm {
    static constexpr int CHP = CH + 8;
    static constexpr int k = D / 2 * CH, v = CH / 2 * D, s = NSG * M * CH, p = 2 * M * CHP / 2, q = 2 * M * D / 2, c = CH, st = 3 * M;
    static constexpr int words = k + v + s + p + q + c + st;
};

template <int CH>
void sattn_xmx(sycl::queue& queue, const float* qp, int64_t qs, const half* kd, const half* vd, int64_t ndev, const half* kh, const half* vh, int64_t hcap,
               const int32_t* sel, int64_t K, int64_t T, int64_t Hkv, int64_t p0, float* out) {
    using L = Slm<CH>;
    constexpr int CHP = L::CHP;
    const float scale = 1.0f / 16.0f;   // 1 / sqrt(256), exact
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(L::words), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * Hkv) * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id(), tid = (int) it.get_local_id(0);
            const int64_t gi = it.get_group(0), hk = gi % Hkv, t = gi / Hkv;
            uint32_t* base = slm.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* kp = base;
            uint32_t* vp = kp + L::k;
            float* sp = (float*) (vp + L::v);
            half* pp = (half*) (base + L::k + L::v + L::s);
            half* qq = (half*) (base + L::k + L::v + L::s + L::p);
            int32_t* cl = (int32_t*) (base + L::k + L::v + L::s + L::p + L::q);
            float* mrow = (float*) (cl + L::c);
            float* lrow = mrow + M;
            float* crow = lrow + M;
            const int64_t p = p0 + t, nv = (p + 1) / 4, n_items = 4 * K + (p + 1) % 4;
            // ---- Q (scaled) as hi + lo halves [2][M][D]; the row stats
            for (int i = tid; i < M * D; i += WG) {
                const int r = i / D, d = i % D;
                const float x = qp[t * qs + (hk * M + r) * D + d] * scale;
                const half hi = (half) x;
                qq[i] = hi;
                qq[M * D + i] = (half) (x - (float) hi);
            }
            if (tid < M) {
                mrow[tid] = NEG_INF;
                lrow[tid] = 0.0f;
            }
            sycl::group_barrier(it.get_group());
            const int f0 = sgi * QD;   // this sub-group's features
            jm::joint_matrix<sycl::sub_group, half, jm::use::a, M, 16, jm::layout::row_major> qa[2][QD / 16];
#pragma unroll
            for (int hl = 0; hl < 2; ++hl)
#pragma unroll
                for (int k = 0; k < QD / 16; ++k) jm::joint_matrix_load(sg, qa[hl][k], lp(qq + hl * M * D + f0 + k * 16), (size_t) D);
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, M, 16> o[QD / 16];
#pragma unroll
            for (int u = 0; u < QD / 16; ++u) jm::joint_matrix_fill(sg, o[u], 0.0f);
            const int64_t khs = hk * ndev, khh = hk * hcap;
            for (int64_t c0 = 0; c0 < n_items; c0 += CH) {
                // ---- 1. the chunk's cells (-1: none - a pool past the row's, or past its list), then their K / V rows packed
                if (tid < CH) {
                    const int64_t idx = c0 + tid;
                    int64_t cell = -1;
                    if (idx < 4 * K) {
                        const int64_t j = sel[t * K + idx / 4];
                        if (j >= 0 && j < nv) cell = 4 * j + idx % 4;
                    } else if (idx < n_items) {
                        cell = 4 * nv + (idx - 4 * K);
                    }
                    cl[tid] = (int32_t) cell;
                }
                sycl::group_barrier(it.get_group());
                for (int i = tid; i < CH * (D / 8); i += WG) {   // K: cell n, features 8c .. 8c + 7 -> words [4c .. 4c + 3][n]
                    const int n = i / (D / 8), c = i % (D / 8);
                    const int64_t cell = cl[n];
                    sycl::uint4 w(0, 0, 0, 0);
                    if (cell >= 0) w = *reinterpret_cast<const sycl::uint4*>((cell < ndev ? kd + (khs + cell) * D : kh + (khh + cell - ndev) * D) + 8 * c);
                    kp[(4 * c + 0) * CH + n] = w.x();
                    kp[(4 * c + 1) * CH + n] = w.y();
                    kp[(4 * c + 2) * CH + n] = w.z();
                    kp[(4 * c + 3) * CH + n] = w.w();
                }
                for (int i = tid; i < (CH / 2) * (D / 8); i += WG) {   // V: cells 2p, 2p + 1, features 8c .. -> words [p][8c ..]
                    const int pr = i / (D / 8), c = i % (D / 8);
                    const int64_t ca = cl[2 * pr], cb = cl[2 * pr + 1];
                    sycl::uint4 a(0, 0, 0, 0), b(0, 0, 0, 0);
                    if (ca >= 0) a = *reinterpret_cast<const sycl::uint4*>((ca < ndev ? vd + (khs + ca) * D : vh + (khh + ca - ndev) * D) + 8 * c);
                    if (cb >= 0) b = *reinterpret_cast<const sycl::uint4*>((cb < ndev ? vd + (khs + cb) * D : vh + (khh + cb - ndev) * D) + 8 * c);
                    const uint32_t av[4] = {a.x(), a.y(), a.z(), a.w()}, bv[4] = {b.x(), b.y(), b.z(), b.w()};
                    uint32_t* dst = vp + pr * D + 8 * c;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        dst[2 * e] = (av[e] & 0xffffu) | (bv[e] << 16);
                        dst[2 * e + 1] = (av[e] >> 16) | (bv[e] & 0xffff0000u);
                    }
                }
                sycl::group_barrier(it.get_group());
                // ---- 2. partial scores over this sub-group's features (hi and lo into one accumulator)
                const half* kph = (const half*) kp;
#pragma unroll
                for (int nt = 0; nt < CH / 16; ++nt) {
                    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, M, 16> s;
                    jm::joint_matrix_fill(sg, s, 0.0f);
#pragma unroll
                    for (int k = 0; k < QD / 16; ++k) {
                        jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> kbm;
                        jm::joint_matrix_load(sg, kbm, lp(kph + ((f0 + k * 16) / 2) * (CH * 2) + nt * 16 * 2), (size_t) (CH * 2));
                        jm::joint_matrix_mad(sg, s, qa[0][k], kbm, s);
                        jm::joint_matrix_mad(sg, s, qa[1][k], kbm, s);
                    }
                    jm::joint_matrix_store(sg, s, lp(sp + (sgi * M) * CH + nt * 16), (size_t) CH, jm::layout::row_major);
                }
                sycl::group_barrier(it.get_group());
                // ---- 3. softmax: 8 lanes a row (lanes 8r .. 8r + 7 of the work-group), CH / 8 cells a lane
                {
                    constexpr int PER = CH / 8;
                    const int r = tid / 8, part = tid % 8;
                    float sv[PER], mx = NEG_INF;
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int n = part * PER + i;
                        float v = NEG_INF;
                        if (cl[n] >= 0) v = sp[(0 * M + r) * CH + n] + sp[(1 * M + r) * CH + n] + sp[(2 * M + r) * CH + n] + sp[(3 * M + r) * CH + n];
                        sv[i] = v;
                        mx = sycl::fmax(mx, v);
                    }
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 4));
                    const float mo = mrow[r], mn = sycl::fmax(mo, mx);
                    const float c = mn == NEG_INF ? 1.0f : (mo == NEG_INF ? 0.0f : sycl::exp(mo - mn));
                    float sum = 0.0f;
                    half* ph = pp + r * CHP;
                    half* pl = pp + M * CHP + r * CHP;
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const float pv = sv[i] == NEG_INF ? 0.0f : sycl::exp(sv[i] - mn);
                        sum += pv;
                        const half hi = (half) pv;
                        ph[part * PER + i] = hi;
                        pl[part * PER + i] = (half) (pv - (float) hi);
                    }
                    sum += sycl::permute_group_by_xor(sg, sum, 1);
                    sum += sycl::permute_group_by_xor(sg, sum, 2);
                    sum += sycl::permute_group_by_xor(sg, sum, 4);
                    sycl::group_barrier(it.get_group());   // (every row's lanes have read mrow before it changes)
                    if (part == 0) {
                        mrow[r] = mn;
                        lrow[r] = lrow[r] * c + sum;
                        crow[r] = c;
                    }
                }
                sycl::group_barrier(it.get_group());
                // ---- 4. O = O c + P V over this sub-group's features
                {
#pragma unroll
                    for (int u = 0; u < QD / 16; ++u) {
                        int e = 0;
                        jm::joint_matrix_apply(sg, o[u], [&](float& x) { x *= crow[e]; ++e; });
                    }
                    const half* vph = (const half*) vp;
#pragma unroll
                    for (int ks = 0; ks < CH / 16; ++ks) {
                        jm::joint_matrix<sycl::sub_group, half, jm::use::a, M, 16, jm::layout::row_major> pa, pb;
                        jm::joint_matrix_load(sg, pa, lp(pp + ks * 16), (size_t) CHP);
                        jm::joint_matrix_load(sg, pb, lp(pp + M * CHP + ks * 16), (size_t) CHP);
#pragma unroll
                        for (int u = 0; u < QD / 16; ++u) {
                            jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> vbm;
                            jm::joint_matrix_load(sg, vbm, lp(vph + (ks * 16 / 2) * (D * 2) + (f0 + u * 16) * 2), (size_t) (D * 2));
                            jm::joint_matrix_mad(sg, o[u], pa, vbm, o[u]);
                            jm::joint_matrix_mad(sg, o[u], pb, vbm, o[u]);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());   // the chunk's words free for the next
            }
            // ---- O / l into the row's 8 heads
            float* ob = out + t * (Hkv * M * D) + (hk * M) * D + f0;
#pragma unroll
            for (int u = 0; u < QD / 16; ++u) {
                int e = 0;
                jm::joint_matrix_apply(sg, o[u], [&](float& x) { x = lrow[e] > 0.0f ? x / lrow[e] : 0.0f; ++e; });
                jm::joint_matrix_store(sg, o[u], gp(ob + u * 16), (size_t) D, jm::layout::row_major);
            }
        });
    });
}

int chunk_cells() {   // NS_Q4_XATTN_CH=16|32|64: cells a chunk (default 32)
    static const int v = std::getenv("NS_Q4_XATTN_CH") ? std::atoi(std::getenv("NS_Q4_XATTN_CH")) : 32;
    return v;
}
}  // namespace q4s_x

extern "C" {

int ns_q4s_sattn_xmx_supported(int64_t D, int64_t Hq, int64_t Hkv) {
    return D == q4s_x::D && Hkv > 0 && Hq == Hkv * q4s_x::M;
}

int ns_q4s_sattn_xmx(ns_gpu* g, const float* q, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                     const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dd, int64_t p0, float* out) {
    NS_TRY
    using namespace q4s_x;
    if (!ns_q4s_sattn_xmx_supported(Dd, Hq, Hkv)) return ns_fail("ns_q4s_sattn_xmx: head dim 256, 8 query heads a key head");
    if (T <= 0) return 0;
    const auto *k0 = static_cast<const half*>(kd), *v0 = static_cast<const half*>(vd), *k1 = static_cast<const half*>(kh), *v1 = static_cast<const half*>(vh);
    switch (chunk_cells()) {
        case 16: sattn_xmx<16>(g->q, q, qs, k0, v0, ndev, k1, v1, hcap, sel, K, T, Hkv, p0, out); break;
        case 64: sattn_xmx<64>(g->q, q, qs, k0, v0, ndev, k1, v1, hcap, sel, K, T, Hkv, p0, out); break;
        default: sattn_xmx<32>(g->q, q, qs, k0, v0, ndev, k1, v1, hcap, sel, K, T, Hkv, p0, out); break;
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
