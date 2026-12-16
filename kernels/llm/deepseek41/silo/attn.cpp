// attn.cpp: the deepseek41 engine's attention on XMX (ds41.h: ns_ds41_attend_xmx; deepseek4's silo kernel, copied) - the qwen35 silo's flash kernel
// (llm/qwen35/silo/attn.cpp), copied and turned around for this model's MQA: every head of a row reads the same cells
// (its window of raw keys and its compressed blocks - the indexer's pick is a row's, not a head's), so the DPAS rows
// are 8 heads of one row, not 8 rows of one head. A work-group takes one row and G groups of 8 heads and streams the
// row's cells through local memory in chunks of CH:
//
//   1. the chunk's cells into local memory, packed twice: as K (a word = features 2i, 2i + 1 of a cell) and as V (a
//      word = cells 2i, 2i + 1 of a feature) - the key is the value;
//   2. S = Q K^T on joint_matrix (half x half -> float, 8x16x16; sub-group 16): four sub-groups a head group, each over
//      a quarter of the 512 features, their partial scores summed in step 3;
//   3. the online softmax a head (the running max, its rescale c, the sum), P as half;
//   4. O = O c + P V on joint_matrix, each sub-group its quarter of the features (O in registers: 8 tiles of 8x16).
//
// The learned sink joins each head's sum at the end (no value). Q is scaled by scale log2(e) as it is staged (exp2 in
// the softmax). The old kernel (ds4.cpp: attend) read every cell once for each 4 heads, on the vector units.
#include "ns.h"
#include "ns_internal.hpp"
#include "ds41.h"
#include "ns_q8_1.hpp"
#include "ns_gguf.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <mutex>
#include <vector>

namespace {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;
#ifndef DS4_ATTN_CH
#define DS4_ATTN_CH 16
#endif
// decode's split form's chunk (B70 + B65 at 3.7K: 16 cells 3.3 ms a token, 32 6.0 - more local memory a work-group)
#ifndef DS4_ATTN_CH_DEC
#define DS4_ATTN_CH_DEC 16
#endif
constexpr int D = 512, QD = 128, NQ = D / QD, SG = 16, M = 8, CH = DS4_ATTN_CH, CHP = CH + 8, KS = CH;
constexpr float LOG2E = 1.4426950408889634f;

template <typename T>
inline auto lp(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}
template <typename T>
inline auto gp(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

// local memory, in 4-byte words: K packed [D/2][CH], V packed [CH/2][D], the partial scores [G][NQ][M][CH] float,
// P [G][M][CHP] half, the head stats [G][M] x 3; Q staged as half [G][M][QD] (a quarter of the features at a time)
// before the first chunk, over the K / V / score words
template <int G, int C>
struct Slm {
    static constexpr int k = D / 2 * C, v = C / 2 * D, s = G * NQ * M * C, p = G * M * (C + 8) / 2, st = 3 * G * M;
    static constexpr int q = G * M * QD / 2;
    static constexpr int words = (k + v + s > q ? k + v + s : q) + p + st;
};

// SPLIT (decode: a few rows): a work-group per (row, head groups, split of kb cells), each head's partial (values
// unnormalized, max, sum) into `part` [T][H][ns][PS] for the merge (attend_merge); a split past its row's cells exits
constexpr int PS = D + 16;   // a partial's row: D values, then the max and the sum (padded: rows 64-byte aligned)
template <int G, bool SPLIT, int C = CH>
void attend_xmx(sycl::queue& queue, const float* qv, const half* raw, int64_t R, const half* comp, int64_t ratio, const int32_t* sel, int64_t K,
                const float* sinks, float* out, int64_t T, int64_t H, int64_t pos0, int64_t window, float scale, int64_t kb, int64_t ns, float* part,
                const half* qg = nullptr) {
    constexpr int NSG = NQ * G, WG = NSG * SG;
    using L = Slm<G, C>;
    constexpr int CHL = C, CHPL = C + 8, KSL = C;
    const int64_t hgroups = H / (M * G);
    const float qscale = scale * LOG2E;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(L::words), h);
        const sycl::nd_range<1> ndr(sycl::range<1>((size_t) (T * hgroups * (SPLIT ? ns : 1)) * WG), sycl::range<1>(WG));
        auto kern = [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id(), tid = (int) it.get_local_id(0);
            const int hg = sgi / NQ, qd = sgi % NQ;   // this sub-group's head group in the work-group, its quarter
            const int64_t gw = it.get_group(0), spl = SPLIT ? gw % ns : 0, gi = SPLIT ? gw / ns : gw;
            const int64_t t = gi / hgroups, h0 = (gi % hgroups) * (M * G);
            const int64_t p = pos0 + t;
            const int64_t n_raw = sycl::min<int64_t>(window, p + 1);
            const int64_t vis = comp ? (p + 1) / ratio : 0;
            const bool pick = sel && vis > K;
            const int64_t n = n_raw + (pick ? K : vis);
            // this work-group's cells (decode: its split)
            const int64_t jbeg = SPLIT ? spl * kb : 0, jend = SPLIT ? sycl::min(n, (spl + 1) * kb) : n;
            if (jbeg >= jend) return;   // the whole work-group, before any barrier
            // the ring's slot of raw cell 0, one 64-bit remainder a work-group (round 4: cell() took one a call, 32 calls a
            // work-item a chunk, and a 64-bit remainder is a long software routine on these cards)
            const int64_t rslot0 = n_raw > 0 ? (p - n_raw + 1) % R : 0;
            auto cell = [&](int64_t i) -> const half* {
                if (i < n_raw) {
                    int64_t s = rslot0 + i;
                    while (s >= R) s -= R;
                    return raw + s * D;
                }
                const int64_t k = i - n_raw;
                return comp + (pick ? (int64_t) sel[t * K + k] : k) * D;
            };
            uint32_t* base = slm.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* kp = base;
            uint32_t* vp = kp + L::k;
            float* sp = (float*) (vp + L::v);
            half* pp = (half*) (base + (L::k + L::v + L::s > L::q ? L::k + L::v + L::s : L::q));
            float* mrow = (float*) ((uint32_t*) pp + L::p);
            float* lrow = mrow + G * M;
            float* crow = lrow + G * M;
            half* qh = (half*) base;

            // ---- Q, scaled, as half, a quarter of the features at a time; the head stats
            for (int i = tid; i < G * M; i += WG) {
                mrow[i] = -INFINITY;
                lrow[i] = 0.0f;
            }
            jm::joint_matrix<sycl::sub_group, half, jm::use::a, M, 16, jm::layout::row_major> qa[QD / 16];
            if (qg) {
                // the queries already scaled and in fp16 (attend_q16): each sub-group's tiles straight from global
                const half* qb = qg + (t * H + h0 + hg * M) * D + qd * QD;
#pragma unroll
                for (int k = 0; k < QD / 16; ++k) jm::joint_matrix_load(sg, qa[k], gp(qb + k * 16), (size_t) D);
                sycl::group_barrier(it.get_group());   // the head stats above
            }
            for (int qq = 0; qq < (qg ? 0 : NQ); ++qq) {
                for (int i = tid; i < G * M * QD; i += WG) {
                    const int hh = i / QD, d = i % QD;   // head h0 + hh
                    qh[i] = (half) (qv[(t * H + h0 + hh) * D + qq * QD + d] * qscale);
                }
                sycl::group_barrier(it.get_group());
                if (qd == qq) {
#pragma unroll
                    for (int k = 0; k < QD / 16; ++k) jm::joint_matrix_load(sg, qa[k], lp(qh + (hg * M) * QD + k * 16), (size_t) QD);
                }
                sycl::group_barrier(it.get_group());
            }
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, M, 16> o[QD / 16];
#pragma unroll
            for (int tt = 0; tt < QD / 16; ++tt) jm::joint_matrix_fill(sg, o[tt], 0.0f);

            for (int64_t j0 = jbeg; j0 < jend; j0 += CHL) {
                // ---- 1. the chunk's cells, packed as K and as V (cells past n are zeros: masked below)
                if constexpr (WG == D / 8 && CHL % 8 == 0) {
                    // decode's shape (a work-item a column of 8 features): 8 cells' loads issued before any is stored, and
                    // V packed from the same registers (round 4: the loops below waited on one load at a time, a cell's
                    // pick then its data, and read every cell twice - most of the kernel's ~70 us a layer). The same words.
                    const int c = tid;
#pragma unroll
                    for (int h8 = 0; h8 < CHL; h8 += 8) {
                        sycl::uint4 w[8];
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            w[u] = sycl::uint4(0, 0, 0, 0);
                            if (j0 + h8 + u < jend) w[u] = *reinterpret_cast<const sycl::uint4*>(cell(j0 + h8 + u) + 8 * c);
                        }
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const int nn = h8 + u;
                            kp[(4 * c + 0) * KSL + nn] = w[u].x();
                            kp[(4 * c + 1) * KSL + nn] = w[u].y();
                            kp[(4 * c + 2) * KSL + nn] = w[u].z();
                            kp[(4 * c + 3) * KSL + nn] = w[u].w();
                        }
#pragma unroll
                        for (int u = 0; u < 8; u += 2) {
                            const sycl::uint4 a = w[u], b = w[u + 1];
                            const uint32_t av[4] = {a.x(), a.y(), a.z(), a.w()}, bv[4] = {b.x(), b.y(), b.z(), b.w()};
                            uint32_t* dst = vp + ((h8 + u) / 2) * D + 8 * c;
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                dst[2 * e] = (av[e] & 0xffffu) | (bv[e] << 16);
                                dst[2 * e + 1] = (av[e] >> 16) | (bv[e] & 0xffff0000u);
                            }
                        }
                    }
                } else {
                for (int i = tid; i < CHL * (D / 8); i += WG) {   // K: cell c_, features 8c .. 8c + 7 -> words [4c .. 4c + 3][c_]
                    const int nn = i / (D / 8), c = i % (D / 8);
                    sycl::uint4 w(0, 0, 0, 0);
                    if (j0 + nn < jend) w = *reinterpret_cast<const sycl::uint4*>(cell(j0 + nn) + 8 * c);
                    kp[(4 * c + 0) * KSL + nn] = w.x();
                    kp[(4 * c + 1) * KSL + nn] = w.y();
                    kp[(4 * c + 2) * KSL + nn] = w.z();
                    kp[(4 * c + 3) * KSL + nn] = w.w();
                }
                for (int i = tid; i < (CHL / 2) * (D / 8); i += WG) {   // V: cells 2p, 2p + 1, features 8c .. -> words [p][8c ..]
                    const int pr = i / (D / 8), c = i % (D / 8);
                    sycl::uint4 a(0, 0, 0, 0), b(0, 0, 0, 0);
                    if (j0 + 2 * pr < jend) a = *reinterpret_cast<const sycl::uint4*>(cell(j0 + 2 * pr) + 8 * c);
                    if (j0 + 2 * pr + 1 < jend) b = *reinterpret_cast<const sycl::uint4*>(cell(j0 + 2 * pr + 1) + 8 * c);
                    const uint32_t av[4] = {a.x(), a.y(), a.z(), a.w()}, bv[4] = {b.x(), b.y(), b.z(), b.w()};
                    uint32_t* dst = vp + pr * D + 8 * c;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        dst[2 * e] = (av[e] & 0xffffu) | (bv[e] << 16);
                        dst[2 * e + 1] = (av[e] >> 16) | (bv[e] & 0xffff0000u);
                    }
                }
                }
                sycl::group_barrier(it.get_group());
                // ---- 2. partial scores over this sub-group's quarter
                const half* kph = (const half*) kp;
#pragma unroll
                for (int nt = 0; nt < CHL / 16; ++nt) {
                    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, M, 16> s;
                    jm::joint_matrix_fill(sg, s, 0.0f);
#pragma unroll
                    for (int k = 0; k < QD / 16; ++k) {
                        jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> kbm;
                        jm::joint_matrix_load(sg, kbm, lp(kph + ((qd * QD + k * 16) / 2) * (KSL * 2) + nt * 16 * 2), (size_t) (KSL * 2));
                        jm::joint_matrix_mad(sg, s, qa[k], kbm, s);
                    }
                    jm::joint_matrix_store(sg, s, lp(sp + ((hg * NQ + qd) * M) * CHL + nt * 16), (size_t) CHL, jm::layout::row_major);
                }
                sycl::group_barrier(it.get_group());
                // ---- 3. softmax: sub-group (g, q) takes heads 2q, 2q + 1 of group g, 8 lanes a head, CHL / 8 cells a lane
                {
                    const int r = qd * 2 + lane / 8, part = lane % 8;
                    float sv[CHL / 8], mx = -INFINITY;
#pragma unroll
                    for (int i = 0; i < CHL / 8; ++i) {
                        const int nn = part * (CHL / 8) + i;
                        float v = 0.0f;
#pragma unroll
                        for (int q4 = 0; q4 < NQ; ++q4) v += sp[((hg * NQ + q4) * M + r) * CHL + nn];
                        sv[i] = j0 + nn < jend ? v : -INFINITY;
                        mx = sycl::fmax(mx, sv[i]);
                    }
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 4));
                    const int si = hg * M + r;
                    const float mo = mrow[si], mn = sycl::fmax(mo, mx);
                    const float c = mn == -INFINITY ? 1.0f : sycl::exp2(mo - mn);
                    float sum = 0.0f;
                    half* prow = pp + (hg * M + r) * CHPL;
#pragma unroll
                    for (int i = 0; i < CHL / 8; ++i) {
                        const float pv = sv[i] == -INFINITY ? 0.0f : sycl::exp2(sv[i] - mn);
                        sum += pv;
                        prow[part * (CHL / 8) + i] = (half) pv;
                    }
                    sum += sycl::permute_group_by_xor(sg, sum, 1);
                    sum += sycl::permute_group_by_xor(sg, sum, 2);
                    sum += sycl::permute_group_by_xor(sg, sum, 4);
                    if (part == 0) {
                        mrow[si] = mn;
                        lrow[si] = lrow[si] * c + sum;
                        crow[si] = c;
                    }
                }
                sycl::group_barrier(it.get_group());
                // ---- 4. O = O c + P V over this sub-group's quarter
                {
                    const float* cr = crow + hg * M;
#pragma unroll
                    for (int tt = 0; tt < QD / 16; ++tt) {
                        int e = 0;
                        jm::joint_matrix_apply(sg, o[tt], [&](float& x) { x *= cr[e]; ++e; });
                    }
                    const half* vph = (const half*) vp;
#pragma unroll
                    for (int ks = 0; ks < CHL / 16; ++ks) {
                        jm::joint_matrix<sycl::sub_group, half, jm::use::a, M, 16, jm::layout::row_major> pa;
                        jm::joint_matrix_load(sg, pa, lp(pp + (hg * M) * CHPL + ks * 16), (size_t) CHPL);
#pragma unroll
                        for (int tt = 0; tt < QD / 16; ++tt) {
                            jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> vbm;
                            jm::joint_matrix_load(sg, vbm, lp(vph + (ks * 16 / 2) * (D * 2) + (qd * QD + tt * 16) * 2), (size_t) (D * 2));
                            jm::joint_matrix_mad(sg, o[tt], pa, vbm, o[tt]);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());   // the chunk's words free for the next
            }
            if constexpr (SPLIT) {
                // ---- the heads' partials: O unnormalized, the max and the sum
                float* pb = part + ((t * H + h0 + hg * M) * ns + spl) * PS + qd * QD;
#pragma unroll
                for (int tt = 0; tt < QD / 16; ++tt) jm::joint_matrix_store(sg, o[tt], gp(pb + tt * 16), (size_t) (ns * PS), jm::layout::row_major);
                for (int i = tid; i < G * M; i += WG) {
                    float* st = part + ((t * H + h0 + i) * ns + spl) * PS;
                    st[D] = mrow[i];
                    st[D + 1] = lrow[i];
                }
                return;
            }
            // ---- the sinks join the sums (in log2 units, as the scores), then O / l
            for (int i = tid; i < G * M; i += WG) lrow[i] += sycl::exp2(sinks[h0 + i] * LOG2E - mrow[i]);
            sycl::group_barrier(it.get_group());
            const float* lr = lrow + hg * M;
            float* ob = out + (t * H + h0 + hg * M) * D + qd * QD;
#pragma unroll
            for (int tt = 0; tt < QD / 16; ++tt) {
                int e = 0;
                jm::joint_matrix_apply(sg, o[tt], [&](float& x) { x /= lr[e]; ++e; });
                jm::joint_matrix_store(sg, o[tt], gp(ob + tt * 16), (size_t) D, jm::layout::row_major);
            }
        };
        // decode's split form on the large register file (round 4: it spilled ~2.9 KB a thread on 128 registers; its
        // occupancy is bound by local memory, 34 KB a work-group, so half the threads a core costs nothing). The same code.
        if constexpr (SPLIT) h.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, kern);
        else h.parallel_for(ndr, kern);
    });
}
// decode's queries as fp16, scaled by scale log2(e): [T][H][D] (attend_xmx's SPLIT form loads its tiles from them)
void attend_q16(sycl::queue& queue, const float* q, half* qh, int64_t n, float qscale) {
    queue.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { qh[i] = (half) (q[i] * qscale); });
}

// the splits of each (row, head) merged, the sink in the sum: out = sum_k O_k 2^(m_k - m) / (sum_k l_k 2^(m_k - m) + 2^(sink - m))
void attend_merge(sycl::queue& queue, const float* part, const float* sinks, float* out, int64_t T, int64_t H, int64_t pos0, int64_t window,
                  int64_t ratio, bool has_comp, bool has_sel, int64_t K, int64_t kb, int64_t ns) {
    queue.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * H) * D), sycl::range<1>(D)), [=](sycl::nd_item<1> it) {
        const int64_t rh = it.get_group(0), t = rh / H, hh = rh % H, d = it.get_local_id(0);
        const int64_t p = pos0 + t;
        const int64_t vis = has_comp ? (p + 1) / ratio : 0;
        const int64_t n = sycl::min<int64_t>(window, p + 1) + (has_sel && vis > K ? K : vis);
        const int64_t nsr = (n + kb - 1) / kb;
        const float* pp = part + rh * ns * PS;
        float mx = sinks[hh] * LOG2E;
        for (int64_t k = 0; k < nsr; ++k) mx = sycl::fmax(mx, pp[k * PS + D]);
        float Ls = sycl::exp2(sinks[hh] * LOG2E - mx), A = 0.0f;
        for (int64_t k = 0; k < nsr; ++k) {
            const float e = sycl::exp2(pp[k * PS + D] - mx);
            Ls += pp[k * PS + D + 1] * e;
            A += pp[k * PS + d] * e;
        }
        out[rh * D + d] = A / Ls;
    });
}

// ---- decode's attention fused with what was around it (ns_ds41_attend_dec, NS_DS41_ATT_FUSE): the rotation of the
// queries and their fp16 copy in one launch (ns_ds41_rope + attend_q16 were two), the merge with the output's
// rotation back and E4M3 simulation (attend_merge + ns_ds41_att_post were two). The same statements as those kernels
// (ds41.cpp's yarn_cs, k41.cpp's kv_yarn_cs - one body - pow2_ceil, e4m3_round copied here): the same numbers.
inline float dec_yarn_ramp(float low, float high, int i0) {
    const float y = ((float) (i0 / 2) - low) / sycl::fmax(0.001f, high - low);
    return 1.0f - sycl::fmin(1.0f, sycl::fmax(0.0f, y));
}
inline void dec_yarn_cs(float p, int i0, int n_dims, float freq_base, float freq_scale, float ext_factor, float mscale, float corr0, float corr1,
                        float& c, float& s) {
    const float theta_scale = sycl::pow(freq_base, -2.0f / (float) n_dims);
    float theta_extrap = p;
    for (int k = 0; k < i0 / 2; ++k) theta_extrap *= theta_scale;
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = dec_yarn_ramp(corr0, corr1, i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
    }
    c = sycl::cos(theta) * mscale;
    s = sycl::sin(theta) * mscale;
}
inline float dec_pow2_ceil(float x) {
    int e;
    const float m = sycl::frexp(x, &e);
    if (m == 0.5f) e -= 1;
    return sycl::ldexp(1.0f, e);
}
inline float dec_e4m3_round(float x) {
    const float a = sycl::fabs(x);
    if (a == 0.f) return x;
    int e;
    sycl::frexp(a, &e);
    int be = e - 1;
    if (be < -6) be = -6;
    const float step = sycl::ldexp(1.0f, be - 3);
    float q = sycl::rint(a / step) * step;
    q = sycl::fmin(q, 448.f);
    return x < 0 ? -q : q;
}
struct DecRope {
    int64_t rd;
    float base, fscale, ext, mscale, c0, c1;
};
// q [T][H][D]: each head's last rd values rotated at pos0 + t (in place, a pair a work-item), and all of it as fp16
// scaled by qscale into qh
void attend_q16_rope(sycl::queue& queue, float* q, half* qh, int64_t T, int64_t H, int64_t pos0, float qscale, DecRope r) {
    const int64_t pairs = T * H * D / 2, off = D - r.rd;
    queue.parallel_for(sycl::range<1>((size_t) pairs), [=](sycl::id<1> id) {
        const int64_t i = 2 * (int64_t) id[0];
        const int64_t c = i % D, t = i / (H * D);
        float x0 = q[i], x1 = q[i + 1];
        if (c >= off) {
            const int i0 = (int) (c - off);
            float cs, sn;
            dec_yarn_cs((float) (pos0 + t), i0, (int) r.rd, r.base, r.fscale, r.ext, r.mscale, r.c0, r.c1, cs, sn);
            sn *= 1.f;
            const float v0 = x0 * cs - x1 * sn;
            const float v1 = x0 * sn + x1 * cs;
            x0 = v0;
            x1 = v1;
            q[i] = x0;
            q[i + 1] = x1;
        }
        qh[i] = (half) (x0 * qscale);
        qh[i + 1] = (half) (x1 * qscale);
    });
}
// attend_merge, then ns_ds41_att_post's rotation back and E4M3 simulation on the merged value (a sub-group of 32 a block)
void attend_merge_post(sycl::queue& queue, const float* part, const float* sinks, float* out, int64_t T, int64_t H, int64_t pos0, int64_t window,
                       int64_t ratio, bool has_comp, bool has_sel, int64_t K, int64_t kb, int64_t ns, DecRope r, block_q8_1* q8 = nullptr) {
    queue.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * H) * D), sycl::range<1>(D)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        // 32-bit index arithmetic (positions, heads and splits are small): 64-bit divisions are software routines here
        const int rh = (int) it.get_group(0), t = rh / (int) H, hh = rh % (int) H, d = (int) it.get_local_id(0);
        const int64_t p = pos0 + t;
        const int vis = has_comp ? (int) (p + 1) / (int) ratio : 0;
        const int n = (int) sycl::min<int64_t>(window, p + 1) + (has_sel && vis > K ? (int) K : vis);
        const int nsr = (n + (int) kb - 1) / (int) kb;
        const float* pp = part + (int64_t) rh * ns * PS;
        float mx = sinks[hh] * LOG2E;
        for (int k = 0; k < nsr; ++k) mx = sycl::fmax(mx, pp[k * PS + D]);
        float Ls = sycl::exp2(sinks[hh] * LOG2E - mx), A = 0.0f;
        for (int k = 0; k < nsr; ++k) {
            const float e = sycl::exp2(pp[k * PS + D] - mx);
            Ls += pp[k * PS + D + 1] * e;
            A += pp[k * PS + d] * e;
        }
        // att_post from here, on the value attend_merge stored
        const auto sg = it.get_sub_group();
        float v = A / Ls;
        const int64_t c = d, off = D - r.rd;
        const float o = sycl::permute_group_by_xor(sg, v, 1);
        if (c >= off) {
            const int i0 = (int) ((c - off) & ~int64_t(1));
            float cs, sn;
            dec_yarn_cs((float) p, i0, (int) r.rd, r.base, r.fscale, r.ext, r.mscale, r.c0, r.c1, cs, sn);
            sn = -sn;
            v = (c - off) % 2 == 0 ? v * cs - o * sn : o * sn + v * cs;
        }
        const float amax = sycl::reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
        const float s = dec_pow2_ceil(sycl::fmax(amax, 1e-4f) / 448.f);
        const float ov = dec_e4m3_round(sycl::fmin(sycl::fmax(v / s, -448.f), 448.f)) * s;
        out[rh * D + d] = ov;
        if (q8) {
            // NS_DS41_FUSE2: the output row's Q8_1 blocks (o_a's input) made here, ns_quantize_q8_1's arithmetic: the 32 lanes of
            // a sub-group hold one block's 32 values in order (D = 512 = 16 blocks a head)
            float amax2 = sycl::fabs(ov), sum2 = ov;
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1) {
                amax2 = sycl::fmax(amax2, sycl::permute_group_by_xor(sg, amax2, o2));
                sum2 += sycl::permute_group_by_xor(sg, sum2, o2);
            }
            const float dq = ns::q8_1_finite(amax2 / 127.0f);
            const size_t gi = (size_t) rh * D + d;
            block_q8_1* b = q8 + gi / 32;
            b->qs[gi % 32] = ns::q8_1_quant(ov, dq, amax2);
            if (gi % 32 == 0) b->ds = ns::q8_1_ds(dq, sum2);
        }
    });
}

// the partials' memory, a GPU's: kept for the process, at least `floats` (8 rows x 64 splits x 64 heads to start with), grown
// when a call needs more (the queue drained first: a launch before may still read it). Keyed by the GPU and its context: a
// GPU opened later at a closed one's address gets memory of its own context (the old context, held here, frees the old)
float* part_buf(ns_gpu* g, size_t floats) {
    struct Buf {
        ns_gpu* g;
        sycl::context ctx;
        float* p;
        size_t cap;
    };
    static std::mutex mu;
    static std::vector<Buf> bufs;
    std::lock_guard<std::mutex> lk(mu);
    const size_t cap = std::max<size_t>(floats, (size_t) 8 * 64 * 64 * PS + (size_t) 8 * 64 * 512 / 2);
    for (auto& b : bufs) {
        if (b.g != g) continue;
        if (b.ctx == g->ctx && b.cap >= floats) return b.p;
        if (b.ctx == g->ctx) g->q.wait();
        sycl::free(b.p, b.ctx);
        b.ctx = g->ctx;
        b.p = sycl::malloc_device<float>(cap, g->q);
        b.cap = b.p ? cap : 0;
        return b.p;
    }
    float* p = sycl::malloc_device<float>(cap, g->q);
    if (p) bufs.push_back({g, g->ctx, p, cap});
    return p;
}

// The split form's memory for T rows of H heads: the partials [rows][H][ns][PS] of its largest launch (`ns_of(r0, rows)`:
// a launch's splits; one launch of T rows when `same`, else a row a launch), then the fp16 queries (T x H x 512, from `qoff`
// floats): sized from H and the splits, not a fixed 64 heads / 64 splits (72 heads at 8 rows wrote past it)
template <typename NS>
size_t split_floats(int64_t T, int64_t H, bool same, NS ns_of, size_t& qoff) {
    size_t most = 0;
    if (same) most = (size_t) T * H * ns_of(0, T) * PS;
    else
        for (int64_t r = 0; r < T; ++r) most = std::max(most, (size_t) H * ns_of(r, 1) * PS);
    qoff = (most + 63) / 64 * 64;
    return qoff + (size_t) T * H * 512 / 2;
}
}  // namespace

extern "C" {

int ns_ds41_attend_xmx_supported(int64_t H, int64_t D_) {
    return D_ == D && H % M == 0;
}

int ns_ds41_attend_xmx(ns_gpu* g, const float* q, const uint16_t* raw, int64_t R, const uint16_t* comp, int64_t ratio, const int32_t* sel, int64_t K,
                      const float* sinks, float* out, int64_t T, int64_t H, int64_t pos0, int64_t window, float scale) {
    NS_TRY
    if (!ns_ds41_attend_xmx_supported(H, D)) return ns_fail("ns_ds41_attend_xmx: heads of 512, a multiple of 8 of them");
    const half* r16 = reinterpret_cast<const half*>(raw);
    const half* c16 = reinterpret_cast<const half*>(comp);
    // many rows: a work-group all 64 heads (the cells staged once for them); few rows: 2 head groups a work-group,
    // more work-groups to fill the card (DS4_ATTN_G overrides)
    // decode rows (at most 8): 8 heads a work-group, the cells in splits (~256 work-groups, 32..: at most 32 splits)
    static const bool split = [] { const char* v = getenv("NS_DS41_ATTN_SPLIT"); return !v || v[0] != '0'; }();
    if (split && T <= 8) {
        // a row's split size from its own cells alone (at most 64 splits, at least 32 cells - B70 + B65 at 3.7K: 16
        // cells 4.7 ms a token, 32 4.3, 128 9.0): a verify pass's row then sums as the one-row pass at its position
        // does, bit for bit. Rows whose sizes differ run a launch each.
        static const int64_t force_kb = [] { const char* v = getenv("NS_DS41_ATTN_KB"); return v ? (int64_t) atoi(v) : (int64_t) 0; }();
        auto cells = [&](int64_t p) {
            const int64_t vis = comp ? (p + 1) / ratio : 0;
            return sycl::min<int64_t>(window, p + 1) + (sel && vis > K ? K : vis);
        };
        auto kb_of = [&](int64_t n) {
            int64_t kb = std::max<int64_t>(force_kb > 0 ? force_kb : 2 * DS4_ATTN_CH_DEC, (n + 63) / 64);
            return (kb + DS4_ATTN_CH_DEC - 1) / DS4_ATTN_CH_DEC * DS4_ATTN_CH_DEC;
        };
        bool same = true;
        for (int64_t r = 1; r < T; ++r) same = same && kb_of(cells(pos0 + r)) == kb_of(cells(pos0));
        auto ns_of = [&](int64_t r0, int64_t rows) {
            const int64_t n = cells(pos0 + r0 + rows - 1);
            return (n + kb_of(n) - 1) / kb_of(n);
        };
        // one buffer: the partials, then the fp16 queries
        size_t qoff = 0;
        float* part = part_buf(g, split_floats(T, H, same, ns_of, qoff));
        if (!part) return ns_fail("ns_ds41_attend_xmx: no memory for the partials");
        half* qh = reinterpret_cast<half*>(part + qoff);
        auto launch = [&](int64_t r0, int64_t rows) {
            const int64_t kb = kb_of(cells(pos0 + r0 + rows - 1));
            const int64_t ns = ns_of(r0, rows);
            const float* qr = q + r0 * H * 512;
            float* outr = out + r0 * H * 512;
            const int32_t* selr = sel ? sel + r0 * K : nullptr;
            attend_q16(g->q, qr, qh, rows * H * 512, scale * LOG2E);
            attend_xmx<1, true, DS4_ATTN_CH_DEC>(g->q, qr, r16, R, c16, ratio, selr, K, sinks, outr, rows, H, pos0 + r0, window, scale, kb, ns, part, qh);
            attend_merge(g->q, part, sinks, outr, rows, H, pos0 + r0, window, ratio, comp != nullptr, sel != nullptr, K, kb, ns);
        };
        if (same) launch(0, T);
        else
            for (int64_t r = 0; r < T; ++r) launch(r, 1);
        return 0;
    }
    static const int force = [] { const char* v = getenv("NS_DS41_ATTN_G"); return v ? atoi(v) : 0; }();
    const int G = force ? force : T >= 64 ? 8 : 2;
    if (G == 8 && H % 64 == 0) attend_xmx<8, false>(g->q, q, r16, R, c16, ratio, sel, K, sinks, out, T, H, pos0, window, scale, 0, 1, nullptr);
    else if (G >= 4 && H % 32 == 0) attend_xmx<4, false>(g->q, q, r16, R, c16, ratio, sel, K, sinks, out, T, H, pos0, window, scale, 0, 1, nullptr);
    else if (G >= 2 && H % 16 == 0) attend_xmx<2, false>(g->q, q, r16, R, c16, ratio, sel, K, sinks, out, T, H, pos0, window, scale, 0, 1, nullptr);
    else attend_xmx<1, false>(g->q, q, r16, R, c16, ratio, sel, K, sinks, out, T, H, pos0, window, scale, 0, 1, nullptr);
    return 0;
    NS_CATCH
}

// Decode's attention (T <= 8 rows, the split form) with the queries' rotation before it and the output's rotation back
// and E4M3 simulation after it: three launches instead of five. q is rotated in place (as ns_ds41_rope leaves it), out
// is what ns_ds41_attend + ns_ds41_att_post leave. Fails (nothing queued) where the split form does not apply.
int ns_ds41_attend_dec(ns_gpu* g, float* q, const uint16_t* raw, int64_t R, const uint16_t* comp, int64_t ratio, const int32_t* sel, int64_t K,
                       const float* sinks, float* out, int64_t T, int64_t H, int64_t pos0, int64_t window, float scale, int64_t rd, float freq_base,
                       float freq_scale, float ext_factor, float mscale, float corr0, float corr1, void* q8) {
    NS_TRY
    static const bool xmx = [] { const char* v = getenv("NS_DS41_ATTN_XMX"); return !v || v[0] != '0'; }();
    static const bool split = [] { const char* v = getenv("NS_DS41_ATTN_SPLIT"); return !v || v[0] != '0'; }();
    if (!xmx || !split || T < 1 || T > 8 || !ns_ds41_attend_xmx_supported(H, D) || rd % 2 != 0 || rd > D)
        return ns_fail("ns_ds41_attend_dec: not the split form");
    const half* r16 = reinterpret_cast<const half*>(raw);
    const half* c16 = reinterpret_cast<const half*>(comp);
    static const int64_t force_kb = [] { const char* v = getenv("NS_DS41_ATTN_KB"); return v ? (int64_t) atoi(v) : (int64_t) 0; }();
    auto cells = [&](int64_t p) {
        const int64_t vis = comp ? (p + 1) / ratio : 0;
        return sycl::min<int64_t>(window, p + 1) + (sel && vis > K ? K : vis);
    };
    auto kb_of = [&](int64_t n) {
        int64_t kb = std::max<int64_t>(force_kb > 0 ? force_kb : 2 * DS4_ATTN_CH_DEC, (n + 63) / 64);
        return (kb + DS4_ATTN_CH_DEC - 1) / DS4_ATTN_CH_DEC * DS4_ATTN_CH_DEC;
    };
    bool same = true;
    for (int64_t r = 1; r < T; ++r) same = same && kb_of(cells(pos0 + r)) == kb_of(cells(pos0));
    auto ns_of = [&](int64_t r0, int64_t rows) {
        const int64_t n = cells(pos0 + r0 + rows - 1);
        return (n + kb_of(n) - 1) / kb_of(n);
    };
    size_t qoff = 0;
    float* part = part_buf(g, split_floats(T, H, same, ns_of, qoff));
    if (!part) return ns_fail("ns_ds41_attend_dec: no memory for the partials");
    half* qh = reinterpret_cast<half*>(part + qoff);
    const DecRope rp{rd, freq_base, freq_scale, ext_factor, mscale, corr0, corr1};
    auto launch = [&](int64_t r0, int64_t rows) {
        const int64_t kb = kb_of(cells(pos0 + r0 + rows - 1));
        const int64_t ns = ns_of(r0, rows);
        float* qr = q + r0 * H * 512;
        float* outr = out + r0 * H * 512;
        const int32_t* selr = sel ? sel + r0 * K : nullptr;
        attend_q16_rope(g->q, qr, qh, rows, H, pos0 + r0, scale * LOG2E, rp);
        attend_xmx<1, true, DS4_ATTN_CH_DEC>(g->q, qr, r16, R, c16, ratio, selr, K, sinks, outr, rows, H, pos0 + r0, window, scale, kb, ns, part, qh);
        attend_merge_post(g->q, part, sinks, outr, rows, H, pos0 + r0, window, ratio, comp != nullptr, sel != nullptr, K, kb, ns, rp,
                          q8 ? static_cast<block_q8_1*>(q8) + r0 * H * D / 32 : nullptr);
    };
    if (same) launch(0, T);
    else
        for (int64_t r = 0; r < T; ++r) launch(r, 1);
    return 0;
    NS_CATCH
}

}  // extern "C"
