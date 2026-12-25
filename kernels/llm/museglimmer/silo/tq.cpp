// tq.cpp: the museglimmer silo's TurboQuant caches (silo.h "TurboQuant caches"; the design and the layout are
// crates/kvquant's and docs/kv-quant.md's) for the full-attention layers: a key or value of 128 rotated by a randomized
// Hadamard transform, each coordinate quantized with the Lloyd-Max codebook of its distribution (2-6 or 8 bits), one
// float32 scale a row. Attention reads the codes as the scale times a centroid in the rotated space: the queries rotated
// by the keys' rotation before (ns_mg_tq_rotate), the output rotated back from the values' after. The attention is a
// copy of this silo's attn.cpp flash attention (prompt rows and the split form for decode rows; the same work-groups,
// chunks, splits and merges) whose only change is the staging of a cached row: codes decoded instead of halves read.
// (The inkling2 silo's tq.cpp has the same store and decode; each silo keeps its own copy - rule 6.)
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;
constexpr int D = 128, HALF_D = 64, SG = 16, M = 8, CH = 16, CHP = CH + 8, KS = CH;
constexpr float INV_SQRT_D = 0.08838834764831845f;   // 1 / sqrt(128)

template <typename T>
inline auto lp(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}
template <typename T>
inline auto gp(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

// a row's bytes: D x bits / 8 of codes (groups of 16 coordinates, a group's 16 x bits bits little-endian as `bits`
// 2-byte words), then the float32 scale
constexpr int64_t row_bytes(int64_t d, int b) { return d * b / 8 + 4; }

// features 8c .. 8c + 7 of a row (its group c / 2, that group's half c % 2): their codes' words and the row's scale
// (raw8: the loads), decoded to halves packed two to a word (dec8r: the order a uint4 load of 8 halves has); cb: the
// role's centroids. dec8 = both
struct Raw8 {
    uint32_t lo, hi;
    float s;
};
template <int B>
inline Raw8 raw8(const uint8_t* row, int c) {
    // 8 coordinates of a group are B whole bytes at row + B c (coordinate e of a group at bit B e), read as two 32-bit
    // words (the device's 64-bit shifts are emulated): lo the first 4 bytes, hi the rest
    const float s = *reinterpret_cast<const float*>(row + D * B / 8);
    const uint8_t* p = row + B * c;
    uint32_t lo = 0, hi = 0;
    if constexpr (B == 8) {
        lo = reinterpret_cast<const uint32_t*>(p)[0];
        hi = reinterpret_cast<const uint32_t*>(p)[1];
    } else if constexpr (B == 4) {
        lo = *reinterpret_cast<const uint32_t*>(p);
    } else if constexpr (B == 6) {
        // two aligned words from the 4-byte boundary at or below (6 c is 0 or 2 past one), then shifted into place
        const uint32_t* a = reinterpret_cast<const uint32_t*>(row + (6 * c & ~3));
        const uint32_t w0 = a[0], w1 = a[1];
        const bool odd = c & 1;
        lo = odd ? (w0 >> 16) | (w1 << 16) : w0;
        hi = (odd ? w1 >> 16 : w1) & 0xffffu;
    } else if constexpr (B == 2) {
        lo = *reinterpret_cast<const uint16_t*>(p);
    } else {
#pragma unroll
        for (int j = 0; j < B; ++j) {
            if (j < 4) lo |= (uint32_t) p[j] << (8 * j);
            else hi |= (uint32_t) p[j] << (8 * (j - 4));
        }
    }
    return {lo, hi, s};
}
template <int B>
inline sycl::uint4 dec8r(const Raw8& r, const float* cb) {
    const uint32_t lo = r.lo, hi = r.hi;
    const float s = r.s;
    constexpr uint32_t MK = (1u << B) - 1;
    auto code = [&](int e) -> uint32_t {   // e a constant once unrolled: the branches fold
        const int off = B * e;
        if (off + B <= 32) return (lo >> off) & MK;
        if (off >= 32) return (hi >> (off - 32)) & MK;
        return ((lo >> off) | (hi << (32 - off))) & MK;
    };
    uint32_t o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
        o[e] = (uint32_t) sycl::bit_cast<uint16_t>((half) (s * cb[code(2 * e)]))
             | ((uint32_t) sycl::bit_cast<uint16_t>((half) (s * cb[code(2 * e + 1)])) << 16);
    return sycl::uint4(o[0], o[1], o[2], o[3]);
}
template <int B>
inline sycl::uint4 dec8(const uint8_t* row, int c, const float* cb) {
    return dec8r<B>(raw8<B>(row, c), cb);
}

// the Walsh-Hadamard transform of v [128] in local memory by a work-group of 128 (D / 2 work-items a butterfly each a
// step; all reach each barrier)
inline void fwht_wg(sycl::nd_item<1>& it, float* v, int lid) {
#pragma unroll
    for (int h = 1; h < D; h *= 2) {
        float a = 0.f, b = 0.f;
        int i = 0;
        if (lid < D / 2) {
            i = (lid / h) * 2 * h + lid % h;
            a = v[i];
            b = v[i + h];
        }
        sycl::group_barrier(it.get_group());
        if (lid < D / 2) {
            v[i] = a + b;
            v[i + h] = a - b;
        }
        sycl::group_barrier(it.get_group());
    }
}

// one row x [128] (a work-group of 128) quantized into `row`
template <int B>
inline void store_row(sycl::nd_item<1>& it, float* v, uint8_t* code, const float* x, const float* mu, const float* tab, uint8_t* row) {
    const int lid = (int) it.get_local_id(0);
    v[lid] = (mu ? x[lid] - mu[lid] : x[lid]) * tab[lid];
    sycl::group_barrier(it.get_group());
    fwht_wg(it, v, lid);
    const float y = v[lid] * INV_SQRT_D;
    const float nn = sycl::sqrt(sycl::reduce_over_group(it.get_group(), y * y, sycl::plus<float>()));
    const float z = nn > 0.f ? y * (sycl::sqrt((float) D) / nn) : 0.f;
    constexpr int NL = 1 << B;
    int c = 0;
#pragma unroll
    for (int st = NL / 2; st >= 1; st /= 2) c += tab[D + NL + c + st - 1] < z ? st : 0;
    const float cv = tab[D + c];
    const float yc = sycl::reduce_over_group(it.get_group(), y * cv, sycl::plus<float>());
    const float cc = sycl::reduce_over_group(it.get_group(), cv * cv, sycl::plus<float>());
    code[lid] = (uint8_t) c;
    sycl::group_barrier(it.get_group());
    if (lid < D / 16) {
        uint64_t w[2] = {0, 0};
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const uint64_t ce = code[16 * lid + e];
            const int off = e * B;
            if (off < 64) w[0] |= ce << off;
            if (off + B > 64) w[1] |= off >= 64 ? ce << (off - 64) : ce >> (64 - off);
        }
        uint16_t* o = reinterpret_cast<uint16_t*>(row + lid * 2 * B);
#pragma unroll
        for (int j = 0; j < B; ++j) o[j] = (uint16_t) (w[j / 4] >> (16 * (j % 4)));
    }
    if (lid == 0) *reinterpret_cast<float*>(row + D * B / 8) = cc > 0.f ? yc / cc : 0.f;
}

// k, v [T, Hkv, 128] into the caches [Hkv, cap, row] at positions p0 .. p0 + T - 1 (slot = position % cap): a
// work-group a row, the keys' first
template <int KB, int VB>
void store_kv(sycl::queue& q, const float* k, const float* v, const float* kmu, int64_t T, int64_t Hkv, int64_t cap, int64_t p0, const float* ktab, const float* vtab,
              uint8_t* kc, uint8_t* vc) {
    const int64_t n = T * Hkv;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> vl(sycl::range<1>(D), h);
        sycl::local_accessor<uint8_t, 1> code(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (2 * n * D), D), [=](sycl::nd_item<1> it) {
            const int64_t gi = it.get_group(0);
            const bool isv = gi >= n;
            const int64_t r = isv ? gi - n : gi, t = r / Hkv, hh = r % Hkv;
            const int64_t slot = (hh * cap + (p0 + t) % cap);
            float* vp = vl.get_multi_ptr<sycl::access::decorated::no>().get();
            uint8_t* cp = code.get_multi_ptr<sycl::access::decorated::no>().get();
            if (isv) store_row<VB>(it, vp, cp, v + r * D, nullptr, vtab, vc + slot * row_bytes(D, VB));
            else store_row<KB>(it, vp, cp, k + r * D, kmu ? kmu + hh * D : nullptr, ktab, kc + slot * row_bytes(D, KB));
        });
    });
}

// local memory, in 4-byte words: K packed [D/2][CH], V packed [CH/2][D], the partial scores [G][2][M][CH] float, P
// [G][M][CHP] half, the row stats [G][M] x 3; Q staged as half [G][M][64] before the first chunk, over the K / V /
// score words
template <int G, int NK, int NV, bool TREE = false, bool FAST = false>
struct Slm {
    static constexpr int k = D / 2 * KS, v = CH / 2 * D, s = G * 2 * M * CH, p = G * M * CHP / 2, st = 3 * G * M;
    static constexpr int q = G * M * HALF_D / 2;
    // TREE (the reference form): P again, one row of it at a time (the others zero), after the centroids (FAST: over the
    // scores, free by then)
    static constexpr int words = (k + v + s > q ? k + v + s : q) + p + st + NK + NV + (TREE && !FAST ? p : 0);
};

// SPLIT (decode rows, at most 16 - a verify pass): the rows' keys cut at absolute positions, multiples of kbs from
// split sp0; a work-group a (block of 8 rows, head group, split), each row's partial (values unnormalized, max in log2
// units, sum) into `part` [T][Hq][ns][D + 2], merged after. A row's splits and the arithmetic in them do not depend on
// the other rows (the DPAS rows are independent, a row masks its own keys; a split with none of its keys leaves an
// empty partial the merge adds as zeros): a verify row is its one-row pass's, bit for bit.
// TREE: a draft tree's nodes, as attn.cpp's TREE (silo.h ns_mg_tq_attn_tree); FAST: attn.cpp's (round 4, the same bits)
template <int G, bool SPLIT, int KB, int VB, bool TREE = false, bool FAST = false, bool LIGHT = false>
void attn_flash(sycl::queue& queue, const float* q, const uint8_t* kc, const uint8_t* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0,
                int64_t win, float* out, int64_t kbs, int64_t sp0, int64_t ns, float* part, const float* ktab, const float* vtab,
                const int32_t* tree = nullptr, int64_t rbase = 0, int64_t pst = 0, int64_t poff = 0) {
    constexpr bool CAUSAL = true;
    constexpr int NSG = 2 * G, WG = NSG * SG;
    constexpr int NK = 1 << KB, NV = 1 << VB;
    constexpr int64_t RK = row_bytes(D, KB), RV = row_bytes(D, VB);
    using L = Slm<G, NK, NV, TREE, FAST>;
    const int64_t blocks = ((T + M - 1) / M) * (SPLIT ? ns : 1), groups = Hq / G, per_kv = Hq / Hkv;
    const int64_t qs = Hq * D;
    const float qscale = 1.0f / sycl::sqrt((float) D) * 1.4426950408889634f;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(L::words), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (blocks * groups) * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id(), tid = (int) it.get_local_id(0);
            const int hg = sgi >> 1, hd = sgi & 1;   // this sub-group's head in the group, its half of the features
            const int64_t gi = it.get_group(0), grp = gi % groups;
            const int64_t bi = gi / groups, spl = SPLIT ? bi % ns : 0, r0 = (SPLIT ? bi / ns : bi) * M;
            const int64_t h0 = grp * G, hk = h0 / per_kv;
            uint32_t* base = slm.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* kp = base;
            uint32_t* vp = kp + L::k;
            float* sp = (float*) (vp + L::v);
            half* pp = (half*) (base + (L::k + L::v + L::s > L::q ? L::k + L::v + L::s : L::q));
            float* mrow = (float*) ((uint32_t*) pp + L::p);
            float* lrow = mrow + G * M;
            float* crow = lrow + G * M;
            float* kcb = crow + G * M;
            float* vcb = kcb + NK;
            half* pm = FAST ? (half*) sp : (half*) (vcb + NV);   // TREE only (FAST: over the scores)
            half* qh = (half*) base;
            // the block's keys: from the first row's first to the last row's last (rows past T take the last valid row)
            const int64_t rl = sycl::min(r0 + M, T) - 1;
            // a row's position (its last key): TREE p0 + its depth
            auto rpos = [&](int64_t r) -> int64_t {
                const int64_t rr = sycl::min(r, T - 1);
                if constexpr (TREE) return p0 + tree[rbase + rr];
                else return p0 + rr;
            };
            // causal: to the block's last row; not (the DFlash drafter's noise block): to the pass's last row
            int64_t jend = CAUSAL ? p0 + rl + 1 : p0 + T;
            int64_t jbeg = win > 0 ? sycl::max<int64_t>(0, p0 + r0 - win + 1) : 0;
            if constexpr (TREE) {
                // the block's rows in any order of depth: the latest last, the earliest first
                jend = 0;
                jbeg = INT64_MAX;
                for (int64_t r = r0; r <= rl; ++r) {
                    const int64_t ps = rpos(r);
                    jend = sycl::max(jend, ps + 1);
                    jbeg = sycl::min(jbeg, win > 0 ? sycl::max<int64_t>(0, ps - win + 1) : (int64_t) 0);
                }
            }
            if constexpr (SPLIT) {
                // this split's keys (the block's rows mask their own)
                jbeg = sycl::max(jbeg, (sp0 + spl) * kbs);
                jend = sycl::min(jend, (sp0 + spl + 1) * kbs);
            }
            // TREE: a block of rows each on a line from the root whose nodes sit at their depths (node k at depth k: its
            // ancestors at slots p0 .. p0 + its depth, as a plain pass has them) sees the context as plain rows do - its tail
            // chunks staged once for all its rows, each masked to its own depth (the same scores and P V a row: the rows of
            // the matrix unit are independent; a key past a row's depth adds P = 0 times its value)
            bool chain = false;
            if constexpr (TREE && FAST && !LIGHT) {
                // a row a work-item, the flags through local memory
                int32_t* lf = (int32_t*) pp;   // (P is not written before the first chunk)
                if (tid < M) {
                    int ch = 1;
                    if (r0 + tid <= rl) {
                        const int64_t nr = rbase + r0 + tid;
                        const int dp = tree[nr];
                        for (int kk = 0; kk <= dp; ++kk) ch &= tree[32 + nr * 32 + kk] == kk;
                    }
                    lf[tid] = ch;
                }
                sycl::group_barrier(it.get_group());
                chain = true;
                for (int i = 0; i < M; ++i) chain = chain && lf[i] != 0;
            } else if constexpr (TREE && !LIGHT) {
                chain = true;
                for (int64_t r = r0; r <= rl; ++r) {
                    const int64_t nr = rbase + r;
                    const int dp = tree[nr];
                    for (int kk = 0; kk <= dp; ++kk) chain = chain && tree[32 + nr * 32 + kk] == kk;
                }
            }
            // FAST: the softmax lane's row (rows 4 hd .. 4 hd + 3 of its head, 4 lanes a row) - its position and first key
            const int64_t spos = FAST ? rpos(r0 + hd * 4 + lane / 4) : 0;
            const int64_t sfirst = win > 0 ? spos - win + 1 : 0;

            // ---- Q, scaled, as half: one half of the features at a time; the row stats
            for (int i = tid; i < NK + NV; i += WG) kcb[i] = i < NK ? ktab[D + i] : vtab[D + i - NK];
            for (int i = tid; i < G * M; i += WG) {
                mrow[i] = -INFINITY;
                lrow[i] = 0.0f;
            }
            jm::joint_matrix<sycl::sub_group, half, jm::use::a, M, 16, jm::layout::row_major> qa[HALF_D / 16];
            for (int hh = 0; hh < 2; ++hh) {
                for (int i = tid; i < G * M * HALF_D; i += WG) {
                    const int g = i / (M * HALF_D), r = (i / HALF_D) % M, d = i % HALF_D;
                    const int64_t row = sycl::min(r0 + r, T - 1);
                    qh[i] = (half) (q[row * qs + (h0 + g) * D + hh * HALF_D + d] * qscale);
                }
                sycl::group_barrier(it.get_group());
                if (hd == hh) {
#pragma unroll
                    for (int k = 0; k < HALF_D / 16; ++k)
                        jm::joint_matrix_load(sg, qa[k], lp(qh + (hg * M) * HALF_D + k * 16), (size_t) HALF_D);
                }
                sycl::group_barrier(it.get_group());
            }
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, M, 16> o[HALF_D / 16];
#pragma unroll
            for (int t = 0; t < HALF_D / 16; ++t) jm::joint_matrix_fill(sg, o[t], 0.0f);

            const uint8_t* kb = kc + hk * cap * RK;
            const uint8_t* vb = vc + hk * cap * RV;
            // ---- 1. a chunk's keys / values packed from the slot each of its positions reads (-1: none, zeros: masked below)
            auto stage_k = [&](int64_t j0, auto slot, uint32_t* kd) {
                for (int i = tid; i < CH * (D / 8); i += WG) {   // K: key n, features 8c .. 8c + 7 -> words [4c .. 4c + 3][n]
                    const int n = i / (D / 8), c = i % (D / 8);
                    sycl::uint4 w(0, 0, 0, 0);
                    const int64_t sl = slot(j0 + n);
                    if (sl >= 0) w = dec8<KB>(kb + sl * RK, c, kcb);
                    kd[(4 * c + 0) * KS + n] = w.x();
                    kd[(4 * c + 1) * KS + n] = w.y();
                    kd[(4 * c + 2) * KS + n] = w.z();
                    kd[(4 * c + 3) * KS + n] = w.w();
                }
            };
            auto stage_v = [&](int64_t j0, auto slot, uint32_t* vd) {
                for (int i = tid; i < (CH / 2) * (D / 8); i += WG) {   // V: keys 2p, 2p + 1, features 8c .. -> words [p][8c ..]
                    const int pr = i / (D / 8), c = i % (D / 8);
                    sycl::uint4 a(0, 0, 0, 0), b(0, 0, 0, 0);
                    const int64_t sa = slot(j0 + 2 * pr), sb = slot(j0 + 2 * pr + 1);
                    if (sa >= 0) a = dec8<VB>(vb + sa * RV, c, vcb);
                    if (sb >= 0) b = dec8<VB>(vb + sb * RV, c, vcb);
                    const uint32_t av[4] = {a.x(), a.y(), a.z(), a.w()}, bv[4] = {b.x(), b.y(), b.z(), b.w()};
                    uint32_t* dst = vd + pr * D + 8 * c;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        dst[2 * e] = (av[e] & 0xffffu) | (bv[e] << 16);
                        dst[2 * e + 1] = (av[e] >> 16) | (bv[e] & 0xffff0000u);
                    }
                }
            };
            // the block's keys: a position's own slot within [jbeg, jend)
            auto plain = [&](int64_t j) -> int64_t { return j < jend && j >= jbeg ? j % cap : -1; };
            // TREE: node (rbase + row)'s view - from p0 on, its ancestors' slots at their depths
            auto node_slot = [&](int64_t row) {
                const int dep = TREE ? tree[rbase + row] : 0;
                const int32_t* anc = TREE ? tree + 32 + (rbase + row) * 32 : nullptr;
                return [=](int64_t j) -> int64_t {
                    if (j >= jend || j < jbeg) return -1;
                    if (j < p0) return j % cap;
                    const int64_t k = j - p0;
                    return k <= dep ? (p0 + anc[k]) % cap : -1;
                };
            };
            // ---- 2. partial scores over this sub-group's features (`only` >= 0: that row's alone, into its row)
            auto scores = [&](int only, const uint32_t* kbuf) {
                const half* kph = (const half*) kbuf;
#pragma unroll
                for (int nt = 0; nt < CH / 16; ++nt) {
                    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, M, 16> s;
                    jm::joint_matrix_fill(sg, s, 0.0f);
#pragma unroll
                    for (int k = 0; k < HALF_D / 16; ++k) {
                        jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> kbm;
                        jm::joint_matrix_load(sg, kbm, lp(kph + ((hd * HALF_D + k * 16) / 2) * (KS * 2) + nt * 16 * 2), (size_t) (KS * 2));
                        jm::joint_matrix_mad(sg, s, qa[k], kbm, s);
                    }
                    if (only < 0) {
                        jm::joint_matrix_store(sg, s, lp(sp + ((hg * 2 + hd) * M) * CH + nt * 16), (size_t) CH, jm::layout::row_major);
                    } else {
                        // element e of a lane: (row e, column lane)
                        float* dst = sp + ((hg * 2 + hd) * M + only) * CH + nt * 16 + lane;
                        int e = 0;
                        jm::joint_matrix_apply(sg, s, [&](float& x) { if (e == only) *dst = x; ++e; });
                    }
                }
            };
            // chunks at absolute multiples of CH (a row's grouping the same whatever rows share its block: the decode
            // rows' exactness), keys before jbeg zeros
            for (int64_t j0 = jbeg / CH * CH; j0 < jend; j0 += CH) {
                // TREE: a chunk with positions from p0 on is staged and scored a row at a time
                const bool tail = TREE && !LIGHT && j0 + CH > p0 && !chain;
                if (!tail) {
                    stage_k(j0, plain, kp);
                    stage_v(j0, plain, vp);
                    sycl::group_barrier(it.get_group());
                    scores(-1, kp);
                } else if constexpr (FAST) {
                    // two rows a round: the second's keys in the V words (its values are staged after the softmax)
                    for (int rr = 0; rr < M && r0 + rr < T; rr += 2) {
                        const bool two = rr + 1 < M && r0 + rr + 1 < T;
                        stage_k(j0, node_slot(r0 + rr), kp);
                        if (two) stage_k(j0, node_slot(r0 + rr + 1), vp);
                        sycl::group_barrier(it.get_group());
                        scores(rr, kp);
                        if (two) scores(rr + 1, vp);
                        sycl::group_barrier(it.get_group());
                    }
                } else {
                    for (int rr = 0; rr < M && r0 + rr < T; ++rr) {
                        stage_k(j0, node_slot(r0 + rr), kp);
                        sycl::group_barrier(it.get_group());
                        scores(rr, kp);
                        sycl::group_barrier(it.get_group());
                    }
                }
                sycl::group_barrier(it.get_group());
                // ---- 3. softmax: sub-group (g, h) takes rows 4h .. 4h + 3 of head g, 4 lanes a row, CH / 4 keys a lane
                {
                    const int r = hd * 4 + lane / 4, part = lane % 4;
                    const int64_t pos = FAST ? spos : rpos(r0 + r);   // the row's position: its last key
                    const int64_t first = FAST ? sfirst : (win > 0 ? pos - win + 1 : 0);
                    const float* s0 = sp + ((hg * 2 + 0) * M + r) * CH;
                    const float* s1 = sp + ((hg * 2 + 1) * M + r) * CH;
                    float sv[CH / 4], mx = -INFINITY;
#pragma unroll
                    for (int i = 0; i < CH / 4; ++i) {
                        const int n = part * (CH / 4) + i;
                        const int64_t j = j0 + n;
                        sv[i] = (!CAUSAL || j <= pos) && j >= first && j >= jbeg && j < jend ? s0[n] + s1[n] : -INFINITY;
                        mx = sycl::fmax(mx, sv[i]);
                    }
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
                    const int si = hg * M + r;
                    const float mo = mrow[si], mn = sycl::fmax(mo, mx);
                    const float c = mn == -INFINITY ? 1.0f : sycl::exp2(mo - mn);
                    float sum = 0.0f;
                    half* prow = pp + (hg * M + r) * CHP;
#pragma unroll
                    for (int i = 0; i < CH / 4; ++i) {
                        const float pv = sv[i] == -INFINITY ? 0.0f : sycl::exp2(sv[i] - mn);
                        sum += pv;
                        prow[part * (CH / 4) + i] = (half) pv;
                    }
                    sum += sycl::permute_group_by_xor(sg, sum, 1);
                    sum += sycl::permute_group_by_xor(sg, sum, 2);
                    if (part == 0) {
                        mrow[si] = mn;
                        lrow[si] = lrow[si] * c + sum;
                        crow[si] = c;
                    }
                }
                sycl::group_barrier(it.get_group());
                // ---- 4. O = O c + P V over this sub-group's features
                {
                    const float* cr = crow + hg * M;
#pragma unroll
                    for (int t = 0; t < HALF_D / 16; ++t) {
                        int e = 0;
                        jm::joint_matrix_apply(sg, o[t], [&](float& x) { x *= cr[e]; ++e; });
                    }
                    // O += P V (P from `pr`: G M rows of CHP)
                    auto pv = [&](const half* pr, const uint32_t* vbuf) {
                        const half* vph = (const half*) vbuf;
#pragma unroll
                        for (int ks = 0; ks < CH / 16; ++ks) {
                            jm::joint_matrix<sycl::sub_group, half, jm::use::a, M, 16, jm::layout::row_major> pa;
                            jm::joint_matrix_load(sg, pa, lp(pr + (hg * M) * CHP + ks * 16), (size_t) CHP);
#pragma unroll
                            for (int t = 0; t < HALF_D / 16; ++t) {
                                jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> vbm;
                                jm::joint_matrix_load(sg, vbm, lp(vph + (ks * 16 / 2) * (D * 2) + (hd * HALF_D + t * 16) * 2), (size_t) (D * 2));
                                jm::joint_matrix_mad(sg, o[t], pa, vbm, o[t]);
                            }
                        }
                    };
                    if (!tail) {
                        pv(pp, vp);
                    } else if constexpr (FAST) {
                        // two rows a round: the second's values in the K words, its P row after the first's (the scores' words)
                        half* pm2 = pm + G * M * CHP;
                        for (int rr = 0; rr < M && r0 + rr < T; rr += 2) {
                            const bool two = rr + 1 < M && r0 + rr + 1 < T;
                            sycl::group_barrier(it.get_group());
                            stage_v(j0, node_slot(r0 + rr), vp);
                            if (two) stage_v(j0, node_slot(r0 + rr + 1), kp);
                            for (int i = tid; i < G * M * CHP; i += WG) {
                                pm[i] = (i / CHP) % M == rr ? pp[i] : (half) 0.0f;
                                if (two) pm2[i] = (i / CHP) % M == rr + 1 ? pp[i] : (half) 0.0f;
                            }
                            sycl::group_barrier(it.get_group());
                            pv(pm, vp);
                            if (two) pv(pm2, kp);
                        }
                    } else {
                        // a row at a time: its values in its ancestors' places, its P row alone (the others' rows add zeros)
                        for (int rr = 0; rr < M && r0 + rr < T; ++rr) {
                            sycl::group_barrier(it.get_group());
                            stage_v(j0, node_slot(r0 + rr), vp);
                            for (int i = tid; i < G * M * CHP; i += WG) pm[i] = (i / CHP) % M == rr ? pp[i] : (half) 0.0f;
                            sycl::group_barrier(it.get_group());
                            pv(pm, vp);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());   // the chunk's words free for the next
            }
            if constexpr (SPLIT) {
                // ---- each row's partial (an empty one when the split had none of its keys: the work-group ran no chunk)
                const float* lr = lrow + hg * M;
                const float* mr = mrow + hg * M;
                const int64_t hq = h0 + hg;
                float* scratch = sp + sgi * (M * 16);
#pragma unroll
                for (int t = 0; t < HALF_D / 16; ++t) {
                    jm::joint_matrix_store(sg, o[t], lp(scratch), (size_t) 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int r = 0; r < M; ++r) {
                        if (r0 + r >= T) break;
                        const int d = hd * HALF_D + t * 16 + lane;
                        float* pr = part + (((r0 + r) * Hq + hq) * (pst > 0 ? pst : ns) + poff + spl) * (D + 2);
                        pr[d] = scratch[r * 16 + lane];
                        if (d == 0) {
                            pr[D] = mr[r];
                            pr[D + 1] = lr[r];
                        }
                    }
                    sycl::group_barrier(sg);
                }
                return;
            }
            // ---- the rows' outputs: O / l; rows past T are not written
            const float* lr = lrow + hg * M;
            float* ob = out + r0 * qs + (h0 + hg) * D + hd * HALF_D;
            const bool whole = r0 + M <= T;
            float* scratch = sp + sgi * (M * 16);   // a tile's staging for a partial block (the chunks are done)
#pragma unroll
            for (int t = 0; t < HALF_D / 16; ++t) {
                int e = 0;
                jm::joint_matrix_apply(sg, o[t], [&](float& x) { x = lr[e] > 0.0f ? x / lr[e] : 0.0f; ++e; });
                if (whole) {
                    jm::joint_matrix_store(sg, o[t], gp(ob + t * 16), (size_t) qs, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, o[t], lp(scratch), (size_t) 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int r = 0; r < M; ++r)
                        if (r0 + r < T) ob[r * qs + t * 16 + lane] = scratch[r * 16 + lane];
                    sycl::group_barrier(sg);
                }
            }
        });
    });
}
// decode: a row's keys a split - ~512 work-groups for its own key count, a multiple of 64 (its one-row pass's choice)
constexpr int64_t KEYS_D = 64;
int64_t dec_kbs(int64_t keys, int64_t groups) {
    const int64_t want = (keys * groups + 511) / 512;
    return sycl::max<int64_t>(KEYS_D, (want + KEYS_D - 1) / KEYS_D * KEYS_D);
}
// row r's first and last + 1 key
inline int64_t row_first(int64_t pos, int64_t win) { return win > 0 ? sycl::max<int64_t>(0, pos - win + 1) : 0; }
// the key / value bits with kernels: the same, or keys and values a step or two apart (the pairs below)
#define NS_MG_TQ_PAIRS(X) X(2, 2) X(3, 3) X(4, 4) X(5, 5) X(6, 6) X(8, 8) X(8, 6) X(6, 8) X(6, 4) X(4, 6) X(5, 4) X(4, 5)

// a draft tree's pass (ns_mg_attn_tree): whether its rows' split sizes agree (then one launch: kb, from split sp0, ns of
// them), and the most splits a row needs either way (the scratch's stride a row: nsa)
struct TreePlan {
    bool same;
    int64_t kb, sp0, ns, nsa;
};
TreePlan tree_plan(int64_t T, const int32_t* dep, int64_t p0, int64_t win, int64_t groups) {
    auto pos = [&](int64_t r) { return p0 + dep[r]; };
    auto kb_of = [&](int64_t r) { const int64_t ps = pos(r); return dec_kbs(ps + 1 - row_first(ps, win), groups); };
    TreePlan pl{true, kb_of(0), 0, 0, 1};
    int64_t lo = pos(0), hi = pos(0);
    for (int64_t r = 0; r < T; ++r) {
        const int64_t ps = pos(r), kb = kb_of(r);
        pl.same = pl.same && kb == pl.kb;
        lo = sycl::min(lo, ps);
        hi = sycl::max(hi, ps);
        pl.nsa = sycl::max(pl.nsa, ps / kb - row_first(ps, win) / kb + 1);
    }
    pl.sp0 = row_first(lo, win) / pl.kb;
    pl.ns = hi / pl.kb - pl.sp0 + 1;
    if (pl.same) pl.nsa = sycl::max(pl.nsa, pl.ns);
    return pl;
}
// the splits of a decode pass merged a (row, head): attn.cpp's merge, copied
void merge(sycl::queue& q, const float* part, float* oo, int64_t rows, int64_t Hq, int64_t ns) {
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (rows * Hq) * D), sycl::range<1>(D)), [=](sycl::nd_item<1> it) {
        const int64_t rh = it.get_group(0), d = it.get_local_id(0);
        const float* pr = part + rh * ns * (D + 2);
        float mx = -INFINITY;
        for (int64_t s2 = 0; s2 < ns; ++s2) mx = sycl::fmax(mx, pr[s2 * (D + 2) + D]);
        float Ls = 0.0f, A = 0.0f;
        if (mx != -INFINITY) {
            for (int64_t s2 = 0; s2 < ns; ++s2) {
                const float e = sycl::exp2(pr[s2 * (D + 2) + D] - mx);
                Ls += pr[s2 * (D + 2) + D + 1] * e;
                A += pr[s2 * (D + 2) + d] * e;
            }
        }
        oo[rh * D + d] = Ls > 0.0f ? A / Ls : 0.0f;
    });
}
// NS_MG_ATTN_TREE=ref: attn.cpp's
bool tree_ref() {
    static const bool v = [] {
        const char* e = std::getenv("NS_MG_ATTN_TREE");
        return e && std::string(e) == "ref";
    }();
    return v;
}
}  // namespace

extern "C" {

int64_t ns_mg_tq_row_bytes(int64_t d, int bits) {
    return row_bytes(d, bits);
}

int ns_mg_tq_supported(int kb, int vb) {
#define NS_X(K, V) if (kb == K && vb == V) return 1;
    NS_MG_TQ_PAIRS(NS_X)
#undef NS_X
    return 0;
}

int ns_mg_tq_store(ns_gpu* g, int kb, int vb, const float* k, const float* v, const float* kmu, int64_t T, int64_t Hkv, int64_t cap, int64_t p0,
                   const float* ktab, const float* vtab, void* kc, void* vc) {
    NS_TRY
    if (T <= 0) return 0;
#define NS_X(K, V) if (kb == K && vb == V) { store_kv<K, V>(g->q, k, v, kmu, T, Hkv, cap, p0, ktab, vtab, (uint8_t*) kc, (uint8_t*) vc); return 0; }
    NS_MG_TQ_PAIRS(NS_X)
#undef NS_X
    return ns_fail("ns_mg_tq_store: no kernel for these keys' / values' bits");
    NS_CATCH
}

int ns_mg_tq_rotate(ns_gpu* g, float* x, int64_t n, const float* tab, int inverse) {
    NS_TRY
    if (n <= 0) return 0;
    const bool inv = inverse != 0;
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> v(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n * D), D), [=](sycl::nd_item<1> it) {
            const int64_t r = it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            float* vp = v.get_multi_ptr<sycl::access::decorated::no>().get();
            const float xv = x[r * D + lid];
            vp[lid] = inv ? xv : xv * tab[lid];
            sycl::group_barrier(it.get_group());
            fwht_wg(it, vp, lid);
            const float o = vp[lid] * INV_SQRT_D;
            x[r * D + lid] = inv ? o * tab[lid] : o;
        });
    });
    return 0;
    NS_CATCH
}

int ns_mg_tq_attn_prompt(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dh, int64_t cap,
                         int64_t p0, int64_t win, float* out, const float* ktab, const float* vtab) {
    NS_TRY
    if (!ns_mg_attn_prompt_supported(T, Hq, Hkv, Dh)) return ns_fail("ns_mg_tq_attn_prompt: more than 16 rows, heads of 128, 16 query heads a key head");
    const int64_t need = win > 0 ? sycl::min(p0 + T, win + T - 1) : p0 + T;
    if (need > cap) return ns_fail("ns_mg_tq_attn_prompt: the cache's ring is shorter than the window and the pass");
    const auto* k = (const uint8_t*) kc;
    const auto* v = (const uint8_t*) vc;
#define NS_X(K, V) if (kb == K && vb == V) { attn_flash<16, false, K, V>(g->q, q, k, v, T, Hq, Hkv, cap, p0, win, out, 0, 0, 1, nullptr, ktab, vtab); return 0; }
    NS_MG_TQ_PAIRS(NS_X)
#undef NS_X
    return ns_fail("ns_mg_tq_attn_prompt: no kernel for these keys' / values' bits");
    NS_CATCH
}

int ns_mg_tq_attn_decode(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dh, int64_t cap,
                         int64_t p0, int64_t win, float* out, float* scratch, const float* ktab, const float* vtab) {
    NS_TRY
    if (!ns_mg_attn_decode_supported(T, Hq, Hkv, Dh)) return ns_fail("ns_mg_tq_attn_decode: 1..16 rows, heads of 128, 16 query heads a key head");
    if (!scratch) return ns_fail("ns_mg_tq_attn_decode: no scratch");
    if (!ns_mg_tq_supported(kb, vb)) return ns_fail("ns_mg_tq_attn_decode: no kernel for these keys' / values' bits");
    const auto* k = (const uint8_t*) kc;
    const auto* v = (const uint8_t*) vc;
    const int64_t groups = Hq / 16;
    // attn.cpp's ns_mg_attn_decode: the rows' split sizes; one launch when they agree, else a row at a time
    auto kb_of = [&](int64_t r) { const int64_t pos = p0 + r; return dec_kbs(pos + 1 - row_first(pos, win), groups); };
    const int64_t kb0 = kb_of(0);
    bool same = true;
    for (int64_t r = 1; r < T; ++r) same = same && kb_of(r) == kb0;
    auto launch = [&](const float* qq, int64_t rows, int64_t pp, float* oo, float* part, int64_t kbs) {
        const int64_t sp0 = row_first(pp, win) / kbs, ns = (pp + rows - 1) / kbs - sp0 + 1;
#define NS_X(K, V) if (kb == K && vb == V) attn_flash<16, true, K, V>(g->q, qq, k, v, rows, Hq, Hkv, cap, pp, win, oo, kbs, sp0, ns, part, ktab, vtab);
        NS_MG_TQ_PAIRS(NS_X)
#undef NS_X
        merge(g->q, part, oo, rows, Hq, ns);
    };
    if (same) {
        launch(q, T, p0, out, scratch, kb0);
    } else {
        const int64_t nsa = ns_mg_attn_decode_scratch(T, Hq, Hkv, Dh, p0, win) / (T * Hq * (D + 2));
        for (int64_t r = 0; r < T; ++r) launch(q + r * Hq * D, 1, p0 + r, out + r * Hq * D, scratch + r * Hq * nsa * (D + 2), kb_of(r));
    }
    return 0;
    NS_CATCH
}

// a draft tree's pass (the same bits as ns_mg_tq_attn_tree_ref's) for 8-bit keys and values (tq8, the default): attn.cpp's
// tree_flash<true>; other widths and NS_MG_ATTN_TREE=ref: the reference
int ns_mg_tq_attn_tree(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dh, int64_t cap,
                       int64_t p0, int64_t win, float* out, float* scratch, const float* ktab, const float* vtab, const int32_t* dep, const int32_t* tree) {
    if (tree_ref() || kb != 8 || vb != 8)
        return ns_mg_tq_attn_tree_ref(g, kb, vb, q, kc, vc, T, Hq, Hkv, Dh, cap, p0, win, out, scratch, ktab, vtab, dep, tree);
    NS_TRY
    if (T < 1 || T > 32 || Dh != D || Hkv <= 0 || Hq != 16 * Hkv) return ns_fail("ns_mg_tq_attn_tree: 1..32 rows, heads of 128, 16 query heads a key head");
    if (!scratch || !dep || !tree) return ns_fail("ns_mg_tq_attn_tree: no scratch or no tree");
    const TreePlan pl = tree_plan(T, dep, p0, win, Hq / 16);
    {
        // attn.cpp's tree_flash<true>: the splits before the one holding p0 on TREE LIGHT (the tail compiled out), the rest
        // on TREE FAST
        const auto* k = (const uint8_t*) kc;
        const auto* v = (const uint8_t*) vc;
        auto launch = [&](const float* qq, int64_t rows, float* part, int64_t kbs, int64_t sp0, int64_t ns, int64_t rbase) {
            const int64_t spc = sycl::clamp<int64_t>(p0 / kbs, sp0, sp0 + ns), spt = spc - sp0 >= 8 ? spc : sp0;
            if (spt > sp0)
                attn_flash<16, true, 8, 8, true, true, true>(g->q, qq, k, v, rows, Hq, Hkv, cap, p0, win, nullptr, kbs, sp0, spt - sp0, part, ktab, vtab, tree, rbase, ns, 0);
            if (sp0 + ns > spt)
                attn_flash<16, true, 8, 8, true, true>(g->q, qq, k, v, rows, Hq, Hkv, cap, p0, win, nullptr, kbs, spt, sp0 + ns - spt, part, ktab, vtab, tree, rbase, ns,
                                                       spt - sp0);
        };
        if (pl.same) {
            launch(q, T, scratch, pl.kb, pl.sp0, pl.ns, 0);
            merge(g->q, scratch, out, T, Hq, pl.ns);
        } else {
            for (int64_t r = 0; r < T; ++r) {
                const int64_t ps = p0 + dep[r], kbs = dec_kbs(ps + 1 - row_first(ps, win), Hq / 16), sp0 = row_first(ps, win) / kbs, ns = ps / kbs - sp0 + 1;
                float* part = scratch + r * Hq * pl.nsa * (D + 2);
                launch(q + r * Hq * D, 1, part, kbs, sp0, ns, r);
                merge(g->q, part, out + r * Hq * D, 1, Hq, ns);
            }
        }
    }
    return 0;
    NS_CATCH
}

int ns_mg_tq_attn_tree_ref(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t Dh,
                           int64_t cap, int64_t p0, int64_t win, float* out, float* scratch, const float* ktab, const float* vtab, const int32_t* dep,
                           const int32_t* tree) {
    NS_TRY
    if (T < 1 || T > 32 || Dh != D || Hkv <= 0 || Hq != 16 * Hkv) return ns_fail("ns_mg_tq_attn_tree_ref: 1..32 rows, heads of 128, 16 query heads a key head");
    if (!scratch || !dep || !tree) return ns_fail("ns_mg_tq_attn_tree_ref: no scratch or no tree");
    if (!ns_mg_tq_supported(kb, vb)) return ns_fail("ns_mg_tq_attn_tree_ref: no kernel for these keys' / values' bits");
    const auto* k = (const uint8_t*) kc;
    const auto* v = (const uint8_t*) vc;
    // attn.cpp's ns_mg_attn_tree
    const TreePlan pl = tree_plan(T, dep, p0, win, Hq / 16);
    auto launch = [&](const float* qq, int64_t rows, float* oo, float* part, int64_t kbs, int64_t sp0, int64_t ns, int64_t rbase) {
#define NS_X(K, V) if (kb == K && vb == V) attn_flash<16, true, K, V, true>(g->q, qq, k, v, rows, Hq, Hkv, cap, p0, win, oo, kbs, sp0, ns, part, ktab, vtab, tree, rbase);
        NS_MG_TQ_PAIRS(NS_X)
#undef NS_X
        merge(g->q, part, oo, rows, Hq, ns);
    };
    if (pl.same) {
        launch(q, T, out, scratch, pl.kb, pl.sp0, pl.ns, 0);
    } else {
        for (int64_t r = 0; r < T; ++r) {
            const int64_t ps = p0 + dep[r], kbs = dec_kbs(ps + 1 - row_first(ps, win), Hq / 16), sp0 = row_first(ps, win) / kbs, ns = ps / kbs - sp0 + 1;
            launch(q + r * Hq * D, 1, out + r * Hq * D, scratch + r * Hq * pl.nsa * (D + 2), kbs, sp0, ns, r);
        }
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
