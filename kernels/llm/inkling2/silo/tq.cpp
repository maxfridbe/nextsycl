// tq.cpp: the inkling2 silo's TurboQuant caches (silo.h "TurboQuant caches"; the design and the layout are
// crates/kvquant's and docs/kv-quant.md's) for the full-attention slots: a key or value of 128 rotated by a randomized
// Hadamard transform, each coordinate quantized with the Lloyd-Max codebook of its distribution (2-6 or 8 bits), one
// float32 scale a row. Attention reads the codes as the scale times a centroid in the rotated space: queries rotated by
// the keys' rotation, the values' weighted sums made in the values' rotated space and rotated back. Both attention kernels
// are copies of this silo's own (attn.cpp's split decode attention, pattn.cpp's XMX flash attention for prompt rows)
// whose only change is the staging of a cached row (codes decoded instead of halves read); the decode copy also rotates
// its queries and its partial sums back itself (a sub-group's 128 values in local memory), the prompt copy takes rotated
// queries and leaves its output rotated (ns_ink2s_tq_rotate before and after). Every loop has its arguments' bound.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cmath>
#include <cstdint>

namespace {
namespace jm = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;
constexpr int D = 128, SG = 16;
constexpr float INV_SQRT_D = 0.08838834764831845f;   // 1 / sqrt(128)

// a row's bytes: D x bits / 8 of codes (groups of 16 coordinates, a group's 16 x bits bits little-endian as `bits`
// 2-byte words), then the float32 scale
constexpr int64_t row_bytes(int64_t d, int b) { return d * b / 8 + 4; }

// features 8c .. 8c + 7 of a row (its group c / 2, that group's half c % 2) decoded to halves, packed two to a word
// (the order a uint4 load of 8 halves has); cb: the role's centroids
template <int B>
inline sycl::uint4 dec8(const uint8_t* row, int c, const float* cb) {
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

// the Walsh-Hadamard transform of v [128] in local memory by a work-group of 128 (D / 2 work-items a butterfly each a step; all reach each barrier)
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
inline void store_row(sycl::nd_item<1>& it, float* v, uint8_t* code, const float* x, const float* tab, uint8_t* row) {
    const int lid = (int) it.get_local_id(0);
    v[lid] = x[lid] * tab[lid];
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
void store_kv(sycl::queue& q, const float* k, const float* v, int64_t T, int64_t Hkv, int64_t cap, int64_t p0, const float* ktab, const float* vtab,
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
            if (isv) store_row<VB>(it, vp, cp, v + r * D, vtab, vc + slot * row_bytes(D, VB));
            else store_row<KB>(it, vp, cp, k + r * D, ktab, kc + slot * row_bytes(D, KB));
        });
    });
}

// ---- decode attention over quantized caches: attn.cpp's attn_part (without the block form), copied; the staging
// decodes a split's rows. q rotated by the keys' rotation already (ns_ink2s_tq_rotate); the partial sums stay in the
// values' rotated space (ns_ink2s_tq_merge_gate_xq rotates the merged rows back)
constexpr int KBK = 64, G = 3, DL = D / SG;

template <int KB, int VB>
void attn_part(sycl::queue& qu, const float* qp, const uint8_t* kc, const uint8_t* vc, const float* r, const float* relb, int64_t E, int64_t R, float* part,
               int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0, int64_t win, float scale, int64_t s0, int64_t ns, const float* ktab,
               const float* vtab) {
    constexpr int WG = G * SG;
    constexpr int NK = 1 << KB, NV = 1 << VB;
    constexpr int64_t RK = row_bytes(D, KB), RV = row_bytes(D, VB);
    qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> ks(sycl::range<1>((size_t) KBK * D), h);
        sycl::local_accessor<half, 1> vs(sycl::range<1>((size_t) KBK * D), h);
        sycl::local_accessor<float, 1> qs(sycl::range<1>((size_t) G * (D + SG + KBK)), h);
        // the centroids
        sycl::local_accessor<float, 1> tb(sycl::range<1>((size_t) (NK + NV)), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * Hkv * ns) * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int tid = (int) it.get_local_id(0);
            int64_t gi = it.get_group(0);
            const int64_t sp = gi % ns;
            gi /= ns;
            const int64_t hk = gi % Hkv, rr = gi / Hkv, hq = hk * G + sgi;
            const int64_t pos = p0 + rr;
            const int64_t first = win > 0 ? sycl::max<int64_t>(0, pos + 1 - win) : 0, end = pos + 1;
            const int64_t lo = sycl::max<int64_t>(first, (s0 + sp) * KBK), hi = sycl::min<int64_t>(end, (s0 + sp + 1) * KBK);
            const int64_t nk = hi > lo ? hi - lo : 0;
            float* tab = tb.get_multi_ptr<sycl::access::decorated::no>().get();
            for (int i = tid; i < NK + NV; i += WG) tab[i] = i < NK ? ktab[D + i] : vtab[D + i - NK];
            const float* kcb = tab;
            const float* vcb = kcb + NK;
            float* qx = qs.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (D + SG + KBK);
            float* rx = qx + D;
            float* px = rx + SG;
            sycl::group_barrier(it.get_group());   // the centroids in place
#pragma unroll
            for (int i = 0; i < DL; ++i) qx[lane * DL + i] = qp[(rr * Hq + hq) * D + lane * DL + i] * scale;
            rx[lane] = lane < R && r ? r[(rr * Hq + hq) * R + lane] : 0.0f;
            // the split's keys and values decoded into local memory: a sub-group a key at a time, its lanes 8 dims each
            {
                const int64_t s0k = lo % cap;
                const int nki = (int) nk;
                for (int jj = sgi; jj < nki; jj += G) {
                    int64_t slot = s0k + jj;
                    if (slot >= cap) slot -= cap;
                    ((sycl::uint4*) (ks.get_multi_ptr<sycl::access::decorated::no>().get() + jj * D))[lane] = dec8<KB>(kc + (hk * cap + slot) * RK, lane, kcb);
                    ((sycl::uint4*) (vs.get_multi_ptr<sycl::access::decorated::no>().get() + jj * D))[lane] = dec8<VB>(vc + (hk * cap + slot) * RV, lane, vcb);
                }
            }
            sycl::group_barrier(it.get_group());
            const half* kp = ks.get_multi_ptr<sycl::access::decorated::no>().get();
            const half* vp = vs.get_multi_ptr<sycl::access::decorated::no>().get();
            constexpr int PK = KBK / SG;
            float lg[PK];
            float m = -INFINITY;
#pragma unroll
            for (int u = 0; u < PK; ++u) {
                const int jj = lane + u * SG;
                float v = -INFINITY;
                if (jj < nk) {
                    float dot = 0.0f;
#pragma unroll
                    for (int c = 0; c < SG; ++c) {
                        const int ci = (c + lane) & (SG - 1);
                        const sycl::vec<half, 8> kv8 = *(const sycl::vec<half, 8>*) (kp + jj * D + ci * DL);
#pragma unroll
                        for (int i = 0; i < DL; ++i) dot = sycl::fma(qx[ci * DL + i], (float) kv8[i], dot);
                    }
                    const int64_t d = pos - (lo + jj);
                    if (d >= 0 && d < E) {
                        for (int i = 0; i < R; ++i) dot = sycl::fma(rx[i], relb[d * R + i], dot);
                    }
                    v = dot;
                }
                lg[u] = v;
                m = sycl::fmax(m, v);
            }
            m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < PK; ++u) {
                const float p = nk > 0 && lane + u * SG < nk ? sycl::exp(lg[u] - m) : 0.0f;
                px[lane + u * SG] = p;
                s += p;
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            sycl::group_barrier(sg);
            float acc[DL];
#pragma unroll
            for (int i = 0; i < DL; ++i) acc[i] = 0.0f;
            for (int64_t jj = 0; jj < nk; ++jj) {
                const float p = px[jj];
                const sycl::vec<half, 8> vv = *(const sycl::vec<half, 8>*) (vp + jj * D + lane * DL);
#pragma unroll
                for (int i = 0; i < DL; ++i) acc[i] = sycl::fma(p, (float) vv[i], acc[i]);
            }
            float* pp = part + ((rr * Hq + hq) * ns + sp) * (D + 2);
#pragma unroll
            for (int i = 0; i < DL; ++i) pp[lane * DL + i] = acc[i];
            if (lane == 0) {
                pp[D] = m;
                pp[D + 1] = s;
            }
        });
    });
}

// ---- prompt attention over quantized caches: pattn.cpp's attn_flash, copied; the chunk's staging decodes its rows.
// q rotated by the keys' rotation already (scaled here as there), out left in the values' rotated space.
constexpr int HALF_D = 64, M = 8, CH = 16, CHP = CH + 8, KS = CH, RB = 16;
constexpr float LOG2E = 1.4426950408889634f;

template <typename T>
inline auto lp(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}
template <typename T>
inline auto gp(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

template <int NK, int NV>
struct Slm {
    static constexpr int k = D / 2 * KS, v = CH / 2 * D, s = G * 2 * M * CH, p = G * M * CHP / 2, st = 3 * G * M, rv = G * M * RB;
    static constexpr int q = G * M * HALF_D / 2;
    static constexpr int cb = NK + NV;
    static constexpr int words = (k + v + s > q ? k + v + s : q) + p + st + rv + cb;
};

template <int KB, int VB>
void attn_flash(sycl::queue& queue, const float* q, const uint8_t* kc, const uint8_t* vc, const float* r, const float* relb, int64_t E, int64_t R,
                const float* sink, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0, int64_t win, float* out, const float* ktab,
                const float* vtab) {
    constexpr int NSG = 2 * G, WG = NSG * SG;
    constexpr int NK = 1 << KB, NV = 1 << VB;
    constexpr int64_t RK = row_bytes(D, KB), RV = row_bytes(D, VB);
    using L = Slm<NK, NV>;
    const int64_t blocks = (T + M - 1) / M, groups = Hq / G, per_kv = Hq / Hkv;
    const int64_t qs = Hq * D;
    const float qscale = 1.0f / sycl::sqrt((float) D) * LOG2E;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(L::words), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (blocks * groups) * WG), sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id(), tid = (int) it.get_local_id(0);
            const int hg = sgi >> 1, hd = sgi & 1;
            const int64_t gi = it.get_group(0), grp = gi % groups;
            const int64_t r0 = (gi / groups) * M;
            const int64_t h0 = grp * G, hk = h0 / per_kv;
            uint32_t* base = slm.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* kp = base;
            uint32_t* vp = kp + L::k;
            float* sp = (float*) (vp + L::v);
            half* pp = (half*) (base + (L::k + L::v + L::s > L::q ? L::k + L::v + L::s : L::q));
            float* mrow = (float*) ((uint32_t*) pp + L::p);
            float* lrow = mrow + G * M;
            float* crow = lrow + G * M;
            float* rrow = crow + G * M;
            float* kcb = rrow + G * M * RB;
            float* vcb = kcb + NK;
            half* qh = (half*) base;
            const int64_t rl = sycl::min(r0 + M, T) - 1;
            const int64_t jend = p0 + rl + 1;
            const int64_t jbeg = win > 0 ? sycl::max<int64_t>(0, p0 + r0 - win + 1) : 0;

            for (int i = tid; i < NK + NV; i += WG) kcb[i] = i < NK ? ktab[D + i] : vtab[D + i - NK];
            for (int i = tid; i < G * M; i += WG) {
                const int g = i / M, rr = i % M;
                const int64_t row = sycl::min(r0 + rr, T - 1);
                mrow[i] = sink[row * Hq + h0 + g] * LOG2E;
                lrow[i] = 1.0f;
            }
            for (int i = tid; i < G * M * RB; i += WG) {
                const int g = i / (M * RB), rr = (i / RB) % M, k = i % RB;
                const int64_t row = sycl::min(r0 + rr, T - 1);
                rrow[i] = k < R ? r[(row * Hq + h0 + g) * R + k] * LOG2E : 0.0f;
            }
            jm::joint_matrix<sycl::sub_group, half, jm::use::a, M, 16, jm::layout::row_major> qa[HALF_D / 16];
            for (int hh = 0; hh < 2; ++hh) {
                for (int i = tid; i < G * M * HALF_D; i += WG) {
                    const int g = i / (M * HALF_D), rr = (i / HALF_D) % M, d = i % HALF_D;
                    const int64_t row = sycl::min(r0 + rr, T - 1);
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
            for (int64_t j0 = jbeg / CH * CH; j0 < jend; j0 += CH) {
                // ---- 1. the chunk's keys decoded and packed (keys outside the block's range are zeros: masked below)
                for (int i = tid; i < CH * (D / 8); i += WG) {
                    const int n = i / (D / 8), c = i % (D / 8);
                    sycl::uint4 w(0, 0, 0, 0);
                    if (j0 + n < jend && j0 + n >= jbeg) w = dec8<KB>(kb + ((j0 + n) % cap) * RK, c, kcb);
                    kp[(4 * c + 0) * KS + n] = w.x();
                    kp[(4 * c + 1) * KS + n] = w.y();
                    kp[(4 * c + 2) * KS + n] = w.z();
                    kp[(4 * c + 3) * KS + n] = w.w();
                }
                for (int i = tid; i < (CH / 2) * (D / 8); i += WG) {
                    const int pr = i / (D / 8), c = i % (D / 8);
                    sycl::uint4 a(0, 0, 0, 0), b(0, 0, 0, 0);
                    if (j0 + 2 * pr < jend && j0 + 2 * pr >= jbeg) a = dec8<VB>(vb + ((j0 + 2 * pr) % cap) * RV, c, vcb);
                    if (j0 + 2 * pr + 1 < jend && j0 + 2 * pr + 1 >= jbeg) b = dec8<VB>(vb + ((j0 + 2 * pr + 1) % cap) * RV, c, vcb);
                    const uint32_t av[4] = {a.x(), a.y(), a.z(), a.w()}, bv[4] = {b.x(), b.y(), b.z(), b.w()};
                    uint32_t* dst = vp + pr * D + 8 * c;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        dst[2 * e] = (av[e] & 0xffffu) | (bv[e] << 16);
                        dst[2 * e + 1] = (av[e] >> 16) | (bv[e] & 0xffff0000u);
                    }
                }
                sycl::group_barrier(it.get_group());
                const half* kph = (const half*) kp;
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
                    jm::joint_matrix_store(sg, s, lp(sp + ((hg * 2 + hd) * M) * CH + nt * 16), (size_t) CH, jm::layout::row_major);
                }
                sycl::group_barrier(it.get_group());
                {
                    const int rr = hd * 4 + lane / 4, part = lane % 4;
                    const int64_t pos = p0 + sycl::min(r0 + rr, T - 1);
                    const int64_t first = win > 0 ? pos - win + 1 : 0;
                    const float* s0 = sp + ((hg * 2 + 0) * M + rr) * CH;
                    const float* s1 = sp + ((hg * 2 + 1) * M + rr) * CH;
                    const float* rv = rrow + (hg * M + rr) * RB;
                    float sv[CH / 4], mx = -INFINITY;
#pragma unroll
                    for (int i = 0; i < CH / 4; ++i) {
                        const int n = part * (CH / 4) + i;
                        const int64_t j = j0 + n;
                        const bool ok = j <= pos && j >= first && j >= jbeg && j < jend;
                        float bias = 0.0f;
                        const int64_t d = pos - j;
                        if (ok && d < E) {
                            const float* rb = relb + d * R;
#pragma unroll
                            for (int k = 0; k < RB; ++k)
                                if (k < R) bias += rv[k] * rb[k];
                        }
                        sv[i] = ok ? s0[n] + s1[n] + bias : -INFINITY;
                        mx = sycl::fmax(mx, sv[i]);
                    }
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
                    mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
                    const int si = hg * M + rr;
                    const float mo = mrow[si], mn = sycl::fmax(mo, mx);
                    const float c = sycl::exp2(mo - mn);
                    float sum = 0.0f;
                    half* prow = pp + (hg * M + rr) * CHP;
#pragma unroll
                    for (int i = 0; i < CH / 4; ++i) {
                        const float pv = sv[i] == -INFINITY ? 0.0f : sycl::exp2(sv[i] - mn);
                        sum += pv;
                        prow[part * (CH / 4) + i] = (half) pv;
                    }
                    sum += sycl::permute_group_by_xor(sg, sum, 1);
                    sum += sycl::permute_group_by_xor(sg, sum, 2);
                    sycl::group_barrier(sg);
                    if (part == 0) {
                        mrow[si] = mn;
                        lrow[si] = lrow[si] * c + sum;
                        crow[si] = c;
                    }
                }
                sycl::group_barrier(it.get_group());
                {
                    const float* cr = crow + hg * M;
#pragma unroll
                    for (int t = 0; t < HALF_D / 16; ++t) {
                        int e = 0;
                        jm::joint_matrix_apply(sg, o[t], [&](float& x) { x *= cr[e]; ++e; });
                    }
                    const half* vph = (const half*) vp;
#pragma unroll
                    for (int ks = 0; ks < CH / 16; ++ks) {
                        jm::joint_matrix<sycl::sub_group, half, jm::use::a, M, 16, jm::layout::row_major> pa;
                        jm::joint_matrix_load(sg, pa, lp(pp + (hg * M) * CHP + ks * 16), (size_t) CHP);
#pragma unroll
                        for (int t = 0; t < HALF_D / 16; ++t) {
                            jm::joint_matrix<sycl::sub_group, half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> vbm;
                            jm::joint_matrix_load(sg, vbm, lp(vph + (ks * 16 / 2) * (D * 2) + (hd * HALF_D + t * 16) * 2), (size_t) (D * 2));
                            jm::joint_matrix_mad(sg, o[t], pa, vbm, o[t]);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            const float* lr = lrow + hg * M;
            float* ob = out + r0 * qs + (h0 + hg) * D + hd * HALF_D;
            const bool whole = r0 + M <= T;
            float* scratch = sp + sgi * (M * 16);
#pragma unroll
            for (int t = 0; t < HALF_D / 16; ++t) {
                int e = 0;
                jm::joint_matrix_apply(sg, o[t], [&](float& x) { x = lr[e] > 0.0f ? x / lr[e] : 0.0f; ++e; });
                if (whole) {
                    jm::joint_matrix_store(sg, o[t], gp(ob + t * 16), (size_t) qs, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, o[t], lp(scratch), (size_t) 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int rr = 0; rr < M; ++rr)
                        if (r0 + rr < T) ob[rr * qs + t * 16 + lane] = scratch[rr * 16 + lane];
                    sycl::group_barrier(sg);
                }
            }
        });
    });
}

// dec.cpp's Q8_0 rounding of a block of 32 and the layout of ns_ink2s_xq (copied)
inline size_t align256(size_t n) { return (n + 255) / 256 * 256; }
inline void quant_block(sycl::sub_group sg, int lane, const float* x, int8_t* q, float* d) {
    const float a = x[lane * 2], b = x[lane * 2 + 1];
    const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(a), sycl::fabs(b)), sycl::maximum<float>());
    const float dd = amax / 127.0f;
    const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
    q[lane * 2] = (int8_t) sycl::round(a * id);
    q[lane * 2 + 1] = (int8_t) sycl::round(b * id);
    if (lane == 0) *d = (float) half(dd);
}

// the key / value bits with kernels: the same, or keys and values a step or two apart (the pairs below)
#define NS_INK2_TQ_PAIRS(X) X(2, 2) X(3, 3) X(4, 4) X(5, 5) X(6, 6) X(8, 8) X(8, 6) X(6, 8) X(6, 4) X(4, 6) X(5, 4) X(4, 5)
}  // namespace

extern "C" {

int64_t ns_ink2s_tq_row_bytes(int64_t d, int bits) {
    return row_bytes(d, bits);
}

int ns_ink2s_tq_supported(int kb, int vb) {
#define NS_X(K, V) if (kb == K && vb == V) return 1;
    NS_INK2_TQ_PAIRS(NS_X)
#undef NS_X
    return 0;
}

int ns_ink2s_tq_store(ns_gpu* g, int kb, int vb, const float* k, const float* v, int64_t T, int64_t Hkv, int64_t cap, int64_t p0, const float* ktab,
                      const float* vtab, void* kc, void* vc) {
    NS_TRY
    if (T <= 0) return 0;
#define NS_X(K, V) if (kb == K && vb == V) { store_kv<K, V>(g->q, k, v, T, Hkv, cap, p0, ktab, vtab, (uint8_t*) kc, (uint8_t*) vc); return 0; }
    NS_INK2_TQ_PAIRS(NS_X)
#undef NS_X
    return ns_fail("ns_ink2s_tq_store: no kernel for these keys' / values' bits");
    NS_CATCH
}

int ns_ink2s_tq_rotate(ns_gpu* g, float* x, int64_t n, const float* tab, int inverse) {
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

int ns_ink2s_tq_attn_part(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, const float* r, const float* relb, int64_t E, int64_t R,
                          float* part, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0, int64_t win, float scale, const float* ktab,
                          const float* vtab) {
    NS_TRY
    if (Hq != G * Hkv || R > SG || T < 1 || T > 16) return ns_fail("ns_ink2s_tq_attn_part: 3 query heads a key head, a bias of at most 16, 1..16 rows");
    const int64_t lo = win > 0 ? (p0 + 1 - win > 0 ? p0 + 1 - win : 0) : 0, hi = p0 + T;
    const int64_t s0 = lo / KBK, ns = (hi - 1) / KBK - s0 + 1;
    if (ns != ns_ink2s_attn_splits(T, p0, win)) return ns_fail("ns_ink2s_tq_attn_part: the splits are not attn.cpp's");
#define NS_X(K, V) \
    if (kb == K && vb == V) { \
        attn_part<K, V>(g->q, q, (const uint8_t*) kc, (const uint8_t*) vc, r, relb, E, R, part, T, Hq, Hkv, cap, p0, win, scale, s0, ns, ktab, vtab); \
        return 0; \
    }
    NS_INK2_TQ_PAIRS(NS_X)
#undef NS_X
    return ns_fail("ns_ink2s_tq_attn_part: no kernel for these keys' / values' bits");
    NS_CATCH
}

int ns_ink2s_tq_merge_gate_xq(ns_gpu* g, const float* part, const float* sink, const float* gate, float* out, void* xq, int64_t T, int64_t Hq, int64_t ns,
                              const float* vtab) {
    NS_TRY
    if (T <= 0) return 0;
    const int64_t n = Hq * D;
    // dec.cpp's ns_ink2s_merge_gate_xq (a work-group a row and head: its splits merged in order with the sink), the
    // merged row rotated back from the values' rotation before the gate and the quantization
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> vals(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * Hq) * D), sycl::range<1>(D)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int64_t rh = it.get_group(0), t = rh / Hq, hq = rh % Hq;
            const int dd = (int) it.get_local_id(0);
            float* vp = vals.get_multi_ptr<sycl::access::decorated::no>().get();
            const float* pp = part + rh * ns * (D + 2);
            const float sk = sink ? sink[rh] : -INFINITY;
            float M = sk;
            for (int64_t i = 0; i < ns; ++i) M = sycl::fmax(M, pp[i * (D + 2) + D]);
            float S = sink ? sycl::exp(sk - M) : 0.0f, A = 0.0f;
            for (int64_t i = 0; i < ns; ++i) {
                const float c = sycl::exp(pp[i * (D + 2) + D] - M);
                S += pp[i * (D + 2) + D + 1] * c;
                A += pp[i * (D + 2) + dd] * c;
            }
            vp[dd] = A / S;
            sycl::group_barrier(it.get_group());
            fwht_wg(it, vp, dd);
            const int64_t at = t * n + hq * D + dd;
            const float x = vp[dd] * INV_SQRT_D * vtab[dd];
            const float y = gate ? x * (1.0f / (1.0f + sycl::exp(-gate[at]))) : x;
            out[at] = y;
            sycl::group_barrier(it.get_group());
            vp[dd] = y;
            sycl::group_barrier(it.get_group());
            auto sg = it.get_sub_group();
            const int sgi = (int) sg.get_group_linear_id();
            if (sgi < D / 32) {
                quant_block(sg, (int) sg.get_local_linear_id(), vp + sgi * 32, (int8_t*) xq + t * n + hq * D + sgi * 32,
                            (float*) ((uint8_t*) xq + align256((size_t) (T * n))) + t * (n / 32) + hq * 4 + sgi);
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_ink2s_tq_attn_prompt(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, const float* r, const float* relb, int64_t E, int64_t R,
                            const float* sink, float* out, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0, int64_t win, const float* ktab,
                            const float* vtab) {
    NS_TRY
    if (!ns_ink2s_attn_prompt_supported(Hq, Hkv, D, R) || T < 1) return ns_fail("ns_ink2s_tq_attn_prompt: heads of 128, 3 query heads a key head, a bias of 1..16");
    const int64_t need = win > 0 ? sycl::min(p0 + T, win + T - 1) : p0 + T;
    if (need > cap) return ns_fail("ns_ink2s_tq_attn_prompt: the cache's ring is shorter than the window and the pass");
#define NS_X(K, V) \
    if (kb == K && vb == V) { \
        attn_flash<K, V>(g->q, q, (const uint8_t*) kc, (const uint8_t*) vc, r, relb, E, R, sink, T, Hq, Hkv, cap, p0, win, out, ktab, vtab); \
        return 0; \
    }
    NS_INK2_TQ_PAIRS(NS_X)
#undef NS_X
    return ns_fail("ns_ink2s_tq_attn_prompt: no kernel for these keys' / values' bits");
    NS_CATCH
}

}  // extern "C"
