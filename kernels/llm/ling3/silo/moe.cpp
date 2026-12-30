// moe.cpp: the ling3 silo's routed-expert products for a decode pass, in ggml's own row types (bartowski's IQ1_M: gate IQ1_M
// or IQ3_XXS; up IQ1_M, IQ2_XS, IQ2_S or IQ3_XXS; down IQ1_M, IQ2_XS, IQ2_XXS or IQ3_XXS) on float32 activations. Copied
// from the minimaxm3 silo (moe.cpp: a 256-value block is 32 groups of 8, lane g of a sub-group makes group g of each block,
// the lanes' sums reduced at the end; ggml's dequantize_row_* formulas) and changed for this model: the gate and up matrices
// of an expert may be of two types (each with its own table in local memory), the activation is Ling's SwiGLU with the
// per-layer clamp, and IQ2_XS is added. One launch takes every expert of an entry list (the experts in VRAM at once).
// Q4_K is for Ling-3.3's DSpark drafter (its experts' gate and up, and the down of its first two layers: engine/dspark.rs).
#include "ns.h"
#include "ns_internal.hpp"
#include "l3s.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "ns_gguf.h"

namespace {

enum : int { T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ2_S = 22, T_IQ1_M = 29 };

constexpr int sb_bytes(int type) {
    switch (type) {
        case T_IQ2_XXS: return 66;
        case T_IQ2_S: return 82;
        case T_IQ3_XXS: return 98;
        case T_IQ2_XS: return 74;
        case T_IQ1_M: return 56;
        case T_Q4_K: return 144;
        case T_Q5_K: return 176;
        case T_Q6_K: return 210;
        default: return 0;
    }
}

// Blocks may be 2-byte aligned. Small global loads are a message each on Xe2 (a lane of a sub-group reads in step with the others): a lane's bytes come from one or two
// word loads, then shifts (Strata's lesson: check the loads first). ld32 is a word at any 2-byte address; ld8w the 8 bytes at one, as two words; the words beyond a block stay
// inside the allocation (matrices are padded by 64 bytes, experts sit in 256-byte slots).
inline uint32_t ld32(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    if (a & 2) {
        const sycl::uint2 v = *reinterpret_cast<const sycl::uint2*>(q);
        return (v.x() >> 16) | (v.y() << 16);
    }
    return q[0];
}
inline uint32_t ld16(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return (*reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3)) >> (8 * (a & 3))) & 0xffffu;
}
inline void ld8w(const uint8_t* p, uint32_t& lo, uint32_t& hi) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const sycl::uint2 v = *reinterpret_cast<const sycl::uint2*>(a & ~uintptr_t(3));
    if (a & 2) {
        const uint32_t x = *reinterpret_cast<const uint32_t*>((a & ~uintptr_t(3)) + 8);
        lo = (v.x() >> 16) | (v.y() << 16);
        hi = (v.y() >> 16) | (x << 16);
    } else {
        lo = v.x();
        hi = v.y();
    }
}
inline float h2f16(uint32_t h) { return (float) sycl::bit_cast<sycl::half>((uint16_t) (h & 0xffffu)); }
inline float h2f(const uint8_t* p) { return h2f16(ld16(p)); }
inline uint32_t ksign(uint32_t x) { x &= 127u; return x | ((sycl::popcount(x) & 1u) << 7); }
inline float sgn(uint32_t signs, int j) { return ((signs >> j) & 1u) ? -1.f : 1.f; }

struct Lut {
    const uint64_t* a;
    const uint32_t* b;
};
template <int T> struct Tabs {
    static constexpr int N64 = 0, N32 = 0;
    static uint64_t t64(int) { return 0; }
    static uint32_t t32(int) { return 0; }
};
template <> struct Tabs<T_IQ2_XXS> { static constexpr int N64 = 256, N32 = 0; static uint64_t t64(int i) { return iq2xxs_grid[i]; } static uint32_t t32(int) { return 0; } };
template <> struct Tabs<T_IQ2_XS> { static constexpr int N64 = 512, N32 = 0; static uint64_t t64(int i) { return iq2xs_grid[i]; } static uint32_t t32(int) { return 0; } };
template <> struct Tabs<T_IQ2_S> { static constexpr int N64 = 1024, N32 = 0; static uint64_t t64(int i) { return iq2s_grid[i]; } static uint32_t t32(int) { return 0; } };
template <> struct Tabs<T_IQ3_XXS> { static constexpr int N64 = 0, N32 = 256; static uint64_t t64(int) { return 0; } static uint32_t t32(int i) { return iq3xxs_grid[i]; } };
template <> struct Tabs<T_IQ1_M> { static constexpr int N64 = 0, N32 = 2048; static uint64_t t64(int) { return 0; } static uint32_t t32(int i) { return iq1s_grid_gpu[i]; } };

template <int T> struct Deq;


// IQ2_XXS: d; 32 u16: per 32 values four grid bytes then 28 bits of signs (4 x 7) and a 4-bit scale
template <> struct Deq<T_IQ2_XXS> {
    static void group(const uint8_t* b, int g, float* w, const Lut& L) {
        const int ib32 = g >> 2, l = g & 3;
        uint32_t a0, a1;
        ld8w(b + 2 + 8 * ib32, a0, a1);
        const float db = h2f(b) * (0.5f + (a1 >> 28)) * 0.25f;
        const sycl::uint2 ge = *reinterpret_cast<const sycl::uint2*>(L.a + ((a0 >> (8 * l)) & 255));
        const uint32_t signs = ksign(a1 >> (7 * l));
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = db * (float) ((ge.x() >> (8 * j)) & 255) * sgn(signs, j);
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j + 4] = db * (float) ((ge.y() >> (8 * j)) & 255) * sgn(signs, j + 4);
    }
};


// IQ2_XS: d; qs[32] u16 (a 9-bit grid index and a 7-bit sign index a group of 8); scales[8] (two 4-bit scales a 32 values)
template <> struct Deq<T_IQ2_XS> {
    static void group(const uint8_t* b, int g, float* w, const Lut& L) {
        const int ib32 = g >> 2, l = g & 3;
        const uint32_t q = ld16(b + 2 + 2 * g);
        const uint32_t sc = (ld16(b + 66 + (ib32 & ~1)) >> (8 * (ib32 & 1))) & 0xffu;
        const float db = h2f(b) * (0.5f + ((sc >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        const sycl::uint2 ge = *reinterpret_cast<const sycl::uint2*>(L.a + (q & 511));
        const uint32_t signs = ksign(q >> 9);
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = db * (float) ((ge.x() >> (8 * j)) & 255) * sgn(signs, j);
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j + 4] = db * (float) ((ge.y() >> (8 * j)) & 255) * sgn(signs, j + 4);
    }
};

// IQ2_S (UD-IQ2_XXS's last layer, gate and up): d; qs[64] (32 grid bytes, then 32 sign bytes); qh[8]; scales[8]. The deepseek41 silo's
// (std.cpp, bit-exact against ggml) with byte loads: one layer in sixty, not worth the word-load form
template <> struct Deq<T_IQ2_S> {
    static void group(const uint8_t* b, int g, float* w, const Lut& L) {
        const int ib32 = g >> 2, l = g & 3;
        const uint8_t* qs = b + 2;
        const uint32_t qh = b[66 + ib32];
        const float dl = h2f(b) * (0.5f + ((b[74 + ib32] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        const uint8_t* grid = (const uint8_t*) (L.a + (qs[ib32 * 4 + l] | ((qh << (8 - 2 * l)) & 0x300)));
        const uint32_t signs = qs[32 + ib32 * 4 + l];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) grid[j] * sgn(signs, j);
    }
};

// IQ3_XXS: d; qs[96]: 64 grid indices (two a group of 8), then per 32 values a u32 of 28 sign bits and a 4-bit scale
template <> struct Deq<T_IQ3_XXS> {
    static void group(const uint8_t* b, int g, float* w, const Lut& L) {
        const int ib32 = g >> 2, l = g & 3;
        const uint32_t idx = ld16(b + 2 + 8 * ib32 + 2 * l);
        const uint32_t aux = ld32(b + 2 + 64 + 4 * ib32);
        const float db = h2f(b) * (0.5f + (aux >> 28)) * 0.5f;
        const uint32_t signs = ksign(aux >> (7 * l));
        const uint32_t g1 = L.b[idx & 255], g2 = L.b[idx >> 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = db * (float) ((g1 >> (8 * j)) & 255) * sgn(signs, j);
            w[j + 4] = db * (float) ((g2 >> (8 * j)) & 255) * sgn(signs, j + 4);
        }
    }
};

// IQ1_M: qs[32] (8 index bits a group of 8), qh[16] (3 high index bits and a delta sign a group), scales[8] (3-bit scales; their top
// nibbles make the fp16 d); the grid in ggml's GPU form
template <> struct Deq<T_IQ1_M> {
    static void group(const uint8_t* b, int g, float* w, const Lut& L) {
        const int ib = g >> 2, l = g & 3;
        const sycl::uint2 sv = *reinterpret_cast<const sycl::uint2*>(b + 48);  // the four scale u16s; 56-byte blocks: 8-aligned
        const uint32_t s0 = sv.x() & 0xffffu, s1 = sv.x() >> 16, s2 = sv.y() & 0xffffu, s3 = sv.y() >> 16;
        const uint32_t db = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
        const float d = (float) sycl::bit_cast<sycl::half>((uint16_t) db);
        const int si = ib >> 1;
        const uint32_t sc = (si & 2 ? sv.y() : sv.x()) >> (16 * (si & 1));
        const float dl = d * (float) (2 * ((sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1);
        const int qo = 2 * ib + (l >> 1);
        const uint32_t qhw = *reinterpret_cast<const uint32_t*>(b + 32 + (qo & ~3));
        const uint32_t qhb = (qhw >> (8 * (qo & 3))) >> (4 * (l & 1));
        const float delta = (qhb & 8) ? -IQ1S_DELTA : IQ1S_DELTA;
        // SYCL builds have ggml's GPU form of the grid: the entry + 1 in nibbles, values 0-3 the even nibbles, 4-7 the odd
        const int qi = 4 * ib + l;
        const uint32_t qw = *reinterpret_cast<const uint32_t*>(b + (qi & ~3));
        const uint32_t e = L.b[((qw >> (8 * (qi & 3))) & 255) | ((qhb & 7) << 8)];
        for (int j = 0; j < 8; ++j) w[j] = dl * ((int) ((e >> (j < 4 ? 8 * j : 8 * (j - 4) + 4)) & 0xF) - 1 + delta);
    }
};

// float32 rows (the indexer's): a group is 8 values as they are
// Q4_K (ggml's dequantize_row_q4_K): d, dmin, 12 scale bytes, then qs [128]; values 64 j .. 64 j + 63 are the low nibbles
// of qs[32 j ..] (scale and min 2 j) and then their high nibbles (2 j + 1) - Q5_K's form without the fifth bit
template <> struct Deq<T_Q4_K> {
    static void group(const uint8_t* b, int g, float* w, const Lut&) {
        const int v = g * 8, j = v >> 6, u = v & 63, hi = u >> 5, l0 = u & 31;
        const int is = 2 * j + hi;
        const sycl::uint4 hd = *reinterpret_cast<const sycl::uint4*>(b);  // d, dmin, 12 scale bytes; 144-byte blocks: 16-aligned
        const uint32_t sw[3] = {hd.y(), hd.z(), hd.w()};
        auto qb = [&](int i) { return (sw[i >> 2] >> (8 * (i & 3))) & 0xffu; };
        const uint32_t sc = is < 4 ? (qb(is) & 63) : ((qb(is + 4) & 0xF) | ((qb(is - 4) >> 6) << 4));
        const uint32_t mn = is < 4 ? (qb(is + 4) & 63) : ((qb(is + 4) >> 4) | ((qb(is) >> 6) << 4));
        const float d1 = h2f16(hd.x()) * sc, m1 = h2f16(hd.x() >> 16) * mn;
        const sycl::uint2 qs = *reinterpret_cast<const sycl::uint2*>(b + 16 + 32 * j + l0);
        const int s = hi ? 4 : 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = d1 * (float) ((qs.x() >> (8 * k + s)) & 0xF) - m1;
            w[k + 4] = d1 * (float) ((qs.y() >> (8 * k + s)) & 0xF) - m1;
        }
    }
};
template <> struct Deq<T_Q5_K> {
    static void group(const uint8_t* b, int g, float* w, const Lut&) {
        const int v = g * 8, j = v >> 6, u = v & 63, hi = u >> 5, l0 = u & 31;
        const int is = 2 * j + hi;
        const sycl::uint4 hd = *reinterpret_cast<const sycl::uint4*>(b);  // d, dmin, 12 scale bytes; 176-byte blocks: 16-aligned
        const uint32_t sw[3] = {hd.y(), hd.z(), hd.w()};
        auto qb = [&](int i) { return (sw[i >> 2] >> (8 * (i & 3))) & 0xffu; };
        const uint32_t sc = is < 4 ? (qb(is) & 63) : ((qb(is + 4) & 0xF) | ((qb(is - 4) >> 6) << 4));
        const uint32_t mn = is < 4 ? (qb(is + 4) & 63) : ((qb(is + 4) >> 4) | ((qb(is) >> 6) << 4));
        const float d1 = h2f16(hd.x()) * sc, m1 = h2f16(hd.x() >> 16) * mn;
        const sycl::uint2 qh = *reinterpret_cast<const sycl::uint2*>(b + 16 + l0);
        const sycl::uint2 qs = *reinterpret_cast<const sycl::uint2*>(b + 48 + 32 * j + l0);
        const int s = hi ? 4 : 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t h0 = (qh.x() >> (8 * k + is)) & 1u, h1 = (qh.y() >> (8 * k + is)) & 1u;
            w[k] = d1 * (float) (((qs.x() >> (8 * k + s)) & 0xF) + (h0 << 4)) - m1;
            w[k + 4] = d1 * (float) (((qs.y() >> (8 * k + s)) & 0xF) + (h1 << 4)) - m1;
        }
    }
};
template <> struct Deq<T_Q6_K> {
    static void group(const uint8_t* b, int g, float* w, const Lut&) {
        const int v = g * 8, n = v >> 7, u = v & 127, quarter = u >> 5, l0 = u & 31;
        const uintptr_t a = reinterpret_cast<uintptr_t>(b);
        const uint32_t ds = *reinterpret_cast<const uint32_t*>((a + 208) & ~uintptr_t(3));
        const float d = h2f16(ds >> (8 * ((a + 208) & 3)));
        const int so = 192 + n * 8 + (l0 >> 4) + 2 * quarter;
        const uint32_t sw = *reinterpret_cast<const uint32_t*>((a + so) & ~uintptr_t(3));
        const float sc = d * (float) (int8_t) (sw >> (8 * ((a + so) & 3)));
        uint32_t ql0, ql1, qh0, qh1;
        ld8w(b + n * 64 + (quarter & 1) * 32 + l0, ql0, ql1);
        ld8w(b + 128 + n * 32 + l0, qh0, qh1);
        const int ls = quarter < 2 ? 0 : 4, hs = 2 * quarter;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = sc * (float) ((int) (((ql0 >> (8 * k + ls)) & 0xF) | (((qh0 >> (8 * k + hs)) & 3) << 4)) - 32);
            w[k + 4] = sc * (float) ((int) (((ql1 >> (8 * k + ls)) & 0xF) | (((qh1 >> (8 * k + hs)) & 3) << 4)) - 32);
        }
    }
};

constexpr int SG = 32;

template <int T> constexpr bool has_tab() { return Tabs<T>::N64 > 0 || Tabs<T>::N32 > 0; }

inline float swiglu(float g, float u, float limit) {
    float s = g / (1.f + sycl::exp(-g));
    if (limit > 1e-6f) {
        s = sycl::fmin(s, limit);
        u = sycl::fmin(sycl::fmax(u, -limit), limit);
    }
    return s * u;
}

// h[e * rows + r] = swiglu(gate_e[r] . x_tok[e], up_e[r] . x_tok[e]): bases[e] the expert's gate matrix (type TG), the up
// matrix (type TU) `off_up` bytes after it. A sub-group works RPS output rows (both of their matrices) at once; a work-group
// fills each type's table once (more rows a group, fewer table fills)
template <int TG, int TU, int RPS>
void gu(sycl::queue& q, const uint64_t* bases, int64_t off_up, const float* x, const int32_t* tok, float* h, int64_t entries, int64_t rows, int64_t cols, float limit) {
    constexpr int SBG = sb_bytes(TG), SBU = sb_bytes(TU), RG = (has_tab<TG>() || has_tab<TU>()) ? 16 : 4;
    constexpr int G64 = Tabs<TG>::N64, G32 = Tabs<TG>::N32, U64 = TU == TG ? 0 : Tabs<TU>::N64, U32 = TU == TG ? 0 : Tabs<TU>::N32;
    const int64_t rgs = (rows + RG * RPS - 1) / (RG * RPS), nb = cols / 256, rowg = nb * SBG, rowu = nb * SBU;
    q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<uint64_t, 1> g64(sycl::range<1>(G64 > 0 ? G64 : 1), hd);
        sycl::local_accessor<uint32_t, 1> g32(sycl::range<1>(G32 > 0 ? G32 : 1), hd);
        sycl::local_accessor<uint64_t, 1> u64(sycl::range<1>(U64 > 0 ? U64 : 1), hd);
        sycl::local_accessor<uint32_t, 1> u32(sycl::range<1>(U32 > 0 ? U32 : 1), hd);
        hd.parallel_for(sycl::nd_range<1>(entries * rgs * RG * SG, RG * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int li = (int) it.get_local_linear_id();
            for (int i = li; i < G64; i += RG * SG) g64[i] = Tabs<TG>::t64(i);
            for (int i = li; i < G32; i += RG * SG) g32[i] = Tabs<TG>::t32(i);
            for (int i = li; i < U64; i += RG * SG) u64[i] = Tabs<TU>::t64(i);
            for (int i = li; i < U32; i += RG * SG) u32[i] = Tabs<TU>::t32(i);
            if (has_tab<TG>() || has_tab<TU>()) sycl::group_barrier(it.get_group());
            const Lut LG{g64.template get_multi_ptr<sycl::access::decorated::no>().get(), g32.template get_multi_ptr<sycl::access::decorated::no>().get()};
            const Lut LU = TU == TG ? LG : Lut{u64.template get_multi_ptr<sycl::access::decorated::no>().get(), u32.template get_multi_ptr<sycl::access::decorated::no>().get()};
            const int64_t gi = it.get_group(0), e = gi / rgs, r0 = ((gi % rgs) * RG + sg.get_group_id()[0]) * RPS;
            const int lane = sg.get_local_id()[0];
            if (r0 >= rows) return;
            const uint8_t* gate = reinterpret_cast<const uint8_t*>(bases[e]);
            const uint8_t* up = gate + off_up;
            const float* xr = x + (int64_t) tok[e] * cols;
            float ag[RPS] = {}, au[RPS] = {};
            for (int64_t k = 0; k < nb; ++k) {
                float wg[RPS][8], wu[RPS][8];
#pragma unroll
                for (int j = 0; j < RPS; ++j) {
                    const int64_t r = r0 + j < rows ? r0 + j : rows - 1;
                    Deq<TG>::group(gate + r * rowg + k * SBG, lane, wg[j], LG);
                    Deq<TU>::group(up + r * rowu + k * SBU, lane, wu[j], LU);
                }
                const sycl::float4* xv = reinterpret_cast<const sycl::float4*>(xr + k * 256 + lane * 8);
                const sycl::float4 a = xv[0], b = xv[1];
#pragma unroll
                for (int j = 0; j < RPS; ++j) {
                    ag[j] += wg[j][0] * a.x() + wg[j][1] * a.y() + wg[j][2] * a.z() + wg[j][3] * a.w() + wg[j][4] * b.x() + wg[j][5] * b.y() + wg[j][6] * b.z() + wg[j][7] * b.w();
                    au[j] += wu[j][0] * a.x() + wu[j][1] * a.y() + wu[j][2] * a.z() + wu[j][3] * a.w() + wu[j][4] * b.x() + wu[j][5] * b.y() + wu[j][6] * b.z() + wu[j][7] * b.w();
                }
            }
#pragma unroll
            for (int j = 0; j < RPS; ++j) {
                const float sgt = sycl::reduce_over_group(sg, ag[j], sycl::plus<float>());
                const float sup = sycl::reduce_over_group(sg, au[j], sycl::plus<float>());
                if (lane == 0 && r0 + j < rows) h[e * rows + r0 + j] = swiglu(sgt, sup, limit);
            }
        });
    });
}

// ys[rank[e] * plane + tok[e] * rows + r] = w[e] * (down_e[r] . h_e), h_e = h + e * cols
template <int T, int RPS>
void down(sycl::queue& q, const uint64_t* bases, int64_t off_down, const float* h, const float* w, const int32_t* rank, const int32_t* tok, float* ys, int64_t plane, int64_t entries, int64_t rows,
          int64_t cols) {
    constexpr int SB = sb_bytes(T), N64 = Tabs<T>::N64, N32 = Tabs<T>::N32, RG = has_tab<T>() ? 16 : 4;
    const int64_t rgs = (rows + RG * RPS - 1) / (RG * RPS), nb = cols / 256, rowb = nb * SB;
    q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<uint64_t, 1> l64(sycl::range<1>(N64 > 0 ? N64 : 1), hd);
        sycl::local_accessor<uint32_t, 1> l32(sycl::range<1>(N32 > 0 ? N32 : 1), hd);
        hd.parallel_for(sycl::nd_range<1>(entries * rgs * RG * SG, RG * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            for (int i = it.get_local_linear_id(); i < N64; i += RG * SG) l64[i] = Tabs<T>::t64(i);
            for (int i = it.get_local_linear_id(); i < N32; i += RG * SG) l32[i] = Tabs<T>::t32(i);
            if (has_tab<T>()) sycl::group_barrier(it.get_group());
            const Lut L{l64.template get_multi_ptr<sycl::access::decorated::no>().get(), l32.template get_multi_ptr<sycl::access::decorated::no>().get()};
            const int64_t gi = it.get_group(0), e = gi / rgs, r0 = ((gi % rgs) * RG + sg.get_group_id()[0]) * RPS;
            const int lane = sg.get_local_id()[0];
            if (r0 >= rows) return;
            const uint8_t* base = reinterpret_cast<const uint8_t*>(bases[e]) + off_down;
            const float* he = h + e * cols;
            float acc[RPS] = {};
            for (int64_t k = 0; k < nb; ++k) {
                float wd[RPS][8];
#pragma unroll
                for (int j = 0; j < RPS; ++j) {
                    const int64_t r = r0 + j < rows ? r0 + j : rows - 1;
                    Deq<T>::group(base + r * rowb + k * SB, lane, wd[j], L);
                }
                const sycl::float4* xv = reinterpret_cast<const sycl::float4*>(he + k * 256 + lane * 8);
                const sycl::float4 a = xv[0], b = xv[1];
#pragma unroll
                for (int j = 0; j < RPS; ++j)
                    acc[j] += wd[j][0] * a.x() + wd[j][1] * a.y() + wd[j][2] * a.z() + wd[j][3] * a.w() + wd[j][4] * b.x() + wd[j][5] * b.y() + wd[j][6] * b.z() + wd[j][7] * b.w();
            }
#pragma unroll
            for (int j = 0; j < RPS; ++j) {
                const float s = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
                if (lane == 0 && r0 + j < rows) ys[(int64_t) rank[e] * plane + (int64_t) tok[e] * rows + r0 + j] = w[e] * s;
            }
        });
    });
}

}  // namespace

extern "C" {

int ns_l3s_expert_supported(int type, int64_t cols) { return sb_bytes(type) != 0 && cols > 0 && cols % 256 == 0; }

int ns_l3s_gu_supported(int gate_type, int up_type, int64_t cols) {
    if (!ns_l3s_expert_supported(gate_type, cols) || !ns_l3s_expert_supported(up_type, cols)) return 0;
    if (gate_type == up_type) return 1;
    return gate_type == T_IQ1_M && (up_type == T_IQ2_XS || up_type == T_IQ2_S || up_type == T_IQ3_XXS);
}

int ns_l3s_expert_gu(ns_gpu* g, int gate_type, int up_type, const uint64_t* bases, int64_t off_up, const float* x, const int32_t* tok, float* h, int64_t entries,
                     int64_t rows, int64_t cols, float limit) {
    NS_TRY
    if (!ns_l3s_gu_supported(gate_type, up_type, cols)) return ns_fail("ns_l3s_expert_gu: types " + std::to_string(gate_type) + "/" + std::to_string(up_type));
    if (entries <= 0) return 0;
#define GU(A, B) gu<A, B, 2>(g->q, bases, off_up, x, tok, h, entries, rows, cols, limit); return 0
    switch (gate_type * 64 + up_type) {
        case T_IQ1_M * 64 + T_IQ1_M: GU(T_IQ1_M, T_IQ1_M);
        case T_IQ1_M * 64 + T_IQ2_XS: GU(T_IQ1_M, T_IQ2_XS);
        case T_IQ1_M * 64 + T_IQ2_S: GU(T_IQ1_M, T_IQ2_S);
        case T_IQ1_M * 64 + T_IQ3_XXS: GU(T_IQ1_M, T_IQ3_XXS);
        case T_IQ3_XXS * 64 + T_IQ3_XXS: GU(T_IQ3_XXS, T_IQ3_XXS);
        case T_IQ2_XXS * 64 + T_IQ2_XXS: GU(T_IQ2_XXS, T_IQ2_XXS);
        case T_IQ2_XS * 64 + T_IQ2_XS: GU(T_IQ2_XS, T_IQ2_XS);
        case T_IQ2_S * 64 + T_IQ2_S: GU(T_IQ2_S, T_IQ2_S);
        case T_Q4_K * 64 + T_Q4_K: GU(T_Q4_K, T_Q4_K);
        case T_Q5_K * 64 + T_Q5_K: GU(T_Q5_K, T_Q5_K);
        case T_Q6_K * 64 + T_Q6_K: GU(T_Q6_K, T_Q6_K);
        default: return ns_fail("ns_l3s_expert_gu: the pair of types " + std::to_string(gate_type) + "/" + std::to_string(up_type) + " is not built");
    }
#undef GU
    NS_CATCH
}

int ns_l3s_expert_down(ns_gpu* g, int type, const uint64_t* bases, int64_t off_down, const float* h, const float* w, const int32_t* rank, const int32_t* tok, float* ys,
                       int64_t plane, int64_t entries, int64_t rows, int64_t cols) {
    NS_TRY
    if (!ns_l3s_expert_supported(type, cols)) return ns_fail("ns_l3s_expert_down: type " + std::to_string(type) + " with cols " + std::to_string(cols));
    if (entries <= 0) return 0;
#define DN(T) down<T, 2>(g->q, bases, off_down, h, w, rank, tok, ys, plane, entries, rows, cols); return 0
    switch (type) {
        case T_IQ1_M: DN(T_IQ1_M);
        case T_IQ2_XS: DN(T_IQ2_XS);
        case T_IQ2_XXS: DN(T_IQ2_XXS);
        case T_IQ2_S: DN(T_IQ2_S);
        case T_IQ3_XXS: DN(T_IQ3_XXS);
        case T_Q4_K: DN(T_Q4_K);
        case T_Q5_K: DN(T_Q5_K);
        case T_Q6_K: DN(T_Q6_K);
        default: return ns_fail("ns_l3s_expert_down: type");
    }
#undef DN
    NS_CATCH
}

}  // extern "C"
