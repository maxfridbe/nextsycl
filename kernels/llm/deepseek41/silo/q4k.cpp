// q4k.cpp: q4_K decode products against float32 activations (ds41.h: ns_ds41_q4k_mv) - one launch a product, no
// quantization of x first (the shared path quantizes to Q8_1 and launches again), and o_a's 8 groups in one launch: a row
// block's input chosen by its group.
#include "ns.h"
#include "ns_internal.hpp"
#include "ds41.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

namespace {
struct BlockQ4K {
    sycl::half d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4K) == 144, "block_q4_K is 144 bytes");

inline void scale_min(int j, const uint8_t* q, float& sc, float& m) {
    if (j < 4) {
        sc = (float) (q[j] & 63);
        m = (float) (q[j + 4] & 63);
    } else {
        sc = (float) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (float) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
// R rows a sub-group: a lane's 64 values of x read once for all R (the activations' reads, 8 bytes for each weight byte,
// were what bound the one-row form on the B65)
template <int R>
void q4k_rows(sycl::queue& q, const BlockQ4K* wb, int64_t rows, int64_t nb, const float* x, int64_t xcs, int64_t rpg, int64_t xgs, float* y, int64_t ycs,
              int64_t t) {
    constexpr int SG = 16, SPG = 8, MC = 8;
    const int64_t rb = (rows + R - 1) / R;
    q.parallel_for(sycl::nd_range<1>((rb + SPG - 1) / SPG * SPG * SG, SPG * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t r0 = (it.get_group(0) * SPG + sg.get_group_id()[0]) * R;
        const int lane = sg.get_local_id()[0];
        if (r0 >= rows) return;
        const int nr = (int) sycl::min<int64_t>(R, rows - r0);
        const float* xr = x + (rpg > 0 ? (r0 / rpg) * xgs : 0);
        float acc[R][MC] = {};
        for (int64_t i = lane; i < nb * 4; i += SG) {
            const int64_t b = i >> 2;
            const int k = (int) (i & 3);
            const int64_t x0 = b * 256 + k * 64;
            for (int c = 0; c < MC; ++c) {
                if (c >= t) break;
                const sycl::float4* xv = reinterpret_cast<const sycl::float4*>(xr + c * xcs + x0);
                sycl::float4 xa[8], xb[8];
                float slo = 0.f, shi = 0.f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    xa[u] = xv[u];
                    xb[u] = xv[8 + u];
                    slo += xa[u].x() + xa[u].y() + xa[u].z() + xa[u].w();
                    shi += xb[u].x() + xb[u].y() + xb[u].z() + xb[u].w();
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= nr) break;
                    const BlockQ4K& blk = wb[(r0 + rr) * nb + b];
                    const float d = (float) blk.d, dm = (float) blk.dmin;
                    float s0, m0, s1, m1;
                    scale_min(2 * k, blk.scales, s0, m0);
                    scale_min(2 * k + 1, blk.scales, s1, m1);
                    const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk.qs + 32 * k);
                    float lo = 0.f, hi = 0.f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint32_t qq = qp[u];
                        lo += (float) (qq & 0xF) * xa[u].x() + (float) ((qq >> 8) & 0xF) * xa[u].y() + (float) ((qq >> 16) & 0xF) * xa[u].z() +
                              (float) ((qq >> 24) & 0xF) * xa[u].w();
                        hi += (float) ((qq >> 4) & 0xF) * xb[u].x() + (float) ((qq >> 12) & 0xF) * xb[u].y() + (float) ((qq >> 20) & 0xF) * xb[u].z() +
                              (float) ((qq >> 28) & 0xF) * xb[u].w();
                    }
                    acc[rr][c] += d * s0 * lo - dm * m0 * slo + d * s1 * hi - dm * m1 * shi;
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            if (rr >= nr) break;
            for (int c = 0; c < t; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[rr][c], sycl::plus<float>());
                if (lane == 0) y[c * ycs + r0 + rr] = s;
            }
        }
    });
}

// The same products with each weight decoded once for all the columns (a verify pass's rows): per 8 weights, the
// columns' x loaded, then each row's weights met by every column - the arithmetic of a column exactly q4k_rows's (the
// same sums in the same order), so a verify row equals its one-row product. MC columns at most (1, 2, 4, 8).
template <int R, int MC, bool MAGIC = false>
void q4k_cols(sycl::queue& q, const BlockQ4K* wb, int64_t rows, int64_t nb, const float* x, int64_t xcs, int64_t rpg, int64_t xgs, float* y, int64_t ycs,
              int64_t t) {
    constexpr int SG = 16, SPG = 8;
    const int64_t rb = (rows + R - 1) / R;
    q.parallel_for(sycl::nd_range<1>((rb + SPG - 1) / SPG * SPG * SG, SPG * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t r0 = (it.get_group(0) * SPG + sg.get_group_id()[0]) * R;
        const int lane = sg.get_local_id()[0];
        if (r0 >= rows) return;
        const int nr = (int) sycl::min<int64_t>(R, rows - r0);
        const float* xr = x + (rpg > 0 ? (r0 / rpg) * xgs : 0);
        float acc[R][MC] = {};
        for (int64_t i = lane; i < nb * 4; i += SG) {
            const int64_t b = i >> 2;
            const int k = (int) (i & 3);
            const int64_t x0 = b * 256 + k * 64;
            float slo[MC] = {}, shi[MC] = {};
            float lo[R][MC] = {}, hi[R][MC] = {};
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                sycl::float4 xa[MC], xb[MC];
#pragma unroll
                for (int c = 0; c < MC; ++c) {
                    if (c >= t) break;
                    const sycl::float4* xv = reinterpret_cast<const sycl::float4*>(xr + c * xcs + x0);
                    xa[c] = xv[u];
                    xb[c] = xv[8 + u];
                    slo[c] += xa[c].x() + xa[c].y() + xa[c].z() + xa[c].w();
                    shi[c] += xb[c].x() + xb[c].y() + xb[c].z() + xb[c].w();
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= nr) break;
                    const uint32_t qq = reinterpret_cast<const uint32_t*>(wb[(r0 + rr) * nb + b].qs + 32 * k)[u];
                    float q0, q1, q2, q3, q4, q5, q6, q7;
                    if constexpr (MAGIC) {
                        // 1 + q / 16 by its bits (a nibble into the mantissa's top): no int-to-float conversion
                        constexpr uint32_t M = 0x00780000u, ONE = 0x3F800000u;
                        q0 = sycl::bit_cast<float>(((qq << 19) & M) | ONE);
                        q1 = sycl::bit_cast<float>(((qq << 11) & M) | ONE);
                        q2 = sycl::bit_cast<float>(((qq << 3) & M) | ONE);
                        q3 = sycl::bit_cast<float>(((qq >> 5) & M) | ONE);
                        q4 = sycl::bit_cast<float>(((qq << 15) & M) | ONE);
                        q5 = sycl::bit_cast<float>(((qq << 7) & M) | ONE);
                        q6 = sycl::bit_cast<float>(((qq >> 1) & M) | ONE);
                        q7 = sycl::bit_cast<float>(((qq >> 9) & M) | ONE);
                    } else {
                        q0 = (float) (qq & 0xF); q1 = (float) ((qq >> 8) & 0xF); q2 = (float) ((qq >> 16) & 0xF); q3 = (float) ((qq >> 24) & 0xF);
                        q4 = (float) ((qq >> 4) & 0xF); q5 = (float) ((qq >> 12) & 0xF); q6 = (float) ((qq >> 20) & 0xF); q7 = (float) ((qq >> 28) & 0xF);
                    }
#pragma unroll
                    for (int c = 0; c < MC; ++c) {
                        if (c >= t) break;
                        lo[rr][c] += q0 * xa[c].x() + q1 * xa[c].y() + q2 * xa[c].z() + q3 * xa[c].w();
                        hi[rr][c] += q4 * xb[c].x() + q5 * xb[c].y() + q6 * xb[c].z() + q7 * xb[c].w();
                    }
                }
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= nr) break;
                const BlockQ4K& blk = wb[(r0 + rr) * nb + b];
                const float d = (float) blk.d, dm = (float) blk.dmin;
                float s0, m0, s1, m1;
                scale_min(2 * k, blk.scales, s0, m0);
                scale_min(2 * k + 1, blk.scales, s1, m1);
#pragma unroll
                for (int c = 0; c < MC; ++c) {
                    if (c >= t) break;
                    if constexpr (MAGIC) {
                        // sum (1 + q/16) x - sum x = sum q x / 16
                        const float l = 16.f * (lo[rr][c] - slo[c]), h = 16.f * (hi[rr][c] - shi[c]);
                        acc[rr][c] += d * s0 * l - dm * m0 * slo[c] + d * s1 * h - dm * m1 * shi[c];
                    } else {
                        acc[rr][c] += d * s0 * lo[rr][c] - dm * m0 * slo[c] + d * s1 * hi[rr][c] - dm * m1 * shi[c];
                    }
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            if (rr >= nr) break;
            for (int c = 0; c < t; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[rr][c], sycl::plus<float>());
                if (lane == 0) y[c * ycs + r0 + rr] = s;
            }
        }
    });
}
// q4k_rows<R> for one column over two matrices of the same x in one launch (the shared expert's gate and up, q_a and
// kv): rows [0, rows1) of wb1 into y1, then wb2's into y2 - each row's sums exactly q4k_rows's
template <int R>
void q4k_rows2(sycl::queue& q, const BlockQ4K* wb1, int64_t rows1, const BlockQ4K* wb2, int64_t rows2, int64_t nb, const float* x, float* y1, float* y2) {
    const int64_t rows = rows1 + rows2, xcs = 0, ycs = 0, t = 1;
    constexpr int SG = 16, SPG = 8, MC = 8;
    const int64_t rb = (rows + R - 1) / R;
    q.parallel_for(sycl::nd_range<1>((rb + SPG - 1) / SPG * SPG * SG, SPG * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t r0 = (it.get_group(0) * SPG + sg.get_group_id()[0]) * R;
        const int lane = sg.get_local_id()[0];
        if (r0 >= rows) return;
        // rows1 a multiple of R: no sub-group's rows in both matrices
        const bool second = r0 >= rows1;
        const BlockQ4K* wb = second ? wb2 : wb1;
        float* y = second ? y2 : y1;
        const int64_t rs = second ? r0 - rows1 : r0;
        const int nr = (int) sycl::min<int64_t>(R, (second ? rows : rows1) - r0);
        const float* xr = x;
        float acc[R][MC] = {};
        for (int64_t i = lane; i < nb * 4; i += SG) {
            const int64_t b = i >> 2;
            const int k = (int) (i & 3);
            const int64_t x0 = b * 256 + k * 64;
            for (int c = 0; c < MC; ++c) {
                if (c >= t) break;
                const sycl::float4* xv = reinterpret_cast<const sycl::float4*>(xr + c * xcs + x0);
                sycl::float4 xa[8], xb[8];
                float slo = 0.f, shi = 0.f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    xa[u] = xv[u];
                    xb[u] = xv[8 + u];
                    slo += xa[u].x() + xa[u].y() + xa[u].z() + xa[u].w();
                    shi += xb[u].x() + xb[u].y() + xb[u].z() + xb[u].w();
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= nr) break;
                    const BlockQ4K& blk = wb[(rs + rr) * nb + b];
                    const float d = (float) blk.d, dm = (float) blk.dmin;
                    float s0, m0, s1, m1;
                    scale_min(2 * k, blk.scales, s0, m0);
                    scale_min(2 * k + 1, blk.scales, s1, m1);
                    const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk.qs + 32 * k);
                    float lo = 0.f, hi = 0.f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint32_t qq = qp[u];
                        lo += (float) (qq & 0xF) * xa[u].x() + (float) ((qq >> 8) & 0xF) * xa[u].y() + (float) ((qq >> 16) & 0xF) * xa[u].z() +
                              (float) ((qq >> 24) & 0xF) * xa[u].w();
                        hi += (float) ((qq >> 4) & 0xF) * xb[u].x() + (float) ((qq >> 12) & 0xF) * xb[u].y() + (float) ((qq >> 20) & 0xF) * xb[u].z() +
                              (float) ((qq >> 28) & 0xF) * xb[u].w();
                    }
                    acc[rr][c] += d * s0 * lo - dm * m0 * slo + d * s1 * hi - dm * m1 * shi;
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            if (rr >= nr) break;
            for (int c = 0; c < t; ++c) {
                const float s = sycl::reduce_over_group(sg, acc[rr][c], sycl::plus<float>());
                if (lane == 0) y[c * ycs + rs + rr] = s;
            }
        }
    });
}

// ---- The same products on XMX (NS_DS41_Q4K_XMX): an ESIMD thread takes 16 rows and a slice of the blocks; each 32-byte
// quarter of a block's nibbles comes in by one transposed 2D load as 16 rows x 8 dwords, which is already DPAS's packed B
// operand when each dword's bytes are read as the pairs (0, 2) and (1, 3): a nibble pair masked out of each dword and
// OR'ed with 0x6400 is two halves 1024 + q, exact, with no conversion. x goes to half (even and odd values its two A
// operands), the 1024 x sum(x) the bias added is taken off a sub-block at a time, the mins against x's float32 sums.
// One DPAS a column (RepeatCount = columns): a column's sums the same for any column count. A work-group's threads split
// a tile's blocks and add their partial sums through local memory in a fixed order.
namespace xe = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using half = sycl::half;

struct XArgs {
    const uint32_t* w1;
    const uint32_t* w2;
    int tiles1, nb, rows1, rows2;
    const float* x;
    int64_t xcs, rpg, xgs, ycs;
    float* y1;
    float* y2;
    int t;
};

// the 8 bytes of two packed dwords (a sub-block's 6-bit scales or mins, 4 a dword) as floats: byte j of lo for j < 4
SYCL_ESIMD_FUNCTION inline xe::simd<float, 16> byte_f(xe::simd<uint32_t, 16> v, int j) {
    xe::simd<uint32_t, 16> b = (v >> (8 * j)) & 0xFFu;
    return xe::simd<float, 16>(b);
}

template <int MC>
void q4k_xmx(sycl::queue& q, const XArgs& a, int tiles, int S) {
    q.parallel_for(sycl::nd_range<1>((size_t) tiles * S, (size_t) S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        slm_init<32 * MC * 16 * 4>();
        const int tile = (int) it.get_group(0), s = (int) it.get_local_id(0), ns = (int) it.get_local_range(0);
        const bool second = tile >= a.tiles1;
        const uint32_t* w = second ? a.w2 : a.w1;
        const int r0 = (second ? tile - a.tiles1 : tile) * 16;
        const int rows = second ? a.rows2 : a.rows1;
        float* y = second ? a.y2 : a.y1;
        const float* xr = a.x + (a.rpg > 0 ? (r0 / a.rpg) * a.xgs : 0);
        const int nb = a.nb, t = a.t;
        const unsigned pitch = (unsigned) nb * 144u - 1u, hgt = (unsigned) rows - 1u;
        const int b0 = nb * s / ns, b1 = nb * (s + 1) / ns;
        simd<float, 16 * MC> acc = 0.f;
        constexpr uint32_t MAG = 0x64006400u, NIB = 0x000F000Fu;
        for (int b = b0; b < b1; ++b) {
            // the block's 16 rows: d, dmin and scales (4 dwords a row), and its nibbles' four 32-byte quarters transposed
            const int xd = b * 36;
            simd<uint32_t, 64> hdr = load_2d<uint32_t, 4, 16, 1, false, false>(w, pitch, hgt, pitch, xd, r0);
            simd<uint32_t, 128> T0 = load_2d<uint32_t, 8, 16, 1, true, false>(w, pitch, hgt, pitch, xd + 4, r0);
            simd<uint32_t, 128> T1 = load_2d<uint32_t, 8, 16, 1, true, false>(w, pitch, hgt, pitch, xd + 12, r0);
            simd<uint32_t, 128> T2 = load_2d<uint32_t, 8, 16, 1, true, false>(w, pitch, hgt, pitch, xd + 20, r0);
            simd<uint32_t, 128> T3 = load_2d<uint32_t, 8, 16, 1, true, false>(w, pitch, hgt, pitch, xd + 28, r0);
            // the columns' x of this block: halves (A operands) and the sub-blocks' sums (float32, and of the halves)
            simd<half, 256 * MC> xh;
            simd<float, 8 * MC> sf, sh;
#pragma unroll
            for (int c = 0; c < MC; ++c) {
                simd<float, 256> xf = 0.f;
                if (c < t) xf = block_load<float, 256>(xr + c * a.xcs + b * 256, properties{alignment<16>});
                simd<half, 256> h = xf;
                xh.template select<256, 1>(256 * c) = h;
                simd<float, 256> hf = h;
                simd<float, 128> p = xf.template select<128, 2>(0) + xf.template select<128, 2>(1);
                simd<float, 64> p2 = p.template select<64, 2>(0) + p.template select<64, 2>(1);
                simd<float, 32> p3 = p2.template select<32, 2>(0) + p2.template select<32, 2>(1);
                simd<float, 16> p4 = p3.template select<16, 2>(0) + p3.template select<16, 2>(1);
                sf.template select<8, 1>(8 * c) = p4.template select<8, 2>(0) + p4.template select<8, 2>(1);
                simd<float, 128> g = hf.template select<128, 2>(0) + hf.template select<128, 2>(1);
                simd<float, 64> g2 = g.template select<64, 2>(0) + g.template select<64, 2>(1);
                simd<float, 32> g3 = g2.template select<32, 2>(0) + g2.template select<32, 2>(1);
                simd<float, 16> g4 = g3.template select<16, 2>(0) + g3.template select<16, 2>(1);
                sh.template select<8, 1>(8 * c) = g4.template select<8, 2>(0) + g4.template select<8, 2>(1);
            }
            // the 16 rows' d, dmin and packed 6-bit scales / mins (q4_K's get_scale_min_k4, four bytes at a time)
            simd<uint32_t, 16> h0 = hdr.template select<16, 4>(0), s0 = hdr.template select<16, 4>(1), s1 = hdr.template select<16, 4>(2),
                               s2 = hdr.template select<16, 4>(3);
            simd<uint16_t, 32> dh = h0.template bit_cast_view<uint16_t>();
            simd<uint16_t, 16> dlo = dh.template select<16, 2>(0), dhi = dh.template select<16, 2>(1);
            simd<float, 16> d = simd<half, 16>(dlo.template bit_cast_view<half>()), dmin = simd<half, 16>(dhi.template bit_cast_view<half>());
            const simd<uint32_t, 16> scA = s0 & 0x3F3F3F3Fu, mA = s1 & 0x3F3F3F3Fu;
            const simd<uint32_t, 16> scB = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u), mB = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
            simd<float, 16 * MC> P = 0.f, M = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const simd<uint32_t, 128>& T = j < 2 ? T0 : j < 4 ? T1 : j < 6 ? T2 : T3;
                const int sft = (j & 1) * 4;
                simd<uint32_t, 128> be = ((T >> sft) & NIB) | MAG;
                simd<uint32_t, 128> bo = ((T >> (sft + 8)) & NIB) | MAG;
                simd<half, 16 * MC> ae, ao;
#pragma unroll
                for (int c = 0; c < MC; ++c) {
                    ae.template select<16, 1>(16 * c) = xh.template select<16, 2>(256 * c + 32 * j);
                    ao.template select<16, 1>(16 * c) = xh.template select<16, 2>(256 * c + 32 * j + 1);
                }
                simd<float, 16 * MC> D = xmx::dpas<8, MC, float, half, half>(simd<half, 256>(be.template bit_cast_view<half>()), ae);
                D = xmx::dpas<8, MC, float, float, half, half>(D, simd<half, 256>(bo.template bit_cast_view<half>()), ao);
                const simd<float, 16> sc = byte_f(j < 4 ? scA : scB, j & 3), mn = byte_f(j < 4 ? mA : mB, j & 3);
#pragma unroll
                for (int c = 0; c < MC; ++c) {
                    const float shv = sh[8 * c + j], sfv = sf[8 * c + j];
                    simd<float, 16> dc = D.template select<16, 1>(16 * c);
                    dc -= 1024.f * shv;
                    P.template select<16, 1>(16 * c) += sc * dc;
                    M.template select<16, 1>(16 * c) += mn * sfv;
                }
            }
#pragma unroll
            for (int c = 0; c < MC; ++c)
                acc.template select<16, 1>(16 * c) += d * P.template select<16, 1>(16 * c) - dmin * M.template select<16, 1>(16 * c);
        }
        if (ns == 1) {
#pragma unroll
            for (int c = 0; c < MC; ++c)
                if (c < t) block_store<float, 16>(y + c * a.ycs + r0, acc.template select<16, 1>(16 * c));
            return;
        }
        slm_block_store<float, 16 * MC>((uint32_t) (s * MC * 64), acc);
        barrier();
        if (s == 0) {
            simd<float, 16 * MC> sum = slm_block_load<float, 16 * MC>(0);
            for (int k = 1; k < ns; ++k) sum += slm_block_load<float, 16 * MC>((uint32_t) (k * MC * 64));
#pragma unroll
            for (int c = 0; c < MC; ++c)
                if (c < t) block_store<float, 16>(y + c * a.ycs + r0, sum.template select<16, 1>(16 * c));
        }
    });
}

// the XMX form for these matrices, or false (then the float32 kernels): rows of whole tiles, aligned surfaces and x
bool q4k_xmx_go(sycl::queue& q, const void* w1, int64_t rows1, const void* w2, int64_t rows2, int64_t cols, const float* x, int64_t xcs, int64_t rpg,
                int64_t xgs, float* y1, float* y2, int64_t ycs, int64_t t) {
    static const int on = [] { const char* v = std::getenv("NS_DS41_Q4K_XMX"); return v ? std::atoi(v) : 1; }();
    static const int fixed_s = [] { const char* v = std::getenv("NS_DS41_Q4K_XMX_S"); return v ? std::atoi(v) : 0; }();
    static const int target = [] { const char* v = std::getenv("NS_DS41_Q4K_XMX_TT"); return v ? std::atoi(v) : 640; }();
    if (!on || t < 1 || t > 8 || cols % 256 != 0 || rows1 % 16 != 0 || rows2 % 16 != 0 || (rpg > 0 && rpg % 16 != 0)) return false;
    if (((uintptr_t) w1 & 63) || (w2 && ((uintptr_t) w2 & 63)) || ((uintptr_t) x & 15) || (t > 1 && (xcs % 4 != 0))) return false;
    if (cols / 256 * 144 > (1 << 24) || rows1 > (1 << 24) || rows2 > (1 << 24)) return false;
    XArgs a{static_cast<const uint32_t*>(w1), static_cast<const uint32_t*>(w2), (int) (rows1 / 16), (int) (cols / 256), (int) rows1, (int) rows2, x, xcs, rpg,
            xgs, ycs, y1, y2, (int) t};
    const int tiles = (int) ((rows1 + rows2) / 16);
    if (tiles == 0) return true;
    // a tile's blocks split over S threads (measured per shape on both cards, docs/ports/deepseek41-1214.md): q_b's five
    // blocks three ways; otherwise ~640 threads, a thread at least 5 blocks (q_a + kv 4, o_a and o_b 2, gate + up 3, down 1)
    int S = fixed_s;
    if (S <= 0) S = a.nb <= 6 ? 3 : std::min((target + tiles - 1) / tiles, std::max(1, a.nb / 5));
    S = std::max(1, std::min({S, a.nb, 32}));
    if (t == 1) q4k_xmx<1>(q, a, tiles, S);
    else if (t == 2) q4k_xmx<2>(q, a, tiles, S);
    else if (t <= 4) q4k_xmx<4>(q, a, tiles, S);
    else q4k_xmx<8>(q, a, tiles, S);
    return true;
}

}  // namespace

extern "C" {

int ns_ds41_q4k_mv(ns_gpu* g, const void* w, int64_t rows, int64_t cols, const float* x, int64_t xcs, int64_t rpg, int64_t xgs, float* y, int64_t ycs,
                   int64_t t) {
    NS_TRY
    if (cols % 256 != 0 || t < 1 || t > 8) return ns_fail("ns_ds41_q4k_mv: cols a multiple of 256, 1..8 columns");
    if (q4k_xmx_go(g->q, w, rows, nullptr, 0, cols, x, xcs, rpg, xgs, y, nullptr, ycs, t)) return 0;
    static const int rows_sg = [] { const char* v = std::getenv("NS_DS41_Q4K_R"); return v ? std::atoi(v) : 4; }();
    // several columns (a verify pass): each weight decoded once for all of them, the same arithmetic a column as the
    // one-column kernel's (NS_DS41_Q4K_COLS: 0 never, 1 one column too; default: from two)
    static const int cols_once = [] { const char* v = std::getenv("NS_DS41_Q4K_COLS"); return v ? std::atoi(v) : 2; }();
    // NS_DS41_Q4K_MAGIC=1 (experiment): the nibbles to floats by their bits, every column count
    static const bool magic = [] { const char* v = std::getenv("NS_DS41_Q4K_MAGIC"); return v && std::atoi(v) != 0; }();
    if (magic) {
        if (rpg > 0 && rpg % 4 != 0) return ns_fail("ns_ds41_q4k_mv: a group's rows a multiple of 4");
        const BlockQ4K* wb = static_cast<const BlockQ4K*>(w);
        const int64_t nb = cols / 256;
        if (t == 1) q4k_cols<4, 1, true>(g->q, wb, rows, nb, x, xcs, rpg, xgs, y, ycs, t);
        else if (t == 2) q4k_cols<4, 2, true>(g->q, wb, rows, nb, x, xcs, rpg, xgs, y, ycs, t);
        else if (t <= 4) q4k_cols<4, 4, true>(g->q, wb, rows, nb, x, xcs, rpg, xgs, y, ycs, t);
        else q4k_cols<2, 8, true>(g->q, wb, rows, nb, x, xcs, rpg, xgs, y, ycs, t);
        return 0;
    }
    if (cols_once > 0 && t >= cols_once) {
        if (rpg > 0 && rpg % 4 != 0) return ns_fail("ns_ds41_q4k_mv: a group's rows a multiple of 4");
        const BlockQ4K* wb = static_cast<const BlockQ4K*>(w);
        const int64_t nb = cols / 256;
        if (t == 1) q4k_cols<4, 1>(g->q, wb, rows, nb, x, xcs, rpg, xgs, y, ycs, t);
        else if (t == 2) q4k_cols<4, 2>(g->q, wb, rows, nb, x, xcs, rpg, xgs, y, ycs, t);
        else if (t <= 4) q4k_cols<4, 4>(g->q, wb, rows, nb, x, xcs, rpg, xgs, y, ycs, t);
        else q4k_cols<2, 8>(g->q, wb, rows, nb, x, xcs, rpg, xgs, y, ycs, t);
        return 0;
    }
    if (rows_sg == 2 || rows_sg == 4) {
        if (rpg > 0 && rpg % rows_sg != 0) return ns_fail("ns_ds41_q4k_mv: a group's rows a multiple of the rows a sub-group");
        const BlockQ4K* wb = static_cast<const BlockQ4K*>(w);
        if (rows_sg == 2) q4k_rows<2>(g->q, wb, rows, cols / 256, x, xcs, rpg, xgs, y, ycs, t);
        else q4k_rows<4>(g->q, wb, rows, cols / 256, x, xcs, rpg, xgs, y, ycs, t);
        return 0;
    }
    constexpr int SG = 16, RPG = 8, MC = 8;
    const int64_t nb = cols / 256;
    const BlockQ4K* wb = static_cast<const BlockQ4K*>(w);
    g->q.parallel_for(sycl::nd_range<1>((rows + RPG - 1) / RPG * RPG * SG, RPG * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t r = it.get_group(0) * RPG + sg.get_group_id()[0];
        const int lane = sg.get_local_id()[0];
        if (r >= rows) return;
        const float* xr = x + (rpg > 0 ? (r / rpg) * xgs : 0);
        float acc[MC] = {};
        // a block a lane-group of 4: each lane 64 of its 256 values (one sub-block pair)
        for (int64_t i = lane; i < nb * 4; i += SG) {
            const int64_t b = i >> 2;
            const int k = (int) (i & 3);
            const BlockQ4K& blk = wb[r * nb + b];
            const float d = (float) blk.d, dm = (float) blk.dmin;
            float s0, m0, s1, m1;
            scale_min(2 * k, blk.scales, s0, m0);
            scale_min(2 * k + 1, blk.scales, s1, m1);
            const float a0 = d * s0, c0 = dm * m0, a1 = d * s1, c1 = dm * m1;
            const uint32_t* q = reinterpret_cast<const uint32_t*>(blk.qs + 32 * k);
            const int64_t x0 = b * 256 + k * 64;
#pragma unroll
            for (int c = 0; c < MC; ++c) {
                if (c >= t) break;
                const sycl::float4* xv = reinterpret_cast<const sycl::float4*>(xr + c * xcs + x0);
                float lo = 0.f, hi = 0.f, slo = 0.f, shi = 0.f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint32_t qq = q[u];
                    const sycl::float4 xa = xv[u], xb = xv[8 + u];
                    lo += (float) (qq & 0xF) * xa.x() + (float) ((qq >> 8) & 0xF) * xa.y() + (float) ((qq >> 16) & 0xF) * xa.z() + (float) ((qq >> 24) & 0xF) * xa.w();
                    hi += (float) ((qq >> 4) & 0xF) * xb.x() + (float) ((qq >> 12) & 0xF) * xb.y() + (float) ((qq >> 20) & 0xF) * xb.z() + (float) ((qq >> 28) & 0xF) * xb.w();
                    slo += xa.x() + xa.y() + xa.z() + xa.w();
                    shi += xb.x() + xb.y() + xb.z() + xb.w();
                }
                acc[c] += a0 * lo - c0 * slo + a1 * hi - c1 * shi;
            }
        }
        for (int c = 0; c < t; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (lane == 0) y[c * ycs + r] = s;
        }
    });
    return 0;
    NS_CATCH
}

int ns_ds41_q4k_mv2(ns_gpu* g, const void* w1, int64_t rows1, const void* w2, int64_t rows2, int64_t cols, const float* x, float* y1, float* y2) {
    NS_TRY
    if (cols % 256 != 0 || rows1 % 4 != 0) return ns_fail("ns_ds41_q4k_mv2: cols a multiple of 256, the first matrix's rows of 4");
    if (q4k_xmx_go(g->q, w1, rows1, w2, rows2, cols, x, 0, 0, 0, y1, y2, 0, 1)) return 0;
    q4k_rows2<4>(g->q, static_cast<const BlockQ4K*>(w1), rows1, static_cast<const BlockQ4K*>(w2), rows2, cols / 256, x, y1, y2);
    return 0;
    NS_CATCH
}

// Float32 products of one row x [K] against two matrices [N1][K] and [N2][K] in one launch (the router's logits and
// the next layer's guess: two oneMKL GEMMs a layer before): a sub-group a row, float4 reads
int ns_ds41_gemv2(ns_gpu* g, const float* x, const float* w1, int64_t n1, const float* w2, int64_t n2, int64_t K, float* y1, float* y2) {
    NS_TRY
    constexpr int SG = 16, SPG = 8;
    if (K % 4 != 0) return ns_fail("ns_ds41_gemv2: K a multiple of 4");
    const int64_t n = n1 + n2;
    g->q.parallel_for(sycl::nd_range<1>((n + SPG - 1) / SPG * SPG * SG, SPG * SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int64_t r = it.get_group(0) * SPG + sg.get_group_id()[0];
        const int lane = sg.get_local_id()[0];
        if (r >= n) return;
        const float* wr = r < n1 ? w1 + r * K : w2 + (r - n1) * K;
        const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(wr);
        const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x);
        float acc = 0.f;
        for (int64_t i = lane; i < K / 4; i += SG) {
            const sycl::float4 a = w4[i], b = x4[i];
            acc += a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) {
            if (r < n1) y1[r] = acc;
            else y2[r - n1] = acc;
        }
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
