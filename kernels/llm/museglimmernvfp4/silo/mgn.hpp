// mgn.hpp: what the museglimmernvfp4 silo's kernels share: the repacked layout, the ESIMD decoder that turns it into the matrix
// unit's B operand, and the activations' tiles (mgn.h has the method). The decoder is the qwen4nvfp4 silo's (q4n.hpp), for NVFP4 alone.
//
// The layout: rows in groups of 16 (the array's 16 result columns), a group's inputs in steps of 64, a step 576 bytes: the 4 x 16
// UE4M3 scales [quarter][row], then each quarter's (16 inputs') codes as two rows of 16 dwords: dword (j, row) holds inputs
// 8 j .. 8 j + 7, the even ones in bits 0-15 and the odd ones in bits 16-31, each half's four codes where they need the fewest steps
// to half (FP4_MAG, FP4_SIGN).
#pragma once
#include "ns.h"
#include "ns_internal.hpp"
#include "mgn.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace mgn {
using half = sycl::half;
constexpr int GR = 16;     // rows a group
constexpr int STEP = 64;   // inputs a step
constexpr int SB = 576;    // bytes of a step of a group
constexpr int BLK = MGN_BLOCK;
// where pair p's codes lie in each half of a dword: the lowest of the 3 magnitude bits, the sign bit
constexpr int FP4_MAG[4] = {9, 6, 3, 0}, FP4_SIGN[4] = {15, 12, 14, 13};
// what the summed products are times to undo the decoder's power of two
constexpr float POST = 128.0f;

inline int64_t group_bytes(int64_t cols) { return cols / STEP * SB; }

// ---- the activations' tiles (MGN_TILES): the rows the last tile has room for, element (row, col)'s place
inline int tile_rows(int64_t t) { return t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8; }
inline int64_t tile_at(int64_t t, int64_t cols, int64_t r, int64_t c) {
    const int64_t rc = tile_rows(t);
    return r / 8 * 8 * cols + c / 16 * rc * 16 + r % 8 * 16 + c % 16;
}
// the int8 tiles: a four's inputs lie in the order 0, 2, 1, 3, the weights' and the activations' (what makes the weights' cheap: gemm8.cpp)
inline int64_t four(int64_t c) { return (c & ~int64_t(3)) | (c & 1) << 1 | (c >> 1 & 1); }
inline int64_t i8_at(int64_t cols, int64_t r, int64_t c) { return (r / 8 * (cols / 32) + c / 32) * 256 + r % 8 * 32 + four(c % 32); }

namespace es = sycl::ext::intel::esimd;
namespace xmx = es::xmx;
template <typename T, int N>
using V = es::simd<T, N>;
#define MGN_FN SYCL_ESIMD_FUNCTION inline __attribute__((always_inline))

// a kernel (GRF 128: compiled ahead, ESIMD kernels get 128 registers whatever they ask for - xmx.hpp) that keeps half subnormals (the decoder's intermediate may be one): the thread's
// control register is set (cr0.0: bit 10 half, 7 float, 6 double subnormals); oneAPI 2026.1 refuses the fp_control property
MGN_FN void keep_subnormals() { asm volatile("or (M1_NM, 1) %%cr0(0,0)<1> %%cr0(0,0)<0;1,0> 0x4c0:ud" : : :); }
template <int GRF, typename F>
struct Kernel {
    F f;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        keep_subnormals();
        f(it);
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<GRF>};
    }
};
template <int GRF, typename F>
inline void launch(sycl::queue& q, size_t global, size_t local, F f) {
    q.parallel_for(sycl::nd_range<1>(global, local), Kernel<GRF, F>{f});
}

inline constexpr auto A64 = es::properties{es::alignment<64>};
inline constexpr auto A4 = es::properties{es::alignment<4>};

// A quarter of a step: `s` a row's scale S x 2^7 for both halves of its pairs, d the 2 x 16 dwords of codes. An E2M1 code's 3 low
// bits at half's bits 9-11 are its value x 2^-14 (0.5 a subnormal), so a weight is value x S x 2^-7, exact. The code bits lie in
// the dword so that pair 0 is one mask away, pair 1 a shift and a mask, pairs 2 and 3 two shifts, a select and a mask. (Dword
// arithmetic: the same on 16-bit lanes came out wrong from oneAPI 2026.1's vector backend)
MGN_FN V<half, 32> fp4_half(V<uint32_t, 16> d, V<half, 32> s) {
    V<uint32_t, 16> m = d & 0x8E008E00u;
    V<half, 32> h = m.template bit_cast_view<half>();
    return h * s;
}
// magnitudes from a, signs from b
MGN_FN V<uint32_t, 16> fp4_join(V<uint32_t, 16> a, V<uint32_t, 16> b) {
    return es::bfn<(es::bfn_t::x & es::bfn_t::z) | (es::bfn_t::y & ~es::bfn_t::z)>(a, b, V<uint32_t, 16>(0x0E000E00u));
}
// the B operand of 16 inputs x 16 rows: [8 pairs][16 rows][2] half
MGN_FN V<half, 256> tile_fp4(V<uint32_t, 32> d, V<half, 32> s) {
    V<half, 256> b;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        V<uint32_t, 16> u = d.template select<16, 1>(16 * j);
        b.template select<32, 1>(128 * j) = fp4_half(u, s);
        b.template select<32, 1>(128 * j + 32) = fp4_half(u << 3, s);
        b.template select<32, 1>(128 * j + 64) = fp4_half(fp4_join(u << 6, u << 1), s);
        b.template select<32, 1>(128 * j + 96) = fp4_half(fp4_join(u << 9, u << 2), s);
    }
    return b;
}
// a step's scales as tile_fp4 takes them, quarter q: UE4M3's bits as half's fields are S x 2^-8 (subnormals too), x 2^15
MGN_FN V<half, 32> fp4_scale(V<uint8_t, 64> sc, int q) {
    V<uint16_t, 16> b = sc.template select<16, 1>(16 * q);
    b = b << 7;
    V<uint16_t, 32> p;
    p.template select<16, 2>(0) = b;
    p.template select<16, 2>(1) = b;
    return V<half, 32>(p.template bit_cast_view<half>()) * half(32768.0f);
}

// a step (64 inputs of a group) as read: its bytes; quarter q (16 inputs) decoded
struct Step {
    V<uint8_t, SB> v;
    MGN_FN void load(const uint8_t* p) {
        V<uint32_t, 16> s = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(p), A64);
        V<uint64_t, 64> c = es::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p + 64), A64);
        v.template select<64, 1>(0) = s.template bit_cast_view<uint8_t>();
        v.template select<512, 1>(64) = c.template bit_cast_view<uint8_t>();
    }
    MGN_FN V<half, 256> tile(int q) {
        V<uint8_t, 128> c = v.template select<128, 1>(64 + 128 * q);
        V<uint8_t, 64> sc = v.template select<64, 1>(0);
        V<uint32_t, 32> d = c.template bit_cast_view<uint32_t>();
        return tile_fp4(d, fp4_scale(sc, q));
    }
};
}  // namespace mgn
