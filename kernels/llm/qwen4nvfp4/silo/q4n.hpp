// q4n.hpp: what the qwen4nvfp4 silo's kernels share: the repacked layout and the ESIMD decoders that turn it into the
// matrix unit's B operand (q4n.h has the method).
//
// The layout: rows in groups of 16 (the array's 16 result columns), a group's inputs in steps of 64. The B operand of a half
// DPAS is 16 inputs x 16 rows: [8 input pairs][16 rows][2] half.
//   int8 / E4M3  the codes in that order, one byte each: 256 bytes a tile of 16 inputs, 16 x cols bytes a group
//   half         the operand itself: 512 bytes a tile
//   NVFP4        a step is 576 bytes: the 4 x 16 UE4M3 scales [quarter][row], then each quarter's (16 inputs') codes as two
//                rows of 16 dwords: dword (j, row) holds inputs 8 j .. 8 j + 7, the even ones in bits 0-15 and the odd ones in
//                bits 16-31, each half's four codes where they need the fewest steps to half (FP4_MAG, FP4_SIGN)
//   Q2_0         as NVFP4, its 2-bit codes widened to E2M1's, the first 32 bytes a half scale a row (all 64 inputs')
#pragma once
#include "ns.h"
#include "ns_internal.hpp"
#include "q4n.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <functional>

namespace q4n {
using half = sycl::half;
constexpr int GR = 16;         // rows a group
constexpr int STEP = 64;       // inputs a step
constexpr int FP4_STEP = 576;  // bytes of an NVFP4 step of a group
// where pair p's codes lie in each half of an NVFP4 dword: the lowest of the 3 magnitude bits, the sign bit
constexpr int FP4_MAG[4] = {9, 6, 3, 0}, FP4_SIGN[4] = {15, 12, 14, 13};

inline bool fp4_form(int form) { return form == Q4N_NVFP4 || form == Q4N_Q2_0; }
// bytes of a group of 16 rows of `cols` inputs
inline int64_t group_bytes(int form, int64_t cols) {
    return fp4_form(form) ? cols / STEP * FP4_STEP : (form == Q4N_F16 ? 2 : 1) * GR * cols;
}
// what the summed products are times to undo the decoders' powers of two (the decoders below)
inline float post_of(int form) {
    switch (form) {
        case Q4N_E4M3: return 256.0f;
        case Q4N_NVFP4: return 128.0f;
        case Q4N_Q2_0: return 2.0f;
        default: return 1.0f;
    }
}

namespace es = sycl::ext::intel::esimd;
namespace xmx = es::xmx;
template <typename T, int N>
using V = es::simd<T, N>;
#define Q4N_FN SYCL_ESIMD_FUNCTION inline __attribute__((always_inline))

// a kernel of 128 or 256 registers a thread that keeps half subnormals (a decoder's intermediate may be one). oneAPI 2026.1
// has a kernel property for that (fp_control) and refuses it for every kernel, ESIMD's too: the thread's control register
// is set instead (cr0.0: bit 10 half, 7 float, 6 double subnormals)
Q4N_FN void keep_subnormals() { asm volatile("or (M1_NM, 1) %%cr0(0,0)<1> %%cr0(0,0)<0;1,0> 0x4c0:ud" : : :); }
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

// an int8 tile: every code exact in half
Q4N_FN V<half, 256> tile_i8(V<int8_t, 256> c) {
    V<half, 256> b;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        V<int16_t, 32> w = c.template select<32, 1>(32 * i);
        b.template select<32, 1>(32 * i) = V<half, 32>(w);
    }
    return b;
}
// an E4M3 tile: the code's 7 low bits as half's exponent and mantissa fields are its value x 2^-8, subnormals too
Q4N_FN V<half, 256> tile_e4m3(V<uint8_t, 256> c) {
    V<uint16_t, 256> b;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        V<uint16_t, 32> w = c.template select<32, 1>(32 * i);
        w = w << 8;
        V<int16_t, 32> h = w.template bit_cast_view<int16_t>();
        h = h >> 1;   // (arithmetic: the sign stays at 15 and lands on 14 too, masked out)
        V<uint16_t, 32> u = h.template bit_cast_view<uint16_t>();
        b.template select<32, 1>(32 * i) = u & (uint16_t) 0xBF80;
    }
    return b.template bit_cast_view<half>();
}
// a quarter of an NVFP4 step: `s` a row's scale S x 2^7 for both halves of its pairs, d the 2 x 16 dwords of codes. An E2M1
// code's 3 low bits at half's bits 9-11 are its value x 2^-14 (0.5 a subnormal), so a weight is value x S x 2^-7, exact.
// The code bits lie in the dword (FP4_MAG, FP4_SIGN) so that pair 0 is one mask away, pair 1 a shift and a mask, pairs 2 and
// 3 two shifts, a select and a mask: 15 operations for 4 pairs of 16 rows, the multiply by the scale among them. (Dword
// arithmetic: the same on 16-bit lanes came out wrong from oneAPI 2026.1's vector backend)
Q4N_FN V<half, 32> fp4_half(V<uint32_t, 16> d, V<half, 32> s) {
    V<uint32_t, 16> m = d & 0x8E008E00u;
    V<half, 32> h = m.template bit_cast_view<half>();
    return h * s;
}
// magnitudes from a, signs from b
Q4N_FN V<uint32_t, 16> fp4_join(V<uint32_t, 16> a, V<uint32_t, 16> b) {
    return es::bfn<(es::bfn_t::x & es::bfn_t::z) | (es::bfn_t::y & ~es::bfn_t::z)>(a, b, V<uint32_t, 16>(0x0E000E00u));
}
Q4N_FN V<half, 256> tile_fp4(V<uint32_t, 32> d, V<half, 32> s) {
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
Q4N_FN V<half, 32> fp4_scale(V<uint8_t, 64> sc, int q) {
    V<uint16_t, 16> b = sc.template select<16, 1>(16 * q);
    b = b << 7;
    V<uint16_t, 32> p;
    p.template select<16, 2>(0) = b;
    p.template select<16, 2>(1) = b;
    return V<half, 32>(p.template bit_cast_view<half>()) * half(32768.0f);
}
// Q2_0's: the stored half (d x 2^13) of each row for both halves of its pairs
Q4N_FN V<half, 32> q2_scale(V<uint8_t, 64> sc) {
    V<uint16_t, 32> all = sc.template bit_cast_view<uint16_t>();
    V<uint16_t, 32> p;
    p.template select<16, 2>(0) = all.template select<16, 1>(0);
    p.template select<16, 2>(1) = all.template select<16, 1>(0);
    return p.template bit_cast_view<half>();
}

// a step (64 inputs of a group) as read: its bytes; tile q (16 inputs) decoded
template <int FORM>
struct Step {
    static constexpr bool FP4 = FORM == Q4N_NVFP4 || FORM == Q4N_Q2_0;
    static constexpr int BYTES = FP4 ? FP4_STEP : FORM == Q4N_F16 ? 2048 : 1024;
    V<uint8_t, BYTES> v;
    Q4N_FN void load(const uint8_t* p) {
        if constexpr (FP4) {
            V<uint32_t, 16> s = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(p), A64);
            V<uint64_t, 64> c = es::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p + 64), A64);
            v.template select<64, 1>(0) = s.template bit_cast_view<uint8_t>();
            v.template select<512, 1>(64) = c.template bit_cast_view<uint8_t>();
        } else {
#pragma unroll
            for (int i = 0; i < BYTES / 512; ++i) {
                V<uint64_t, 64> c = es::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p + 512 * i), A64);
                v.template select<512, 1>(512 * i) = c.template bit_cast_view<uint8_t>();
            }
        }
    }
    Q4N_FN V<half, 256> tile(int q) {
        if constexpr (FP4) {
            V<uint8_t, 128> c = v.template select<128, 1>(64 + 128 * q);
            V<uint8_t, 64> sc = v.template select<64, 1>(0);
            V<uint32_t, 32> d = c.template bit_cast_view<uint32_t>();
            if constexpr (FORM == Q4N_NVFP4) return tile_fp4(d, fp4_scale(sc, q));
            else return tile_fp4(d, q2_scale(sc));
        } else if constexpr (FORM == Q4N_F16) {
            V<uint8_t, 512> c = v.template select<512, 1>(512 * q);
            return c.template bit_cast_view<half>();
        } else {
            V<uint8_t, 256> c = v.template select<256, 1>(256 * q);
            if constexpr (FORM == Q4N_I8) return tile_i8(c.template bit_cast_view<int8_t>());
            else return tile_e4m3(c);
        }
    }
};

// a tile of 16 inputs of a row-scaled matrix, read and decoded
template <int FORM>
Q4N_FN V<half, 256> tile_at(const uint8_t* p) {
    if constexpr (FORM == Q4N_F16) {
        V<uint64_t, 64> c = es::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), A64);
        return c.template bit_cast_view<half>();
    } else {
        V<uint64_t, 32> c = es::block_load<uint64_t, 32>(reinterpret_cast<const uint64_t*>(p), A64);
        if constexpr (FORM == Q4N_I8) return tile_i8(c.template bit_cast_view<int8_t>());
        else return tile_e4m3(c.template bit_cast_view<uint8_t>());
    }
}

template <int N>
Q4N_FN V<float, N> sigmoid_v(V<float, N> x) {
    V<float, N> e = es::exp(V<float, N>(-x));
    return 1.0f / (1.0f + e);
}
}  // namespace q4n
