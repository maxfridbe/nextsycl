// pack.cpp: the museglimmernvfp4 silo's repacking at load (mgn.h, mgn.hpp's layout), the check's way back - plain scalar code, written
// apart from the products' vector decoder so that one tests the other - and the expansion to half rows for the shared GEMM.
#include "mgn.hpp"

namespace mgn {
// input k (0..7) of a dword: its nibble into place and back (mgn.hpp's FP4_MAG, FP4_SIGN)
inline uint32_t fp4_put(uint32_t n, int k) {
    const int p = (k & 7) >> 1, o = (k & 1) * 16;
    return ((n & 7u) << (FP4_MAG[p] + o)) | ((n >> 3) << (FP4_SIGN[p] + o));
}
inline uint32_t fp4_get(uint32_t d, int k) {
    const int p = (k & 7) >> 1, o = (k & 1) * 16;
    return ((d >> (FP4_MAG[p] + o)) & 7u) | (((d >> (FP4_SIGN[p] + o)) & 1u) << 3);
}
inline float e2m1(uint32_t n) {
    const uint32_t e = (n >> 1) & 3u, m = n & 1u;
    const float v = e == 0u ? 0.5f * (float) m : (1.0f + 0.5f * (float) m) * (float) (1u << (e - 1));
    return (n & 8u) ? -v : v;
}
inline float ue4m3(uint32_t x) {
    const int e = (int) ((x >> 3) & 15u), m = (int) (x & 7u);
    return e == 0 ? sycl::ldexp((float) m, -9) : sycl::ldexp((float) (8 + m), e - 10);
}
// a repacked matrix's value (r, k), without the matrix's scale
inline float value(const uint8_t* p, int64_t gb, int64_t r, int64_t k) {
    const int64_t row = r % GR;
    const uint8_t* sp = p + r / GR * gb + k / STEP * SB;
    const int q = (int) (k % STEP / 16), kk = (int) (k % 16);
    const uint32_t d = *reinterpret_cast<const uint32_t*>(sp + 64 + q * 128 + (kk / 8) * 64 + row * 4);
    return e2m1(fp4_get(d, kk)) * ue4m3(sp[q * GR + row]);
}

// a thread a group's step: its 64 inputs x 16 rows as the products decode them, written in rows
template <typename T>
void rows_launch(sycl::queue& q, const uint8_t* w, int64_t rows, int64_t cols, T* out) {
    const int64_t steps = cols / STEP, groups = rows / GR, gb = group_bytes(cols);
    launch<128>(q, (size_t) (groups * steps), 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int64_t at = (int64_t) it.get_global_id(0), g = at / steps, st = at % steps;
        Step s;
        s.load(w + g * gb + st * SB);
        // [row][64 inputs]
        V<half, 1024> v;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            V<half, 256> b = s.tile(t);
            // pair p of every row: 16 rows' two halves as a dword each, 64 halves (32 dwords) apart in v
            V<uint32_t, 128> d = b.template bit_cast_view<uint32_t>();
            auto vd = v.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int p = 0; p < 8; ++p) vd.template select<16, 32>(8 * t + p) = V<uint32_t, 16>(d.template select<16, 1>(16 * p));
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            V<half, 64> x = v.template select<64, 1>(64 * r);
            T* o = out + (g * GR + r) * cols + st * STEP;
            if constexpr (sizeof(T) == 4) {
                es::block_store<float, 64>(o, V<float, 64>(V<float, 64>(x) * POST), A4);
            } else {
                V<half, 64> y = x * half(POST);
                V<uint32_t, 32> yd = y.template bit_cast_view<uint32_t>();
                es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(o), yd, A4);
            }
        }
    });
}
}  // namespace mgn

extern "C" {

int ns_mgn_supported(int64_t rows, int64_t cols) {
    return rows > 0 && rows % mgn::GR == 0 && cols > 0 && cols % mgn::BLK == 0 && cols <= 65536 ? 1 : 0;
}

size_t ns_mgn_bytes(int64_t rows, int64_t cols) { return (size_t) (rows / mgn::GR * mgn::group_bytes(cols)); }

int ns_mgn_pack(ns_gpu* g, const void* src, int64_t src_rows, int64_t cols, const int32_t* map, int64_t rows, void* dst, int64_t dst_cols, int64_t at_col) {
    NS_TRY
    using namespace mgn;
    if (!ns_mgn_supported(rows, dst_cols) || cols % BLK != 0 || at_col % STEP != 0 || at_col < 0 || at_col + cols > dst_cols || src_rows % 128 != 0 || (!map && rows > src_rows)) return ns_fail("ns_mgn_pack: a shape it does not take");
    const auto* codes = static_cast<const uint8_t*>(src);
    const uint8_t* scales = codes + src_rows * cols / 2;
    auto* out = static_cast<uint8_t*>(dst);
    const int64_t gb = group_bytes(dst_cols), steps = cols / STEP, s0 = at_col / STEP;
    // a work-item a (step, row): its scales and 8 dwords
    g->q.parallel_for(sycl::range<1>((size_t) (rows * steps)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i % rows, st = i / rows, row = r % GR;
        const int64_t sr = map ? (int64_t) map[r] : r;
        uint8_t* o = out + r / GR * gb + (s0 + st) * SB;
        const uint8_t* c = codes + sr * (cols / 2) + st * (STEP / 2);
        for (int q = 0; q < 4; ++q) {
            // (the tile of 128 rows x 4 scales is this step's)
            const uint8_t s = scales[((sr / 128) * steps + st) * 512 + (sr & 31) * 16 + ((sr & 127) >> 5) * 4 + q] & 0x7F;
            o[q * GR + row] = s == 0x7F ? (uint8_t) 0 : s;
            for (int j = 0; j < 2; ++j) {
                uint32_t w = 0;
                for (int k = 0; k < 8; ++k) {
                    const int in = 16 * q + 8 * j + k;
                    const uint32_t b = c[in / 2], n = (in & 1) ? (b >> 4) : (b & 15u);
                    w |= fp4_put(n == 8u ? 0u : n, k);
                }
                *reinterpret_cast<uint32_t*>(o + 64 + q * 128 + j * 64 + row * 4) = w;
            }
        }
    });
    return 0;
    NS_CATCH
}

int ns_mgn_unpack_f32(ns_gpu* g, const void* w, int64_t rows, int64_t cols, float* out) {
    NS_TRY
    using namespace mgn;
    if (!ns_mgn_supported(rows, cols)) return ns_fail("ns_mgn_unpack_f32: a shape it does not take");
    const auto* p = static_cast<const uint8_t*>(w);
    const int64_t gb = group_bytes(cols);
    g->q.parallel_for(sycl::range<1>((size_t) (rows * cols)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        out[i] = value(p, gb, i / cols, i % cols);
    });
    return 0;
    NS_CATCH
}

int ns_mgn_decode_f32(ns_gpu* g, const void* w, int64_t rows, int64_t cols, float* out) {
    NS_TRY
    if (!ns_mgn_supported(rows, cols)) return ns_fail("ns_mgn_decode_f32: a shape it does not take");
    mgn::rows_launch(g->q, static_cast<const uint8_t*>(w), rows, cols, out);
    return 0;
    NS_CATCH
}

int ns_mgn_f16(ns_gpu* g, const void* w, int64_t rows, int64_t cols, uint16_t* out) {
    NS_TRY
    if (!ns_mgn_supported(rows, cols)) return ns_fail("ns_mgn_f16: a shape it does not take");
    mgn::rows_launch(g->q, static_cast<const uint8_t*>(w), rows, cols, out);
    return 0;
    NS_CATCH
}

}  // extern "C"
