// pack.cpp: the qwen4nvfp4 silo's repacking at load (q4n.h, q4n.hpp's layout) and the check's way back: plain scalar code,
// written apart from the products' vector decoders so that one tests the other.
#include "q4n.hpp"

namespace q4n {
// input k's place in a group's packed codes: pairs of inputs, 16 rows of them
inline int64_t vnni(int64_t k, int64_t row) { return (k / 2) * 2 * GR + row * 2 + (k & 1); }

// the E2M1 nibble of input i (0..63) of an NVFP4 block's 32 code bytes; -0 as +0
inline uint32_t fp4_code(const uint8_t* c, int i) {
    const int g = i / 16, j = i % 16;
    const uint32_t b = c[8 * g + (j & 7)], n = j < 8 ? (b & 15u) : (b >> 4);
    return n == 8u ? 0u : n;
}
// Q2_0's code (q + 1, four a byte) as an E2M1 nibble: -1, 0, 1, 2
inline uint32_t q2_code(const uint8_t* c, int i) {
    const uint32_t q = (c[i / 4] >> (2 * (i % 4))) & 3u;
    return q == 0u ? 0xAu : q == 1u ? 0u : q == 2u ? 2u : 4u;
}
// input k (0..7) of a dword: its nibble into place and back (q4n.hpp's FP4_MAG, FP4_SIGN)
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
inline float e4m3(uint32_t x) {
    const float v = ue4m3(x & 127u);
    return (x & 128u) ? -v : v;
}
}  // namespace q4n

extern "C" {

int ns_q4n_supported(int form, int64_t rows, int64_t cols) {
    const bool known = form == Q4N_I8 || form == Q4N_E4M3 || form == Q4N_F16 || form == Q4N_NVFP4 || form == Q4N_Q2_0;
    return known && rows > 0 && rows % 4 == 0 && cols >= q4n::STEP && cols % q4n::STEP == 0 && cols <= 65536 ? 1 : 0;
}

size_t ns_q4n_packed_bytes(int form, int64_t rows, int64_t cols) {
    return (size_t) ((rows + q4n::GR - 1) / q4n::GR * q4n::group_bytes(form, cols));
}

int ns_q4n_pack(ns_gpu* g, int form, const void* raw, int64_t raw_stride, int64_t rows, int64_t cols, void* dst, int64_t dst_stride, int64_t count) {
    NS_TRY
    using namespace q4n;
    if (!ns_q4n_supported(form, rows, cols) || count < 1) return ns_fail("ns_q4n_pack: a form or shape it does not take");
    const auto* src = static_cast<const uint8_t*>(raw);
    auto* out = static_cast<uint8_t*>(dst);
    const int64_t groups = (rows + GR - 1) / GR, gb = group_bytes(form, cols), steps = cols / STEP;
    if (fp4_form(form)) {
        const int64_t bb = form == Q4N_NVFP4 ? 36 : 18, rb = steps * bb;
        // a work-item a (matrix, group, step, row): its scales and 8 dwords
        g->q.parallel_for(sycl::range<1>((size_t) (count * groups * steps * GR)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], row = i % GR, st = i / GR % steps, gr = i / (GR * steps) % groups, mt = i / (GR * steps * groups);
            uint8_t* o = out + mt * dst_stride + gr * gb + st * FP4_STEP;
            const int64_t r = gr * GR + row;
            const uint8_t* b = r < rows ? src + mt * raw_stride + r * rb + st * bb : nullptr;
            if (form == Q4N_NVFP4) {
                for (int q = 0; q < 4; ++q) {
                    const uint8_t s = b ? (uint8_t) (b[q] & 0x7F) : (uint8_t) 0;
                    o[q * GR + row] = s == 0x7F ? (uint8_t) 0 : s;
                }
            } else {
                // d x 2^13 as half (exact: the exponent moved; the loader checks |d| < 7.99)
                uint16_t h = 0;
                if (b) {
                    const float d = (float) sycl::bit_cast<half>((uint16_t) (b[0] | (b[1] << 8)));
                    h = sycl::bit_cast<uint16_t>((half) (d * 8192.0f));
                }
                o[2 * row] = (uint8_t) h;
                o[2 * row + 1] = (uint8_t) (h >> 8);
                o[32 + 2 * row] = 0;
                o[32 + 2 * row + 1] = 0;
            }
            for (int q = 0; q < 4; ++q)
                for (int j = 0; j < 2; ++j) {
                    uint32_t w = 0;
                    if (b)
                        for (int k = 0; k < 8; ++k) {
                            const int in = 16 * q + 8 * j + k;
                            const uint32_t n = form == Q4N_NVFP4 ? fp4_code(b + 4, in) : q2_code(b + 2, in);
                            w |= fp4_put(n, k);
                        }
                    *reinterpret_cast<uint32_t*>(o + 64 + q * 128 + j * 64 + row * 4) = w;
                }
        });
        return 0;
    }
    const int64_t vb = form == Q4N_F16 ? 2 : 1;
    g->q.parallel_for(sycl::range<1>((size_t) (count * groups * GR * cols / 2)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], hc = cols / 2, pr = i % hc, row = i / hc % GR, gr = i / (hc * GR) % groups, mt = i / (hc * GR * groups);
        const int64_t r = gr * GR + row;
        const uint8_t* s = src + mt * raw_stride + r * cols * vb + pr * 2 * vb;
        uint8_t* o = out + mt * dst_stride + gr * gb + (pr * 2 * GR + row * 2) * vb;
        for (int64_t b = 0; b < 2 * vb; ++b) o[b] = r < rows ? s[b] : (uint8_t) 0;
    });
    return 0;
    NS_CATCH
}

int ns_q4n_unpack_f32(ns_gpu* g, int form, const void* w, int64_t rows, int64_t cols, float* out) {
    NS_TRY
    using namespace q4n;
    if (!ns_q4n_supported(form, rows, cols)) return ns_fail("ns_q4n_unpack_f32: a form or shape it does not take");
    const auto* p = static_cast<const uint8_t*>(w);
    const int64_t gb = group_bytes(form, cols);
    g->q.parallel_for(sycl::range<1>((size_t) (rows * cols)), [=](sycl::id<1> id) {
        const int64_t r = (int64_t) id[0] / cols, k = (int64_t) id[0] % cols, row = r % GR;
        const uint8_t* gp = p + r / GR * gb;
        float v;
        if (form == Q4N_NVFP4 || form == Q4N_Q2_0) {
            const uint8_t* sp = gp + k / STEP * FP4_STEP;
            const int q = (int) (k % STEP / 16), kk = (int) (k % 16);
            const uint32_t d = *reinterpret_cast<const uint32_t*>(sp + 64 + q * 128 + (kk / 8) * 64 + row * 4);
            const float c = e2m1(fp4_get(d, kk));
            if (form == Q4N_NVFP4) v = c * ue4m3(sp[q * GR + row]);
            else v = c * ((float) sycl::bit_cast<half>((uint16_t) (sp[2 * row] | (sp[2 * row + 1] << 8))) / 8192.0f);
        } else {
            const int64_t at = vnni(k, row);
            if (form == Q4N_F16) v = (float) reinterpret_cast<const half*>(gp)[at];
            else if (form == Q4N_I8) v = (float) reinterpret_cast<const int8_t*>(gp)[at];
            else v = e4m3(gp[at]);
        }
        out[id[0]] = v;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
