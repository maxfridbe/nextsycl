// moe.cpp: the nemochonk silo's prompt-pass experts on XMX (ncs.h: ns_ncs_moe_gemm) - the nemotronh silo's moe_gemm
// (nhs.cpp, copied: a work-group a tile of up to 64 rows of one expert, the output 64 rows at a time; a step of 32
// inputs: each of its 64 lanes decodes one output row's 32 weights into a half tile in local memory, then its 4
// sub-groups of 16 multiply their rows against it, half DPAS 8 x 16 x 16 with float sums), with decoders for the types
// NemoChonk's files hold (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS, MXFP4) and the up projection's output through llama.cpp's
// relu clamp: relu(16 tanh(v / 16))^2, as half. No expansion of the matrix to memory, one launch a projection.
#include "ns.h"
#include "ns_internal.hpp"
#include "ncs.h"
#include "common.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <algorithm>
#include <cstdint>

#include "ns_gguf.h"

namespace {
using namespace ncsilo;
namespace jm = sycl::ext::oneapi::experimental::matrix;

inline uint32_t word_of(const sycl::int4& v, int i) { return uint32_t(i == 0 ? v.x() : i == 1 ? v.y() : i == 2 ? v.z() : v.w()); }
inline float h2f(const uint8_t* p) { return (float) sycl::bit_cast<sycl::half>(uint16_t(p[0] | (p[1] << 8))); }

// a sub-block's 32 weights: int8 values lo (0-15) and hi (16-31), each value * s0 + off (the first 16) or * s1 + off1
// (the rest)
struct DW {
    sycl::int4 lo, hi;
    float s0, s1, off, off1;
    DW(sycl::int4 l, sycl::int4 h, float a, float b, float o) : lo(l), hi(h), s0(a), s1(b), off(o), off1(o) {}
    DW(sycl::int4 l, sycl::int4 h, float a, float b, float o, float o1) : lo(l), hi(h), s0(a), s1(b), off(o), off1(o1) {}
    DW() : lo(0), hi(0), s0(0.f), s1(0.f), off(0.f), off1(0.f) {}
};

inline sycl::int4 pack16(const int* v) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = uint32_t(uint8_t(v[4 * i])) | (uint32_t(uint8_t(v[4 * i + 1])) << 8) | (uint32_t(uint8_t(v[4 * i + 2])) << 16) |
                                       (uint32_t(uint8_t(v[4 * i + 3])) << 24);
    return sycl::int4(int(w[0]), int(w[1]), int(w[2]), int(w[3]));
}

// Q4_K (144-byte blocks, 16-byte aligned): sub-block j of block b: the nibbles (j odd: high) of qs[32 (j / 2) ..]
struct DecQ4K {
    static constexpr int BYTES = 144, PER = 8;
    static DW dec(const uint8_t* rp, int sb) {
        const uint8_t* p = rp + std::size_t(sb / 8) * BYTES;
        const int j = sb % 8;
        const sycl::int4 hd = *reinterpret_cast<const sycl::int4*>(p);
        const uint32_t dmw = uint32_t(hd.x()), sc[3] = {uint32_t(hd.y()), uint32_t(hd.z()), uint32_t(hd.w())};
        float s, m;
        k4_scale_min(sc, j, s, m);
        const float d = (float) sycl::bit_cast<sycl::half>(uint16_t(dmw & 0xffff)), dmin = (float) sycl::bit_cast<sycl::half>(uint16_t(dmw >> 16));
        const sycl::int4* q = reinterpret_cast<const sycl::int4*>(p + 16 + 32 * (j / 2));
        const int sh = 4 * (j % 2);
        auto nib = [&](sycl::int4 v) {
            return sycl::int4((v.x() >> sh) & 0x0f0f0f0f, (v.y() >> sh) & 0x0f0f0f0f, (v.z() >> sh) & 0x0f0f0f0f, (v.w() >> sh) & 0x0f0f0f0f);
        };
        return DW{nib(q[0]), nib(q[1]), d * s, d * s, -dmin * m};
    }
};
// Q5_K (176-byte blocks): Q4_K's nibbles with bit j of qh[l] as bit 4
struct DecQ5K {
    static constexpr int BYTES = 176, PER = 8;
    static DW dec(const uint8_t* rp, int sb) {
        const uint8_t* p = rp + std::size_t(sb / 8) * BYTES;
        const int j = sb % 8;
        const sycl::int4 hd = *reinterpret_cast<const sycl::int4*>(p);
        const uint32_t dmw = uint32_t(hd.x()), sc[3] = {uint32_t(hd.y()), uint32_t(hd.z()), uint32_t(hd.w())};
        float s, m;
        k4_scale_min(sc, j, s, m);
        const float d = (float) sycl::bit_cast<sycl::half>(uint16_t(dmw & 0xffff)), dmin = (float) sycl::bit_cast<sycl::half>(uint16_t(dmw >> 16));
        const sycl::int4* qh = reinterpret_cast<const sycl::int4*>(p + 16);
        const sycl::int4* q = reinterpret_cast<const sycl::int4*>(p + 48 + 32 * (j / 2));
        const int sh = 4 * (j % 2);
        auto val = [&](sycl::int4 v, sycl::int4 h) {
            auto one = [&](int a, int b) { return ((a >> sh) & 0x0f0f0f0f) | (((b >> j) & 0x01010101) << 4); };
            return sycl::int4(one(v.x(), h.x()), one(v.y(), h.y()), one(v.z(), h.z()), one(v.w(), h.w()));
        };
        return DW{val(q[0], qh[0]), val(q[1], qh[1]), d * s, d * s, -dmin * m};
    }
};
// Q6_K (210-byte blocks, 2-byte aligned): sub-block j = half h (j / 4), group gg (j % 4); value l: the nibble (gg >> 1)
// of ql[64 h + 32 (gg & 1) + l], bits 2 gg of qh[32 h + l] as bits 4-5, less 32; scales sc[8 h + l / 16 + 2 gg]
struct DecQ6K {
    static constexpr int BYTES = 210, PER = 8;
    static DW dec(const uint8_t* rp, int sb) {
        const uint8_t* p = rp + std::size_t(sb / 8) * BYTES;
        const int j = sb % 8, h = j / 4, gg = j % 4;
        const int lsh = 4 * (gg >> 1), hsh = 2 * gg;
        const uint8_t* ql = p + 64 * h + 32 * (gg & 1);
        const uint8_t* qh = p + 128 + 32 * h;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
        const float d = h2f(p + 208);
        DW w;
        sycl::int4 out[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const sycl::int4 a = load16_a2(ql + 16 * half), b = load16_a2(qh + 16 * half);
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo4 = (word_of(a, i) >> lsh) & 0x0f0f0f0fu, hi2 = ((word_of(b, i) >> hsh) & 0x03030303u) << 4;
                // q - 32 a byte with no borrow across bytes: (q + 128 - 32) ^ 128 (q is 0..63)
                o[i] = (((lo4 | hi2) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            }
            out[half] = sycl::int4(int(o[0]), int(o[1]), int(o[2]), int(o[3]));
        }
        w.lo = out[0];
        w.hi = out[1];
        w.s0 = d * (float) sc[8 * h + 2 * gg];
        w.s1 = d * (float) sc[8 * h + 2 * gg + 1];
        w.off = 0.f;
        return w;
    }
};
// Q3_K (110-byte blocks, 2-byte aligned): sub-block j = half h (j / 4), shift jj (j % 4); value l: bits 2 jj of
// qs[32 h + l], less 4 where bit 4 h + jj of hmask[l] is clear; scales (6-bit, less 32) 8 h + 2 jj (+1 for l >= 16)
struct DecQ3K {
    static constexpr int BYTES = 110, PER = 8;
    static DW dec(const uint8_t* rp, int sb) {
        const uint8_t* p = rp + std::size_t(sb / 8) * BYTES;
        const int j = sb % 8, h = j / 4, jj = j % 4;
        const uint8_t* sc = p + 96;
        auto scale = [&](int k) {
            const int low = k < 8 ? (sc[k] & 0xf) : (sc[k - 8] >> 4);
            const int hi = (sc[8 + k % 4] >> (2 * (k / 4))) & 3;
            return (low | (hi << 4)) - 32;
        };
        const float d = h2f(p + 108);
        int v[32];
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int q = (p[32 + 32 * h + l] >> (2 * jj)) & 3;
            v[l] = q - ((p[l] >> (4 * h + jj)) & 1 ? 0 : 4);
        }
        return DW{pack16(v), pack16(v + 16), d * (float) scale(8 * h + 2 * jj), d * (float) scale(8 * h + 2 * jj + 1), 0.f};
    }
};
// Q2_K (84-byte blocks: scales[16], qs[64], d, dmin): sub-block j = half h (j / 4), shift jj (j % 4); value l: bits 2 jj
// of qs[32 h + l]; scale byte 8 h + 2 jj (+1 for l >= 16): its low nibble times d, its high one times dmin taken off
struct DecQ2K {
    static constexpr int BYTES = 84, PER = 8;
    static DW dec(const uint8_t* rp, int sb) {
        const uint8_t* p = rp + std::size_t(sb / 8) * BYTES;
        const int j = sb % 8, h = j / 4, jj = j % 4;
        const float d = h2f(p + 80), dmin = h2f(p + 82);
        const int s0 = p[8 * h + 2 * jj], s1 = p[8 * h + 2 * jj + 1];
        int v[32];
#pragma unroll
        for (int l = 0; l < 32; ++l) v[l] = (p[16 + 32 * h + l] >> (2 * jj)) & 3;
        return DW{pack16(v), pack16(v + 16), d * (float) (s0 & 0xf), d * (float) (s1 & 0xf), -dmin * (float) (s0 >> 4), -dmin * (float) (s1 >> 4)};
    }
};
// IQ2_XXS (66-byte blocks: d, then 8 x (four grid indices, then seven-bit signs x 4 and a 4-bit scale)): sub-block ib's
// 32 values from iq2xxs_grid with their signs (ksigns: the 7 bits and their parity), scale d (0.5 + s) / 4
struct DecIQ2XXS {
    static constexpr int BYTES = 66, PER = 8;
    static DW dec(const uint8_t* rp, int sb) {
        const uint8_t* p = rp + std::size_t(sb / 8) * BYTES;
        const int ib = sb % 8;
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(p + 2) + 4 * ib;
        const uint32_t a0 = uint32_t(q2[0]) | (uint32_t(q2[1]) << 16), a1 = uint32_t(q2[2]) | (uint32_t(q2[3]) << 16);
        const float db = h2f(p) * (0.5f + (float) (a1 >> 28)) * 0.25f;
        int v[32];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t gr = iq2xxs_grid[(a0 >> (8 * l)) & 255];
            uint32_t sg = (a1 >> (7 * l)) & 127;
            sg |= (uint32_t(sycl::popcount(sg)) & 1u) << 7;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int g = int((gr >> (8 * e)) & 0xff);
                v[8 * l + e] = (sg >> e) & 1 ? -g : g;
            }
        }
        return DW{pack16(v), pack16(v + 16), db, db, 0.f};
    }
};
// Q8_0 (34-byte blocks of 32, 2-byte aligned): block sb
struct DecQ80 {
    static constexpr int BYTES = 34, PER = 1;
    static DW dec(const uint8_t* rp, int sb) {
        const uint8_t* p = rp + std::size_t(sb) * BYTES;
        const float d = h2f(p);
        return DW{load16_a2(p + 2), load16_a2(p + 18), d, d, 0.f};
    }
};
// MXFP4 (17-byte blocks of 32): block sb, values 0-15 the low nibbles, 16-31 the high, ggml's doubled FP4 values times
// half the block's E8M0 power of two
struct DecMXFP4 {
    static constexpr int BYTES = 17, PER = 1;
    static DW dec(const uint8_t* rp, int sb) {
        const uint8_t* p = rp + std::size_t(sb) * BYTES;
        const uint32_t e = p[0];
        const float d = sycl::bit_cast<float>(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));
        int lo[16], hi[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            lo[i] = kvalues_mxfp4[p[1 + i] & 0xf];
            hi[i] = kvalues_mxfp4[p[1 + i] >> 4];
        }
        return DW{pack16(lo), pack16(hi), d, d, 0.f};
    }
};

template <typename D>
int64_t row_bytes(int K) { return int64_t(K / (32 * D::PER)) * D::BYTES; }

// each sub-group a quarter of the tile's rows (MA tiles of 8) against all 64 columns (4 B tiles): its A tiles each used
// 4 times (nemotronh's measurements: 64 columns a sub-group and 64-row tiles were best)
template <typename D, int MT>
void moe_gemm(sycl::queue& q, const uint8_t* base, int64_t stride, int64_t rb, const int32_t* tiles, int ntiles, const sycl::half* x, int K, int N,
              float* yf, sycl::half* yh, float limit) {
    constexpr int SGS = 16, NSG = 4, NT = 64, WG = NSG * SGS, KSB = 4, NB = 4, MA = MT / 8 / NSG;
    constexpr int TILE = KSB * 16 * NT;
    static_assert(TILE >= MT * NT, "the output stage fits the tile");
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> bt(sycl::range<1>(TILE), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ntiles * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0), sgi = lid / SGS;
            uint32_t* tl = bt.get_multi_ptr<sycl::access::decorated::no>().get();
            float* sp = reinterpret_cast<float*>(tl);
            const int ti = (int) it.get_group(0);
            const int e = tiles[3 * ti], a = tiles[3 * ti + 1], m = tiles[3 * ti + 2];
            const uint8_t* wb = base + std::size_t(e) * stride;
            const int nsb = K / 32;
            for (int n0 = 0; n0 < N; n0 += NT) {
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> acc[MA][NB];
#pragma unroll
                for (int i = 0; i < MA; ++i)
#pragma unroll
                    for (int j = 0; j < NB; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);
                const int n = n0 + lid;
                const uint8_t* rp = wb + std::size_t(n < N ? n : N - 1) * rb;
                for (int s0 = 0; s0 < nsb; s0 += KSB) {
                    DW w[KSB];
#pragma unroll
                    for (int j = 0; j < KSB; ++j) w[j] = D::dec(rp, sycl::min(s0 + j, nsb - 1));
                    sycl::group_barrier(it.get_group());   // (the tiles' last readers done)
#pragma unroll
                    for (int j = 0; j < KSB; ++j) {
                        const bool live = n < N && s0 + j < nsb;
                        // a dword's 4 int8 -> 2 half pairs exactly (biased bytes in the mantissa of 1024, less 1152), then
                        // one packed half multiply-add a pair
                        const sycl::half2 hs0(w[j].s0), hs1(w[j].s1), off0(w[j].off), off1(w[j].off1), bias(1152.0f);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t xw = word_of(i < 4 ? w[j].lo : w[j].hi, i % 4) ^ 0x80808080u;
                            const uint32_t pl = (xw & 0xffu) | ((xw & 0xff00u) << 8) | 0x64006400u;
                            const uint32_t ph = ((xw >> 16) & 0xffu) | ((xw >> 8) & 0xff0000u) | 0x64006400u;
                            const sycl::half2& s = i < 4 ? hs0 : hs1;
                            const sycl::half2& off = i < 4 ? off0 : off1;
                            const sycl::half2 vl = (sycl::bit_cast<sycl::half2>(pl) - bias) * s + off;
                            const sycl::half2 vh = (sycl::bit_cast<sycl::half2>(ph) - bias) * s + off;
                            tl[(j * 16 + 2 * i) * NT + lid] = live ? sycl::bit_cast<uint32_t>(vl) : 0u;
                            tl[(j * 16 + 2 * i + 1) * NT + lid] = live ? sycl::bit_cast<uint32_t>(vh) : 0u;
                        }
                    }
                    sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int hk = 0; hk < 2 * KSB; ++hk) {
                        if (s0 * 32 + hk * 16 >= K) break;
                        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> bm[NB];
#pragma unroll
                        for (int j = 0; j < NB; ++j)
                            jm::joint_matrix_load(sg, bm[j], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                                                                 reinterpret_cast<sycl::half*>(tl + hk * 8 * NT + j * 16)), (size_t) (NT * 2));
#pragma unroll
                        for (int i = 0; i < MA; ++i) {
                            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> am;
                            const int r8 = (sgi * MA + i) * 8;
                            jm::joint_matrix_load(sg, am, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                                              x + std::size_t(a + r8) * K + s0 * 32 + hk * 16), (size_t) K);
#pragma unroll
                            for (int j = 0; j < NB; ++j) jm::joint_matrix_mad(sg, acc[i][j], am, bm[j], acc[i][j]);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());   // (the tile's readers done: it becomes the output's stage)
#pragma unroll
                for (int i = 0; i < MA; ++i)
#pragma unroll
                    for (int j = 0; j < NB; ++j)
                        jm::joint_matrix_store(sg, acc[i][j], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                                                                  sp + ((sgi * MA + i) * 8) * NT + j * 16), (size_t) NT, jm::layout::row_major);
                sycl::group_barrier(it.get_group());
                for (int idx = lid; idx < m * NT; idx += WG) {
                    const int r = idx / NT, c = idx % NT;
                    if (n0 + c >= N) continue;
                    const float v = sp[idx];
                    const std::size_t o = std::size_t(a + r) * N + n0 + c;
                    if (yh) {
                        float u = limit > 0.f ? limit * sycl::tanh(v / limit) : v;
                        u = sycl::fmax(u, 0.0f);
                        yh[o] = sycl::half(u * u);
                    } else {
                        yf[o] = v;
                    }
                }
                // (the next stage's first barrier keeps its tile writes after these reads)
            }
        });
    });
}

template <typename D>
void launch(sycl::queue& q, const uint8_t* base, int64_t stride, const int32_t* tiles, int ntiles, const sycl::half* x, int K, int N, float* yf,
            sycl::half* yh, float limit) {
    moe_gemm<D, 64>(q, base, stride, row_bytes<D>(K), tiles, ntiles, x, K, N, yf, yh, limit);
}
}  // namespace

extern "C" {

int ns_ncs_moe_tile_rows(void) { return 64; }

int ns_ncs_moe_gemm_supported(int type, int64_t n_in) {
    switch (type) {
        case 10: case 11: case 12: case 13: case 14: case 16: return n_in % 256 == 0;
        case 8: case 39: return n_in % 32 == 0;
        default: return 0;
    }
}

int ns_ncs_moe_gemm(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* tiles, int64_t ntiles, const void* x, int64_t n_in, int64_t n_out,
                    float* y, void* y_relu2_half, float limit) {
    NS_TRY
    if (!ns_ncs_moe_gemm_supported(type, n_in)) return ns_fail("ns_ncs_moe_gemm: ggml type " + std::to_string(type) + " at " + std::to_string(n_in) + " inputs");
    if (ntiles < 1) return 0;
    const uint8_t* b = static_cast<const uint8_t*>(base);
    const auto* xh = static_cast<const sycl::half*>(x);
    auto* yh = static_cast<sycl::half*>(y_relu2_half);
    const int K = (int) n_in, N = (int) n_out, T = (int) ntiles;
    switch (type) {
        case 12: launch<DecQ4K>(g->q, b, stride, tiles, T, xh, K, N, y, yh, limit); break;
        case 13: launch<DecQ5K>(g->q, b, stride, tiles, T, xh, K, N, y, yh, limit); break;
        case 14: launch<DecQ6K>(g->q, b, stride, tiles, T, xh, K, N, y, yh, limit); break;
        case 11: launch<DecQ3K>(g->q, b, stride, tiles, T, xh, K, N, y, yh, limit); break;
        case 10: launch<DecQ2K>(g->q, b, stride, tiles, T, xh, K, N, y, yh, limit); break;
        case 16: launch<DecIQ2XXS>(g->q, b, stride, tiles, T, xh, K, N, y, yh, limit); break;
        case 8: launch<DecQ80>(g->q, b, stride, tiles, T, xh, K, N, y, yh, limit); break;
        case 39: launch<DecMXFP4>(g->q, b, stride, tiles, T, xh, K, N, y, yh, limit); break;
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
