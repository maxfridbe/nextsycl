// pmoe.cpp: the qwen4 silo's prompt-pass experts on XMX (q4s.h) - the Nemotron silo's ns_nhs_moe_gemm (kernels/llm/
// nemotronh/silo/nhs.cpp) copied, its decoders replaced by the K-quants this file holds (Q4_K, Q5_K, Q6_K through
// kernels/llm/common/quants.hpp's readers). The prompt pass used to loop over the 256 experts of a layer: for each, the
// gate / up / down matrices expanded to half (ns_dequant_f16) and a half GEMM over its rows (~770 launches a layer, every
// expert's whole matrix written and read again). Here the rows are grouped by expert (tiles of up to 64 rows of one
// expert) and one launch a projection runs every tile: a work-group a (tile, 64 output columns) - a work-group a tile looping over
// the columns was latency-bound (B65, 1,590 rows: gate 2.66 ms, down 4.4 ms); a step of
// 128 inputs: each of its 64 lanes decodes one output row's 4 sub-blocks of 32 weights into a half tile in local memory,
// then its 4 sub-groups of 16 multiply their 16 rows of it against the tile's rows (half DPAS 8 x 16 x 16, float sums).
// A weight is the value ns_dequant_f16 gives (the format's float value rounded to half once), the activations the halves
// ns_to_f16 gives: only the order of the float sums differs from the per-expert GEMMs.
#include "ns.h"
#include "ns_internal.hpp"
#include "../../common/quants.hpp"
#include "q4s.h"

#include <cstdlib>
#include <string>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace q4s_pmoe {
using namespace nsq;
namespace jm = sycl::ext::oneapi::experimental::matrix;
constexpr int MT = 64;   // rows a tile

// sub-block sb of a row (32 values) as 16 pairs of halves: pair p = values 2p, 2p + 1
template <typename F>
inline void emit(const W& w, uint32_t* out) {
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const sycl::half a = (sycl::half) value<F::OFF>(w, 2 * p), b = (sycl::half) value<F::OFF>(w, 2 * p + 1);
        out[p] = uint32_t(sycl::bit_cast<uint16_t>(a)) | (uint32_t(sycl::bit_cast<uint16_t>(b)) << 16);
    }
}

// NSG sub-groups of 16, a lane decoding one output column each (NT = 16 NSG columns a work-group); the sub-groups a grid of
// SR row groups x SC column groups, each MA tiles of 8 rows against NB B tiles of 16 columns. <4, 4> is the Nemotron
// silo's (a quarter of the rows each, all 64 columns); <8, 4>: 128 columns, a quarter of the rows and half the columns
// each (the tile's activations read by half as many work-groups). Every output's sum is the same sequence of 16-wide
// products whatever the blocking: the same numbers
template <typename F, int NSG, int SR, int KSB = 4>
void moe_gemm(sycl::queue& q, const uint8_t* base, int64_t stride, const int32_t* tiles, int ntiles, const sycl::half* x, int K, int N, float* yf,
              const int32_t* out_rows) {
    constexpr int SGS = 16, NT = NSG * SGS, WG = NSG * SGS, SC = NSG / SR, NB = NT / 16 / SC, MA = MT / 8 / SR;
    static_assert(SR * SC == NSG && MA * 8 * SR == MT && NB * 16 * SC == NT, "the sub-group grid covers the tile");
    constexpr int TILE = KSB * 16 * NT;
    static_assert(TILE >= MT * NT, "the output stage fits the tile");
    const int64_t rb = int64_t(K / QK) * int64_t(sizeof(typename F::Block));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> bt(sycl::range<1>(TILE), h);
        const int nblk = (N + NT - 1) / NT;
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ntiles * nblk * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0), sgi = lid / SGS, sgr = sgi / SC, sgc = sgi % SC;
            uint32_t* tl = bt.get_multi_ptr<sycl::access::decorated::no>().get();
            float* sp = reinterpret_cast<float*>(tl);
            const int ti = (int) it.get_group(0) / nblk, nb = (int) it.get_group(0) % nblk;
            const int e = tiles[3 * ti], a = tiles[3 * ti + 1], m = tiles[3 * ti + 2];
            const uint8_t* wb = base + std::size_t(e) * std::size_t(stride);
            const int nsb = K / 32;
            {
                const int n0 = nb * NT;
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> acc[MA][NB];
#pragma unroll
                for (int i = 0; i < MA; ++i)
#pragma unroll
                    for (int j = 0; j < NB; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);
                const int n = n0 + lid;
                const auto* rp = reinterpret_cast<const typename F::Block*>(wb + std::size_t(n < N ? n : N - 1) * std::size_t(rb));
                for (int s0 = 0; s0 < nsb; s0 += KSB) {
                    W w[KSB];
#pragma unroll
                    for (int j = 0; j < KSB; ++j) {
                        const int sb = sycl::min(s0 + j, nsb - 1);
                        w[j] = F::load(rp + sb / 8, sb % 8, nullptr);
                    }
                    sycl::group_barrier(it.get_group());   // (the tile's last readers done)
#pragma unroll
                    for (int j = 0; j < KSB; ++j) {
                        const bool live = n < N && s0 + j < nsb;
                        uint32_t hv[16];
                        emit<F>(w[j], hv);
#pragma unroll
                        for (int p = 0; p < 16; ++p) tl[(j * 16 + p) * NT + lid] = live ? hv[p] : 0u;
                    }
                    sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int hk = 0; hk < 2 * KSB; ++hk) {
                        if (s0 * 32 + hk * 16 >= K) break;
                        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> bm[NB];
#pragma unroll
                        for (int j = 0; j < NB; ++j)
                            jm::joint_matrix_load(sg, bm[j], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                                                                 reinterpret_cast<sycl::half*>(tl + hk * 8 * NT + (sgc * NB + j) * 16)), (size_t) (NT * 2));
#pragma unroll
                        for (int i = 0; i < MA; ++i) {
                            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> am;
                            const int r8 = (sgr * MA + i) * 8;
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
                                                                  sp + ((sgr * MA + i) * 8) * NT + (sgc * NB + j) * 16), (size_t) NT, jm::layout::row_major);
                sycl::group_barrier(it.get_group());
                for (int idx = lid; idx < m * NT; idx += WG) {
                    const int r = idx / NT, c = idx % NT;
                    if (n0 + c >= N) continue;
                    const std::size_t row = out_rows ? std::size_t(out_rows[a + r]) : std::size_t(a + r);
                    yf[row * N + n0 + c] = sp[idx];
                }
            }
        });
    });
}
}  // namespace q4s_pmoe

extern "C" {

int ns_q4s_moe_tile_rows(void) { return q4s_pmoe::MT; }

int ns_q4s_moe_gemm_supported(int type, int64_t n_in, int64_t n_out) {
    return (type == 12 || type == 13 || type == 14) && n_in % 256 == 0 && n_in >= 256 && n_out > 0 ? 1 : 0;
}

int ns_q4s_moe_gemm(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* tiles, int64_t ntiles, const void* x, int64_t n_in, int64_t n_out,
                    float* y, const int32_t* out_rows) {
    NS_TRY
    using namespace q4s_pmoe;
    if (!ns_q4s_moe_gemm_supported(type, n_in, n_out)) return ns_fail("ns_q4s_moe_gemm: Q4_K, Q5_K or Q6_K rows of a multiple of 256");
    if (ntiles < 1) return 0;
    const auto* b = static_cast<const uint8_t*>(base);
    const auto* xh = static_cast<const sycl::half*>(x);
    const int K = (int) n_in, N = (int) n_out, T = (int) ntiles;
    // NS_Q4_PMOE_NT=128: 8 sub-groups as 4 row x 2 column groups (default 64: 4 sub-groups, a quarter of the rows each); the
    // same numbers. B70 2026-12-06: pp +0-2% at 8K / 32K, the experts' part 3.38 -> 3.36 s of a 32K pass - the activations'
    // re-reads are not the limit. Tried and dropped: 8 sub-groups as 2 x 4 (pp -3-4%), steps of 256 inputs (k8: pp -14%,
    // the experts 3.38 -> 5.39 s: the 8 decoded sub-blocks in registers spill)
    static const bool wide = std::getenv("NS_Q4_PMOE_NT") && std::string(std::getenv("NS_Q4_PMOE_NT")) == "128";
    auto run = [&]<int NSG, int SR>() {
        switch (type) {
            case 12: moe_gemm<TQ4K, NSG, SR>(g->q, b, stride, tiles, T, xh, K, N, y, out_rows); break;
            case 13: moe_gemm<TQ5K, NSG, SR>(g->q, b, stride, tiles, T, xh, K, N, y, out_rows); break;
            default: moe_gemm<TQ6K, NSG, SR>(g->q, b, stride, tiles, T, xh, K, N, y, out_rows); break;
        }
    };
    if (wide) run.template operator()<8, 4>();
    else run.template operator()<4, 4>();
    return 0;
    NS_CATCH
}

int ns_q4s_gather_f16(ns_gpu* g, const float* x, const int32_t* rows, int64_t n, int64_t n_pad, int64_t cols, void* y) {
    NS_TRY
    if (n_pad < n || cols <= 0) return ns_fail("ns_q4s_gather_f16: n_pad >= n rows");
    if (n_pad <= 0) return 0;
    auto* yh = static_cast<sycl::half*>(y);
    g->q.parallel_for(sycl::range<1>((size_t) (n_pad * cols)), [=](sycl::id<1> id) {
        const int64_t i = id[0], r = i / cols, c = i % cols;
        yh[i] = r < n ? (sycl::half) x[int64_t(rows[r]) * cols + c] : sycl::half(0.0f);
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
