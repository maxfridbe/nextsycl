// moe.cpp: the qwen4 silo's routed-expert decode products (q4s.h) - the shared decode products (kernels/llm/common/
// mmvq.cpp: the generic K-quant rows and the wide Q6_K kernel) copied, with the expert's matrix found on the card: the
// router's ids stay in device memory, so a decode layer no longer reads them back to the host (a sync a layer) to launch
// 8 x 3 products; one launch takes all the experts of a matrix kind. A row's sums are those of the shared kernel's
// one-column call (same lanes, same order): the results are bit for bit the per-expert calls'.
#include "ns.h"
#include "ns_internal.hpp"
#include "ns_q8_1.hpp"
#include "../../common/quants.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>

namespace q4s_moe {
using namespace nsq;
constexpr int WARP = 32, WARPS = 4;

template <typename F> constexpr bool is_small() { return sizeof(typename F::Block) <= 34; }

// the shared kernel's rows_wide with one row and one column (mmvq.cpp)
template <typename F, int L>
inline void row_wide(const typename F::Block* wr, int nb, const block_q8_1* xs, int l, float& acc) {
    const int g = l & 7;
    for (int kb = l >> 3; kb < nb; kb += L / 8) {
        const W w = wdot<F>(wr + kb, g, nullptr);
        const X x = xdot<F>(xs + 8 * kb, g);
        acc += dot<F::OFF>(w, x);
    }
}
template <typename F>
int lanes_for(int n_in) {
    const int tasks = n_in / QK * 8;
    int l = 32;
    while (l > 8 && tasks < 2 * l) l /= 2;
    return l;
}

// y [k][n_out] = W_{ids[k]} [n_out, n_in] . x_k for k < K: W_e at base + e * stride bytes, x_k the Q8_1 column at
// x + (k / xdiv) * xstep blocks (xstep 0: one column for all; xdiv: the experts of a row of a verify pass share its column);
// with base2 (gate and up together): y2 [k][n_out] = W2_{ids[k]} . x_k too, in the same launch
template <typename F, int L>
void experts_launch(sycl::queue& q, const uint8_t* base, const uint8_t* base2, int64_t stride, const int32_t* ids, const void* x, int64_t xstep, int64_t xdiv, float* y, float* y2,
                    int n_in, int n_out, int K) {
    constexpr int R = WARP / L;
    const auto* X0 = static_cast<const block_q8_1*>(x);
    const unsigned groups = unsigned((std::size_t(n_out) + WARPS * R - 1) / (WARPS * R));
    const int nmat = base2 ? 2 : 1;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(std::size_t(nmat) * std::size_t(K) * groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const int kk = int(it.get_group(0)) / int(groups), gr = int(it.get_group(0)) % int(groups);
        const bool second = kk >= K;
        const int k = second ? kk - K : kk;
        float* yo = second ? y2 : y;
        const auto* W0 = reinterpret_cast<const typename F::Block*>((second ? base2 : base) + std::size_t(ids[k]) * std::size_t(stride));
        const block_q8_1* xs = X0 + std::size_t(k / xdiv) * std::size_t(xstep);
        const int lane = int(it.get_local_id(1)), l = lane % L;
        const std::size_t bpr = std::size_t(n_in / QK);
        const int row = (gr * WARPS + int(it.get_local_id(0))) * R + lane / L;
        float acc = 0.0f;
        row_wide<F, L>(W0 + std::size_t(sycl::min(row, n_out - 1)) * bpr, n_in / QK, xs, l, acc);
        auto sg = it.get_sub_group();
        for (int o = L / 2; o > 0; o >>= 1) acc += sycl::permute_group_by_xor(sg, acc, o);
        if (l == 0 && row < n_out) yo[std::size_t(k) * n_out + row] = acc;
    });
}
template <typename F>
void experts_any(sycl::queue& q, const uint8_t* base, const uint8_t* base2, int64_t stride, const int32_t* ids, const void* x, int64_t xstep, int64_t xdiv, float* y, float* y2,
                 int n_in, int n_out, int K) {
    switch (lanes_for<F>(n_in)) {
        case 32: experts_launch<F, 32>(q, base, base2, stride, ids, x, xstep, xdiv, y, y2, n_in, n_out, K); return;
        case 16: experts_launch<F, 16>(q, base, base2, stride, ids, x, xstep, xdiv, y, y2, n_in, n_out, K); return;
        default: experts_launch<F, 8>(q, base, base2, stride, ids, x, xstep, xdiv, y, y2, n_in, n_out, K); return;
    }
}

// the shared wide Q6_K kernel (mmvq.cpp q6k_wide_kernel, one column), its matrix found by the id
void q6k_experts(sycl::queue& q, const uint8_t* base, int64_t stride, const int32_t* ids, const void* x, int64_t xstep, int64_t xdiv, float* y, int n_in, int n_out, int K) {
    const auto* X0 = static_cast<const block_q8_1*>(x);
    const unsigned groups = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(std::size_t(K) * groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const int k = int(it.get_group(0)) / int(groups), gr = int(it.get_group(0)) % int(groups);
        const auto* w = reinterpret_cast<const block_q6_K*>(base + std::size_t(ids[k]) * std::size_t(stride));
        const block_q8_1* x = X0 + std::size_t(k / xdiv) * std::size_t(xstep);
        const int lane = int(it.get_local_id(1)), sgi = int(it.get_local_id(0));
        const int row = gr * WARPS + sgi;
        if (row >= n_out) return;
        const int blocks_per_row = n_in / QK;
        const int g = lane & 7, sub = lane >> 3;
        const int vh_shift = 2 * ((g & 3) >> 1);
        const int qh4_idx = 2 * (g >> 2) + (g & 1);
        const int scale_offset = 8 * (g >> 2) + (g & 3);
        const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
        const int u_int4 = g & 1;
        float acc = 0.0f;
        for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
            const int kby = kbx * (QK / 32);
            const block_q6_K* b = w + std::size_t(row) * blocks_per_row + kbx;
            const sycl::int4 ql4 = load16_a2(b->ql + 16 * g), qh4 = load16_a2(b->qh + 16 * qh4_idx);
            const float d = (float) b->d;
            const float dsc0 = d * (float) b->scales[scale_offset], dsc1 = d * (float) b->scales[scale_offset + 4];
            int vi0[4], vi1[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t vl = word_of(ql4, p), vh = word_of(qh4, p) >> vh_shift;
                vi0[p] = sub_bytes((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 32);
                vi1[p] = sub_bytes(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 32);
            }
            const block_q8_1* xb = x + kby + bq8_offset;
            const sycl::int4 u0 = load16_a4(xb[0].qs + 16 * u_int4), u1 = load16_a4(xb[2].qs + 16 * u_int4);
            const float ds0 = (float) xb[0].ds[0], ds1 = (float) xb[2].ds[0];
            const int s0 = dp4a4(i4(vi0), u0, 0), s1 = dp4a4(i4(vi1), u1, 0);
            acc += ds0 * dsc0 * (float) s0 + ds1 * dsc1 * (float) s1;
        }
        auto sg = it.get_sub_group();
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) acc += sycl::permute_group_by_xor(sg, acc, o);
        if (lane == 0) y[std::size_t(k) * n_out + row] = acc;
    });
}
}  // namespace q4s_moe

extern "C" {

int ns_q4s_experts_supported(int type, int64_t n_in) {
    return (type == 12 || type == 13 || type == 14) && n_in % 256 == 0 && n_in >= 256 ? 1 : 0;
}

int ns_q4s_experts(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* ids, const void* x_q8_1, int64_t xstep, int64_t xdiv, float* y, int64_t n_in,
                   int64_t n_out, int64_t K) {
    NS_TRY
    using namespace q4s_moe;
    if (!ns_q4s_experts_supported(type, n_in)) return ns_fail("ns_q4s_experts: Q4_K, Q5_K or Q6_K rows of a multiple of 256");
    if (K <= 0 || n_out <= 0) return 0;
    if (xdiv < 1) xdiv = 1;
    const auto* b = static_cast<const uint8_t*>(base);
    switch (type) {
        case 12: experts_any<TQ4K>(g->q, b, nullptr, stride, ids, x_q8_1, xstep, xdiv, y, nullptr, (int) n_in, (int) n_out, (int) K); break;
        case 13: experts_any<TQ5K>(g->q, b, nullptr, stride, ids, x_q8_1, xstep, xdiv, y, nullptr, (int) n_in, (int) n_out, (int) K); break;
        default: q6k_experts(g->q, b, stride, ids, x_q8_1, xstep, xdiv, y, (int) n_in, (int) n_out, (int) K); break;
    }
    return 0;
    NS_CATCH
}

int ns_q4s_experts_pair(ns_gpu* g, int type, const void* base, const void* base2, int64_t stride, const int32_t* ids, const void* x_q8_1, int64_t xstep, int64_t xdiv, float* y,
                        float* y2, int64_t n_in, int64_t n_out, int64_t K) {
    NS_TRY
    using namespace q4s_moe;
    if ((type != 12 && type != 13) || !ns_q4s_experts_supported(type, n_in)) return ns_fail("ns_q4s_experts_pair: Q4_K or Q5_K rows of a multiple of 256");
    if (K <= 0 || n_out <= 0) return 0;
    if (xdiv < 1) xdiv = 1;
    const auto* b = static_cast<const uint8_t*>(base);
    const auto* b2 = static_cast<const uint8_t*>(base2);
    if (type == 12) experts_any<TQ4K>(g->q, b, b2, stride, ids, x_q8_1, xstep, xdiv, y, y2, (int) n_in, (int) n_out, (int) K);
    else experts_any<TQ5K>(g->q, b, b2, stride, ids, x_q8_1, xstep, xdiv, y, y2, (int) n_in, (int) n_out, (int) K);
    return 0;
    NS_CATCH
}

}  // extern "C"
