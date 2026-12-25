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

// the shared wide Q6_K kernel (mmvq.cpp q6k_wide_kernel, one column), its matrix found by the id. PAIR (rows of at most
// two blocks, 512 inputs - the experts' down projection): a sub-group takes two rows, lanes 0-15 the first and 16-31 the
// second. In the one-row kernel lanes 16-31 (sub 2, 3) have no block of such a row and add 0 at the butterfly's first
// step (x + 0 = x), so a half's 8 / 4 / 2 / 1 steps give each row the one-row kernel's sum bit for bit, with half the
// sub-groups
template <bool PAIR>
void q6k_experts_t(sycl::queue& q, const uint8_t* base, int64_t stride, const int32_t* ids, const void* x, int64_t xstep, int64_t xdiv, float* y, int n_in, int n_out, int K) {
    const auto* X0 = static_cast<const block_q8_1*>(x);
    constexpr int RPS = PAIR ? 2 : 1;
    const unsigned groups = unsigned((std::size_t(n_out) + WARPS * RPS - 1) / (WARPS * RPS));
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(std::size_t(K) * groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const int k = int(it.get_group(0)) / int(groups), gr = int(it.get_group(0)) % int(groups);
        const auto* w = reinterpret_cast<const block_q6_K*>(base + std::size_t(ids[k]) * std::size_t(stride));
        const block_q8_1* x = X0 + std::size_t(k / xdiv) * std::size_t(xstep);
        const int lane0 = int(it.get_local_id(1)), sgi = int(it.get_local_id(0));
        const int lane = PAIR ? (lane0 & 15) : lane0;
        const int row = (gr * WARPS + sgi) * RPS + (PAIR ? lane0 >> 4 : 0);
        if (!PAIR && row >= n_out) return;
        const bool live = row < n_out;
        const int blocks_per_row = live ? n_in / QK : 0;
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
        for (int o = (PAIR ? 16 : WARP) / 2; o > 0; o >>= 1) acc += sycl::permute_group_by_xor(sg, acc, o);
        if (lane == 0 && live) y[std::size_t(k) * n_out + row] = acc;
    });
}
void q6k_experts(sycl::queue& q, const uint8_t* base, int64_t stride, const int32_t* ids, const void* x, int64_t xstep, int64_t xdiv, float* y, int n_in, int n_out, int K, bool pair) {
    // (a pair only where the one-row kernel's lanes 16-31 are idle: rows of at most 2 blocks)
    if (pair && n_in <= 2 * QK) q6k_experts_t<true>(q, base, stride, ids, x, xstep, xdiv, y, n_in, n_out, K);
    else q6k_experts_t<false>(q, base, stride, ids, x, xstep, xdiv, y, n_in, n_out, K);
}

// ---- the union of a few-row pass's experts: each distinct expert's weights read once for every row that picked it
// (NS_Q4_MOE_UNION). The table (union_index): uni[0] the distinct experts, entry u at uni + 1 + u * UE = the expert, its
// slots' count n (<= 8: the rows that picked it) and the slots k (indices into ids: row k / 8). A work-group of entry u
// computes every slot's column with the one-slot kernel's lanes and order - the weight block decoded once, dotted with
// each column - so each y[k] is the per-slot kernel's bit for bit.
constexpr int UE = 10, UCOLS = 8, UMAXK = 64;
// the columns a union work-group's lanes carry at once (an entry's more go in turn): 8 accumulators and pointers a lane spilled
// (round 8's union, round 11's 16-column one: slower than the per-slot kernel)
constexpr int UCH = 4;

void union_index(sycl::queue& q, const int32_t* ids, int K, int32_t* uni) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> first(sycl::range<1>(UMAXK), h);
        h.parallel_for(sycl::nd_range<1>(UMAXK, UMAXK), [=](sycl::nd_item<1> it) {
            const int k = int(it.get_local_id(0));
            int f = 0;
            if (k < K) {
                f = 1;
                for (int j = 0; j < k; ++j)
                    if (ids[j] == ids[k]) { f = 0; break; }
            }
            first[k] = f;
            sycl::group_barrier(it.get_group());
            if (f) {
                int u = 0;
                for (int j = 0; j < k; ++j) u += first[j];
                int32_t* en = uni + 1 + u * UE;
                int n = 0;
                for (int j = k; j < K; ++j)
                    if (ids[j] == ids[k] && n < UCOLS) en[2 + n++] = j;
                en[0] = ids[k];
                en[1] = n;
            }
            if (k == 0) {
                int c = 0;
                for (int j = 0; j < K; ++j) c += first[j];
                uni[0] = c;
            }
        });
    });
}

// the table of a wide verify pass's experts (K <= 256 slots of up to 32 rows): each distinct expert's slots in entries of at
// most UC (an expert more rows picked takes several), the entries numbered in order of their expert's first slot
template <int UC>
void union_index_w(sycl::queue& q, const int32_t* ids, int K, int32_t* uni) {
    constexpr int UEW = 2 + UC;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(Q4S_UNION_W_MAXK, Q4S_UNION_W_MAXK), [=](sycl::nd_item<1> it) {
            const int k = int(it.get_local_id(0));
            int c = 0;
            if (k < K) {
                bool first = true;
                for (int j = 0; j < k; ++j)
                    if (ids[j] == ids[k]) { first = false; break; }
                if (first) {
                    int n = 0;
                    for (int j = k; j < K; ++j) n += ids[j] == ids[k] ? 1 : 0;
                    c = (n + UC - 1) / UC;
                }
            }
            const int u0 = sycl::exclusive_scan_over_group(it.get_group(), c, sycl::plus<int>());
            const int tot = sycl::reduce_over_group(it.get_group(), c, sycl::plus<int>());
            if (c > 0) {
                int e = 0, n = 0;
                int32_t* en = uni + 1 + u0 * UEW;
                for (int j = k; j < K; ++j)
                    if (ids[j] == ids[k]) {
                        if (n == UC) {
                            en[1] = n;
                            ++e;
                            en = uni + 1 + (u0 + e) * UEW;
                            n = 0;
                        }
                        en[0] = ids[k];
                        en[2 + n++] = j;
                    }
                en[1] = n;
            }
            if (k == 0) uni[0] = tot;
        });
    });
}

// experts_launch over the table: entry u's slots as up to UC columns (UC 8: the few-row table, entries of UE ints)
template <int UC, typename F, int L>
void experts_union_launch(sycl::queue& q, const uint8_t* base, const uint8_t* base2, int64_t stride, const int32_t* uni, const void* x, int64_t xstep, int64_t xdiv, float* y, float* y2,
                          int n_in, int n_out, int K) {
    constexpr int R = WARP / L;
    const auto* X0 = static_cast<const block_q8_1*>(x);
    const unsigned groups = unsigned((std::size_t(n_out) + WARPS * R - 1) / (WARPS * R));
    const int nmat = base2 ? 2 : 1;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(std::size_t(nmat) * std::size_t(K) * groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const int kk = int(it.get_group(0)) / int(groups), gr = int(it.get_group(0)) % int(groups);
        const bool second = kk >= K;
        const int u = second ? kk - K : kk;
        if (u >= uni[0]) return;
        const int32_t* en = uni + 1 + u * (2 + UC);
        const int nc = en[1];
        float* yo = second ? y2 : y;
        const auto* W0 = reinterpret_cast<const typename F::Block*>((second ? base2 : base) + std::size_t(en[0]) * std::size_t(stride));
        const int lane = int(it.get_local_id(1)), l = lane % L;
        const std::size_t bpr = std::size_t(n_in / QK);
        const int row = (gr * WARPS + int(it.get_local_id(0))) * R + lane / L;
        const typename F::Block* wr = W0 + std::size_t(sycl::min(row, n_out - 1)) * bpr;
        // (the entry's columns UCH at a time: UCH accumulators a lane, the weight block decoded once a chunk - re-read from
        // the cache for the next)
        constexpr int CH = UC < UCH ? UC : UCH;
        auto sg = it.get_sub_group();
        const int g = l & 7, nb = n_in / QK;
        for (int c0 = 0; c0 < nc; c0 += CH) {
            const block_q8_1* xs[CH];
            float acc[CH];
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                xs[c] = X0 + std::size_t((c0 + c < nc ? en[2 + c0 + c] : en[2 + c0]) / xdiv) * std::size_t(xstep);
                acc[c] = 0.0f;
            }
            // (row_wide's loop, the weight decoded once a block)
            for (int kb = l >> 3; kb < nb; kb += L / 8) {
                const W w = wdot<F>(wr + kb, g, nullptr);
#pragma unroll
                for (int c = 0; c < CH; ++c)
                    if (c0 + c < nc) {
                        const X xv = xdot<F>(xs[c] + 8 * kb, g);
                        acc[c] += dot<F::OFF>(w, xv);
                    }
            }
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                float a = acc[c];
                for (int o = L / 2; o > 0; o >>= 1) a += sycl::permute_group_by_xor(sg, a, o);
                if (c0 + c < nc && l == 0 && row < n_out) yo[std::size_t(en[2 + c0 + c]) * n_out + row] = a;
            }
        }
    });
}
template <int UC, typename F>
void experts_union_any(sycl::queue& q, const uint8_t* base, const uint8_t* base2, int64_t stride, const int32_t* uni, const void* x, int64_t xstep, int64_t xdiv, float* y, float* y2,
                       int n_in, int n_out, int K) {
    switch (lanes_for<F>(n_in)) {
        case 32: experts_union_launch<UC, F, 32>(q, base, base2, stride, uni, x, xstep, xdiv, y, y2, n_in, n_out, K); return;
        case 16: experts_union_launch<UC, F, 16>(q, base, base2, stride, uni, x, xstep, xdiv, y, y2, n_in, n_out, K); return;
        default: experts_union_launch<UC, F, 8>(q, base, base2, stride, uni, x, xstep, xdiv, y, y2, n_in, n_out, K); return;
    }
}

// q6k_experts_t over the table
template <int UC, bool PAIR>
void q6k_union_t(sycl::queue& q, const uint8_t* base, int64_t stride, const int32_t* uni, const void* x, int64_t xstep, int64_t xdiv, float* y, int n_in, int n_out, int K) {
    const auto* X0 = static_cast<const block_q8_1*>(x);
    constexpr int RPS = PAIR ? 2 : 1;
    const unsigned groups = unsigned((std::size_t(n_out) + WARPS * RPS - 1) / (WARPS * RPS));
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(std::size_t(K) * groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const int u = int(it.get_group(0)) / int(groups), gr = int(it.get_group(0)) % int(groups);
        if (u >= uni[0]) return;
        const int32_t* en = uni + 1 + u * (2 + UC);
        const int nc = en[1];
        const auto* w = reinterpret_cast<const block_q6_K*>(base + std::size_t(en[0]) * std::size_t(stride));
        const int lane0 = int(it.get_local_id(1)), sgi = int(it.get_local_id(0));
        const int lane = PAIR ? (lane0 & 15) : lane0;
        const int row = (gr * WARPS + sgi) * RPS + (PAIR ? lane0 >> 4 : 0);
        if (!PAIR && row >= n_out) return;
        const bool live = row < n_out;
        const int blocks_per_row = live ? n_in / QK : 0;
        const int g = lane & 7, sub = lane >> 3;
        const int vh_shift = 2 * ((g & 3) >> 1);
        const int qh4_idx = 2 * (g >> 2) + (g & 1);
        const int scale_offset = 8 * (g >> 2) + (g & 3);
        const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
        const int u_int4 = g & 1;
        constexpr int CH = UC < UCH ? UC : UCH;
        auto sg = it.get_sub_group();
        for (int c0 = 0; c0 < nc; c0 += CH) {
        const block_q8_1* xc[CH];
        float acc[CH];
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            xc[c] = X0 + std::size_t((c0 + c < nc ? en[2 + c0 + c] : en[2 + c0]) / xdiv) * std::size_t(xstep);
            acc[c] = 0.0f;
        }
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
#pragma unroll
            for (int c = 0; c < CH; ++c)
                if (c0 + c < nc) {
                    const block_q8_1* xb = xc[c] + kby + bq8_offset;
                    const sycl::int4 u0 = load16_a4(xb[0].qs + 16 * u_int4), u1 = load16_a4(xb[2].qs + 16 * u_int4);
                    const float ds0 = (float) xb[0].ds[0], ds1 = (float) xb[2].ds[0];
                    const int s0 = dp4a4(i4(vi0), u0, 0), s1 = dp4a4(i4(vi1), u1, 0);
                    acc[c] += ds0 * dsc0 * (float) s0 + ds1 * dsc1 * (float) s1;
                }
        }
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            float a = acc[c];
#pragma unroll
            for (int o = (PAIR ? 16 : WARP) / 2; o > 0; o >>= 1) a += sycl::permute_group_by_xor(sg, a, o);
            if (c0 + c < nc && lane == 0 && live) y[std::size_t(en[2 + c0 + c]) * n_out + row] = a;
        }
        }
    });
}
}  // namespace q4s_moe

extern "C" {

// the union table of K <= 64 experts' ids (uni: 1 + 64 * 10 ints): q4s_moe::union_index
int ns_q4s_experts_union_index(ns_gpu* g, const int32_t* ids, int64_t K, int32_t* uni) {
    NS_TRY
    if (K < 1 || K > q4s_moe::UMAXK) return ns_fail("ns_q4s_experts_union_index: 1..64 experts");
    q4s_moe::union_index(g->q, ids, (int) K, uni);
    return 0;
    NS_CATCH
}

// ns_q4s_experts / ns_q4s_experts_pair (base2 not null: Q4_K / Q5_K gate and up) over the union table of K slots: each
// distinct expert's rows read once for all its slots; y [k][n_out] as the per-slot kernels write it, bit for bit
int ns_q4s_experts_union(ns_gpu* g, int type, const void* base, const void* base2, int64_t stride, const int32_t* uni, const void* x_q8_1, int64_t xstep, int64_t xdiv, float* y,
                         float* y2, int64_t n_in, int64_t n_out, int64_t K) {
    NS_TRY
    using namespace q4s_moe;
    const bool pair = (type & 0x100) != 0;
    type &= 0xff;
    if (!ns_q4s_experts_supported(type, n_in) || (base2 && type == 14)) return ns_fail("ns_q4s_experts_union: Q4_K, Q5_K or Q6_K rows of a multiple of 256 (two matrices: Q4_K / Q5_K)");
    if (K <= 0 || n_out <= 0) return 0;
    if (xdiv < 1) xdiv = 1;
    const auto* b = static_cast<const uint8_t*>(base);
    const auto* b2 = static_cast<const uint8_t*>(base2);
    switch (type) {
        case 12: experts_union_any<UCOLS, TQ4K>(g->q, b, b2, stride, uni, x_q8_1, xstep, xdiv, y, y2, (int) n_in, (int) n_out, (int) K); break;
        case 13: experts_union_any<UCOLS, TQ5K>(g->q, b, b2, stride, uni, x_q8_1, xstep, xdiv, y, y2, (int) n_in, (int) n_out, (int) K); break;
        default:
            if (pair && n_in <= 2 * QK) q6k_union_t<UCOLS, true>(g->q, b, stride, uni, x_q8_1, xstep, xdiv, y, (int) n_in, (int) n_out, (int) K);
            else q6k_union_t<UCOLS, false>(g->q, b, stride, uni, x_q8_1, xstep, xdiv, y, (int) n_in, (int) n_out, (int) K);
            break;
    }
    return 0;
    NS_CATCH
}

// a wide verify pass's table (K <= 256 slots, entries of at most 16): q4s_moe::union_index_w
int ns_q4s_experts_union_index_w(ns_gpu* g, const int32_t* ids, int64_t K, int32_t* uni) {
    NS_TRY
    if (K < 1 || K > Q4S_UNION_W_MAXK) return ns_fail("ns_q4s_experts_union_index_w: 1..256 slots");
    q4s_moe::union_index_w<Q4S_UNION_W_COLS>(g->q, ids, (int) K, uni);
    return 0;
    NS_CATCH
}

// ns_q4s_experts_union over a wide pass's table (entries of up to 16 slots): each slot's y[k] the per-slot call's bit for bit
int ns_q4s_experts_union_w(ns_gpu* g, int type, const void* base, const void* base2, int64_t stride, const int32_t* uni, const void* x_q8_1, int64_t xstep, int64_t xdiv,
                           float* y, float* y2, int64_t n_in, int64_t n_out, int64_t K) {
    NS_TRY
    using namespace q4s_moe;
    constexpr int UC = Q4S_UNION_W_COLS;
    const bool pair = (type & 0x100) != 0;
    type &= 0xff;
    if (!ns_q4s_experts_supported(type, n_in) || (base2 && type == 14)) return ns_fail("ns_q4s_experts_union_w: Q4_K, Q5_K or Q6_K rows of a multiple of 256 (two matrices: Q4_K / Q5_K)");
    if (K <= 0 || n_out <= 0) return 0;
    if (xdiv < 1) xdiv = 1;
    const auto* b = static_cast<const uint8_t*>(base);
    const auto* b2 = static_cast<const uint8_t*>(base2);
    switch (type) {
        case 12: experts_union_any<UC, TQ4K>(g->q, b, b2, stride, uni, x_q8_1, xstep, xdiv, y, y2, (int) n_in, (int) n_out, (int) K); break;
        case 13: experts_union_any<UC, TQ5K>(g->q, b, b2, stride, uni, x_q8_1, xstep, xdiv, y, y2, (int) n_in, (int) n_out, (int) K); break;
        default:
            if (pair && n_in <= 2 * QK) q6k_union_t<UC, true>(g->q, b, stride, uni, x_q8_1, xstep, xdiv, y, (int) n_in, (int) n_out, (int) K);
            else q6k_union_t<UC, false>(g->q, b, stride, uni, x_q8_1, xstep, xdiv, y, (int) n_in, (int) n_out, (int) K);
            break;
    }
    return 0;
    NS_CATCH
}


int ns_q4s_experts_supported(int type, int64_t n_in) {
    return (type == 12 || type == 13 || type == 14) && n_in % 256 == 0 && n_in >= 256 ? 1 : 0;
}

// type: the ggml type, with Q4S_EXPERTS_PAIR (0x100) set: Q6_K rows of at most 512 two a sub-group (q6k_experts_t)
int ns_q4s_experts(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* ids, const void* x_q8_1, int64_t xstep, int64_t xdiv, float* y, int64_t n_in,
                   int64_t n_out, int64_t K) {
    NS_TRY
    using namespace q4s_moe;
    const bool pair = (type & 0x100) != 0;
    type &= 0xff;
    if (!ns_q4s_experts_supported(type, n_in)) return ns_fail("ns_q4s_experts: Q4_K, Q5_K or Q6_K rows of a multiple of 256");
    if (K <= 0 || n_out <= 0) return 0;
    if (xdiv < 1) xdiv = 1;
    const auto* b = static_cast<const uint8_t*>(base);
    switch (type) {
        case 12: experts_any<TQ4K>(g->q, b, nullptr, stride, ids, x_q8_1, xstep, xdiv, y, nullptr, (int) n_in, (int) n_out, (int) K); break;
        case 13: experts_any<TQ5K>(g->q, b, nullptr, stride, ids, x_q8_1, xstep, xdiv, y, nullptr, (int) n_in, (int) n_out, (int) K); break;
        default: q6k_experts(g->q, b, stride, ids, x_q8_1, xstep, xdiv, y, (int) n_in, (int) n_out, (int) K, pair); break;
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
