// fuse.cpp: the deepseek41 silo's fused decode products (ds41.h, NS_DS41_FUSE) - a decode layer was ~45 launches and the
// device trace showed the GPU waiting ~13 us for each in the stretches of small kernels (B70, 3K prompt: ~300 us of a
// ~1.1 ms layer), so products that run back to back on Q8_1 inputs of one quantization are one launch:
//
// - several Q8_0 matrices, each with its own input (o_a's 8 groups: their inputs are consecutive slices of one quantized
//   row) or one input for all (q_a | kv, the shared expert's gate | up): the shared wide Q8_0 kernel
//   (kernels/llm/common/mmvq.cpp q80_wide_kernel) copied, a work-group's rows found in one of up to 8 matrices (the
//   qwen4 silo's ns_q4s_q80_multi, with an input a matrix)
//
// A row's sums are q80_wide_kernel's statements in its order (a sub-group a row), and a Q8_1 block depends only on its
// own 32 values, so one quantization of the whole row gives each slice's blocks: the results are the unfused launches'
// bit for bit.
#include "ns.h"
#include "ns_internal.hpp"
#include "ns_q8_1.hpp"
#include "../../common/quants.hpp"
#include "ds41.h"

#include <sycl/sycl.hpp>

namespace ds41_f {
using namespace nsq;
constexpr int WARP = 32, WARPS = 4, MAXM = 8;

struct Mats {
    const block_q8_0* w[MAXM];
    const block_q8_1* x[MAXM];
    float* y[MAXM];
    int rows[MAXM];
    unsigned first[MAXM + 1];   // the first work-group of each matrix
};

template <int NCOLS>
void q80_multi_launch(sycl::queue& q, const Mats m, int nm, int n_in) {
    const unsigned groups = m.first[nm];
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned gi = unsigned(it.get_group(0));
        int mi = 0;
        while (mi + 1 < nm && gi >= m.first[mi + 1]) ++mi;
        const int n_out = m.rows[mi];
        float* y = m.y[mi];
        const block_q8_1* X0 = m.x[mi];
        // q80_wide_kernel's body (mmvq.cpp), group gi - first
        const int lane = int(it.get_local_id(1)), sgi = int(it.get_local_id(0));
        const int row = int(gi - m.first[mi]) * WARPS + sgi;
        if (row >= n_out) return;
        const int blocks_per_row = n_in / 32;
        const int l = lane % 2, sub = lane / 2;
        const block_q8_0* wr = m.w[mi] + std::size_t(row) * blocks_per_row;
        float acc[NCOLS] = {};
        for (int kb = sub; kb < blocks_per_row; kb += WARP / 2) {
            const sycl::int4 qv = load16_a2(wr[kb].qs + 16 * l);
            const float d = (float) wr[kb].d;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const block_q8_1* xb = X0 + std::size_t(j) * blocks_per_row + kb;
                acc[j] += d * (float) xb->ds[0] * (float) dp4a4(qv, load16_a4(xb->qs + 16 * l), 0);
            }
        }
        auto sg = it.get_sub_group();
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
            if (lane == 0) y[std::size_t(j) * n_out + row] = v;
        }
    });
}
}  // namespace ds41_f

extern "C" {

int ns_ds41_q80_multi(ns_gpu* g, int nm, const void* const* w, const void* const* x_q8_1, float* const* y, const int64_t* rows, int64_t n_in,
                      int64_t ncols) {
    NS_TRY
    using namespace ds41_f;
    if (nm < 1 || nm > MAXM) return ns_fail("ns_ds41_q80_multi: 1..8 matrices");
    if (n_in < 1024 || n_in % 32 != 0) return ns_fail("ns_ds41_q80_multi: inputs a multiple of 32, at least 1,024");
    if (ncols < 1 || ncols > 8) return ns_fail("ns_ds41_q80_multi: 1..8 columns");
    Mats m{};
    m.first[0] = 0;
    for (int i = 0; i < nm; ++i) {
        m.w[i] = static_cast<const block_q8_0*>(w[i]);
        m.x[i] = static_cast<const block_q8_1*>(x_q8_1[i]);
        m.y[i] = y[i];
        m.rows[i] = (int) rows[i];
        m.first[i + 1] = m.first[i] + unsigned((rows[i] + WARPS - 1) / WARPS);
    }
    switch (ncols) {
        case 1: q80_multi_launch<1>(g->q, m, nm, (int) n_in); break;
        case 2: q80_multi_launch<2>(g->q, m, nm, (int) n_in); break;
        case 3: q80_multi_launch<3>(g->q, m, nm, (int) n_in); break;
        case 4: q80_multi_launch<4>(g->q, m, nm, (int) n_in); break;
        case 5: q80_multi_launch<5>(g->q, m, nm, (int) n_in); break;
        case 6: q80_multi_launch<6>(g->q, m, nm, (int) n_in); break;
        case 7: q80_multi_launch<7>(g->q, m, nm, (int) n_in); break;
        default: q80_multi_launch<8>(g->q, m, nm, (int) n_in); break;
    }
    return 0;
    NS_CATCH
}

}  // extern "C"

// ---- Q6_K: the same over the shared wide Q6_K kernel (kernels/llm/common/mmvq.cpp q6k_wide_kernel, Strata's copied):
// the B65's layers 27+ hold q_a, kv and o_a in Q6_K, where each product was its own quantize + mmvq launch (o_a: eight,
// and two permutes). A row's sums are q6k_wide_kernel's statements in its order: the same numbers bit for bit.
namespace ds41_f {
struct Mats6 {
    const block_q6_K* w[MAXM];
    const block_q8_1* x[MAXM];
    float* y[MAXM];
    int rows[MAXM];
    unsigned first[MAXM + 1];
};

template <int NCOLS>
void q6k_multi_launch(sycl::queue& q, const Mats6 m, int nm, int n_in) {
    const unsigned groups = m.first[nm];
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned gi = unsigned(it.get_group(0));
        int mi = 0;
        while (mi + 1 < nm && gi >= m.first[mi + 1]) ++mi;
        const int n_out = m.rows[mi];
        float* y = m.y[mi];
        const block_q8_1* x = m.x[mi];
        // q6k_wide_kernel's body (mmvq.cpp), group gi - first
        const int lane = int(it.get_local_id(1)), sgi = int(it.get_local_id(0));
        const int row = int(gi - m.first[mi]) * WARPS + sgi;
        if (row >= n_out) return;
        const int blocks_per_row = n_in / QK, x_stride = n_in / 32;
        const int g = lane & 7, sub = lane >> 3;
        const int vh_shift = 2 * ((g & 3) >> 1);
        const int qh4_idx = 2 * (g >> 2) + (g & 1);
        const int scale_offset = 8 * (g >> 2) + (g & 3);
        const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
        const int u_int4 = g & 1;
        float acc[NCOLS] = {};
        for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
            const int kby = kbx * (QK / 32);
            const block_q6_K* b = m.w[mi] + std::size_t(row) * blocks_per_row + kbx;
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
            for (int j = 0; j < NCOLS; ++j) {
                const block_q8_1* xb = x + std::size_t(j) * x_stride + kby + bq8_offset;
                const sycl::int4 u0 = load16_a4(xb[0].qs + 16 * u_int4), u1 = load16_a4(xb[2].qs + 16 * u_int4);
                const float ds0 = (float) xb[0].ds[0], ds1 = (float) xb[2].ds[0];
                const int s0 = dp4a4(i4(vi0), u0, 0), s1 = dp4a4(i4(vi1), u1, 0);
                acc[j] += ds0 * dsc0 * (float) s0 + ds1 * dsc1 * (float) s1;
            }
        }
        auto sg = it.get_sub_group();
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
            if (lane == 0) y[std::size_t(j) * n_out + row] = v;
        }
    });
}
}  // namespace ds41_f

extern "C" {

int ns_ds41_q6k_multi(ns_gpu* g, int nm, const void* const* w, const void* const* x_q8_1, float* const* y, const int64_t* rows, int64_t n_in,
                      int64_t ncols) {
    NS_TRY
    using namespace ds41_f;
    if (nm < 1 || nm > MAXM) return ns_fail("ns_ds41_q6k_multi: 1..8 matrices");
    if (n_in < 256 || n_in % 256 != 0) return ns_fail("ns_ds41_q6k_multi: inputs a multiple of 256");
    if (ncols < 1 || ncols > 8) return ns_fail("ns_ds41_q6k_multi: 1..8 columns");
    Mats6 m{};
    m.first[0] = 0;
    for (int i = 0; i < nm; ++i) {
        m.w[i] = static_cast<const block_q6_K*>(w[i]);
        m.x[i] = static_cast<const block_q8_1*>(x_q8_1[i]);
        m.y[i] = y[i];
        m.rows[i] = (int) rows[i];
        m.first[i + 1] = m.first[i] + unsigned((rows[i] + WARPS - 1) / WARPS);
    }
    switch (ncols) {
        case 1: q6k_multi_launch<1>(g->q, m, nm, (int) n_in); break;
        case 2: q6k_multi_launch<2>(g->q, m, nm, (int) n_in); break;
        case 3: q6k_multi_launch<3>(g->q, m, nm, (int) n_in); break;
        case 4: q6k_multi_launch<4>(g->q, m, nm, (int) n_in); break;
        case 5: q6k_multi_launch<5>(g->q, m, nm, (int) n_in); break;
        case 6: q6k_multi_launch<6>(g->q, m, nm, (int) n_in); break;
        case 7: q6k_multi_launch<7>(g->q, m, nm, (int) n_in); break;
        default: q6k_multi_launch<8>(g->q, m, nm, (int) n_in); break;
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
