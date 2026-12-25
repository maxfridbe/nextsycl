// fuse.cpp: the qwen4 silo's fused decode kernels (q4s.h) - a decode step was ~2,300 small launches (B65 8K: the
// hyper-connection mixes alone 3.2 ms for ~6 MB of weights), so the pieces that always run back to back are one launch:
//
// - the Q8_0 products that share an input (DeltaNet's qkv | z | beta | alpha, QSA's q | k | v, the shared expert's
//   gate | up) in one launch over one quantized input: the shared wide Q8_0 kernel (kernels/llm/common/mmvq.cpp
//   q80_wide_kernel) copied, a work-group's rows found in one of up to 4 matrices
// - the FFN's tail (the routed experts' weighted sum, the gated shared expert, their sum: 5 launches) in one; the residual
//   update (hc_combine) with the next mixer's stream norm (hc_norm) and its input's Q8_1 quantization in another (the
//   tail inside it ran 4 work-groups, one a stream, each redoing the sums: slower)
// - hc_lo + the quantization of its 256 values; hc_mix + the quantization of the mixed row; SwiGLU + quantization;
//   DeltaNet's gated norm + quantization; the QSA output gate + quantization; DeltaNet's q / k expansion and L2 norms
//   (+ v) in one launch
//
// Each piece keeps the plain kernel's arithmetic: the same statements, the same work-group shapes for every reduction
// (q4.cpp's 256-item hc_norm, glm.cpp's 128-item L2, mmvq.cpp's 32-lane Q8_1 blocks), so the results are the unfused
// launches' bit for bit.
#include "ns.h"
#include "ns_internal.hpp"
#include "ns_q8_1.hpp"
#include "../../common/quants.hpp"
#include "q4s.h"

#include <sycl/sycl.hpp>

namespace q4s_f {
using namespace nsq;
constexpr int WARP = 32, WARPS = 4;
constexpr int WGN = 256;

inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf(float x) { return x * sigmoidf(x); }

// ns_quantize_q8_1's arithmetic for value v at index i of the column(s), the 32 lanes of the sub-group holding the 32
// values of one block in order (i % 32 = the lane)
inline void quant_lane(const sycl::sub_group& sg, float v, size_t i, block_q8_1* q) {
    float amax = sycl::fabs(v), sum = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, o));
        sum += sycl::permute_group_by_xor(sg, sum, o);
    }
    const float d = ns::q8_1_finite(amax / 127.0f);
    block_q8_1* b = q + i / 32;
    b->qs[i % 32] = ns::q8_1_quant(v, d, amax);
    if (i % 32 == 0) b->ds = ns::q8_1_ds(d, sum);
}

struct Mats {
    const block_q8_0* w[4];
    float* y[4];
    int rows[4];
    unsigned first[5];   // the first work-group of each matrix
};

template <int NCOLS>
void q80_multi_launch(sycl::queue& q, const Mats m, int nm, const block_q8_1* X0, int n_in) {
    const unsigned groups = m.first[nm];
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned gi = unsigned(it.get_group(0));
        int mi = 0;
        while (mi + 1 < nm && gi >= m.first[mi + 1]) ++mi;
        const int n_out = m.rows[mi];
        float* y = m.y[mi];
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
// the shared q6k_wide_kernel (mmvq.cpp), NCOLS up to 16
template <int NCOLS>
void q6k_cols_launch(sycl::queue& q, const block_q6_K* W0, const block_q8_1* X0, float* y, int n_in, int n_out) {
    const unsigned groups = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(groups * WARPS, WARP), sycl::range<2>(WARPS, WARP)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const block_q6_K* __restrict__ w = W0;
        const block_q8_1* __restrict__ x = X0;
        const int lane = int(it.get_local_id(1)), sgi = int(it.get_local_id(0));
        const int row = int(it.get_group(0)) * WARPS + sgi;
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
}  // namespace q4s_f

extern "C" {

int ns_q4s_q80_multi(ns_gpu* g, int nm, const void* const* w, float* const* y, const int64_t* rows, const void* x_q8_1, int64_t n_in, int64_t ncols) {
    NS_TRY
    using namespace q4s_f;
    if (nm < 1 || nm > 4) return ns_fail("ns_q4s_q80_multi: 1..4 matrices");
    if (n_in < 1024 || n_in % 32 != 0) return ns_fail("ns_q4s_q80_multi: inputs a multiple of 32, at least 1,024");
    if (ncols < 1 || ncols > Q4S_WIDE_COLS) return ns_fail("ns_q4s_q80_multi: 1..16 columns");
    Mats m{};
    m.first[0] = 0;
    for (int i = 0; i < nm; ++i) {
        m.w[i] = static_cast<const block_q8_0*>(w[i]);
        m.y[i] = y[i];
        m.rows[i] = (int) rows[i];
        m.first[i + 1] = m.first[i] + unsigned((rows[i] + WARPS - 1) / WARPS);
    }
    const auto* X0 = static_cast<const block_q8_1*>(x_q8_1);
    switch (ncols) {
        case 1: q80_multi_launch<1>(g->q, m, nm, X0, (int) n_in); break;
        case 2: q80_multi_launch<2>(g->q, m, nm, X0, (int) n_in); break;
        case 3: q80_multi_launch<3>(g->q, m, nm, X0, (int) n_in); break;
        case 4: q80_multi_launch<4>(g->q, m, nm, X0, (int) n_in); break;
        case 5: q80_multi_launch<5>(g->q, m, nm, X0, (int) n_in); break;
        case 6: q80_multi_launch<6>(g->q, m, nm, X0, (int) n_in); break;
        case 7: q80_multi_launch<7>(g->q, m, nm, X0, (int) n_in); break;
        case 8: q80_multi_launch<8>(g->q, m, nm, X0, (int) n_in); break;
        // (a wide verify pass's columns 16 a launch: the weights read once for twice the columns, each column's sums its own)
        case 9: q80_multi_launch<9>(g->q, m, nm, X0, (int) n_in); break;
        case 10: q80_multi_launch<10>(g->q, m, nm, X0, (int) n_in); break;
        case 11: q80_multi_launch<11>(g->q, m, nm, X0, (int) n_in); break;
        case 12: q80_multi_launch<12>(g->q, m, nm, X0, (int) n_in); break;
        case 13: q80_multi_launch<13>(g->q, m, nm, X0, (int) n_in); break;
        case 14: q80_multi_launch<14>(g->q, m, nm, X0, (int) n_in); break;
        case 15: q80_multi_launch<15>(g->q, m, nm, X0, (int) n_in); break;
        default: q80_multi_launch<16>(g->q, m, nm, X0, (int) n_in); break;
    }
    return 0;
    NS_CATCH
}

// the columns a wide product (ns_q4s_q80_multi, ns_q4s_q6k_cols) takes a launch
int ns_q4s_wide_cols() { return Q4S_WIDE_COLS; }

// y [ncols][n_out] = W . x for a Q6_K matrix: the shared wide Q6_K kernel (kernels/llm/common/mmvq.cpp q6k_wide_kernel)
// copied with up to 16 columns - a row a sub-group, lane g a 16-byte run of ql and of qh in each of 4 blocks a step, each
// column's sum the same statements in the same order: the shared kernel's bits at any column count
int ns_q4s_q6k_cols(ns_gpu* g, const void* w, const void* x_q8_1, float* y, int64_t n_in, int64_t n_out, int64_t ncols) {
    NS_TRY
    using namespace q4s_f;
    if (ncols < 1 || ncols > Q4S_WIDE_COLS || n_in % QK != 0) return ns_fail("ns_q4s_q6k_cols: 1..16 columns, rows of a multiple of 256");
    const auto* W0 = static_cast<const block_q6_K*>(w);
    const auto* X0 = static_cast<const block_q8_1*>(x_q8_1);
    switch (ncols) {
        case 1: q6k_cols_launch<1>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 2: q6k_cols_launch<2>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 3: q6k_cols_launch<3>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 4: q6k_cols_launch<4>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 5: q6k_cols_launch<5>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 6: q6k_cols_launch<6>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 7: q6k_cols_launch<7>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 8: q6k_cols_launch<8>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 9: q6k_cols_launch<9>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 10: q6k_cols_launch<10>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 11: q6k_cols_launch<11>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 12: q6k_cols_launch<12>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 13: q6k_cols_launch<13>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 14: q6k_cols_launch<14>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        case 15: q6k_cols_launch<15>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
        default: q6k_cols_launch<16>(g->q, W0, X0, y, (int) n_in, (int) n_out); break;
    }
    return 0;
    NS_CATCH
}

int ns_q4s_ffn_tail(ns_gpu* g, const float* ys, const float* wk, int64_t K, const float* sd, const float* gl, float* out, int64_t T, int64_t N) {
    NS_TRY
    using namespace q4s_f;
    if (T <= 0) return 0;
    // q4.cpp's moe_combine into a zeroed row, shared_add into another, then add - the same statements
    g->q.parallel_for(sycl::range<1>((size_t) (T * N)), [=](sycl::id<1> id) {
        const int64_t i = id[0], t = i / N, c = i % N;
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) acc += wk[t * K + k] * ys[(t * K + k) * N + c];
        float o = 0.0f;
        o += acc;
        float sh = 0.0f;
        sh += sigmoidf(gl[t]) * sd[i];
        o += sh;
        out[i] = o;
    });
    return 0;
    NS_CATCH
}

int ns_q4s_combine_norm(ns_gpu* g, float* R, const float* blk, const float* inj, const float* nw, float* xn, void* xq, int64_t T, int64_t S, int64_t N, float eps) {
    NS_TRY
    using namespace q4s_f;
    const int64_t rows = T * S;
    if (rows <= 0) return 0;
    if (N % WGN != 0) return ns_fail("ns_q4s_combine_norm: N a multiple of 256");
    auto* q = static_cast<block_q8_1*>(xq);
    g->q.parallel_for(sycl::nd_range<1>((size_t) rows * WGN, WGN), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t r = it.get_group(0), t = r / S;
        float* xr = R + r * N;
        // the residual update (hc_combine's statement)
        if (blk) {
            const float sg2 = 2.0f * sigmoidf(inj[r]);
            for (int64_t c = it.get_local_id(0); c < N; c += WGN) xr[c] += blk[t * N + c] * sg2;
        }
        if (!nw) return;
        // hc_norm (row_scale over the work-group of 256) and the Q8_1 blocks of its row
        float ss = 0.0f;
        for (int64_t i = it.get_local_id(0); i < N; i += WGN) ss += xr[i] * xr[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float sc = 1.0f / sycl::sqrt(ss / (float) N + eps);
        const float* wr = nw + (r % S) * N;
        auto sg = it.get_sub_group();
        for (int64_t i = it.get_local_id(0); i < N; i += WGN) {
            const float v = xr[i] * sc * wr[i];
            xn[r * N + i] = v;
            if (q) quant_lane(sg, v, (size_t) (r * N + i), q);
        }
    });
    return 0;
    NS_CATCH
}

int ns_q4s_lo_q(ns_gpu* g, const float* li, int64_t ld, float* lo, float* inj, void* loq, int64_t T, int64_t R, int64_t S) {
    NS_TRY
    using namespace q4s_f;
    if (T <= 0) return 0;
    if (R % 32 != 0 || S > 32) return ns_fail("ns_q4s_lo_q: rank a multiple of 32, at most 32 streams");
    const float inv = 1.0f / (float) S;
    auto* q = static_cast<block_q8_1*>(loq);
    const int64_t W = R + 32;   // the rank's values, then a sub-group for the inject weights
    g->q.parallel_for(sycl::nd_range<1>((size_t) (T * W), 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t i = it.get_global_id(0), t = i / W, c = i % W;
        if (c < R) {
            const float v = li[t * ld + c] * inv;
            const float s = siluf(v);
            lo[t * R + c] = s;
            quant_lane(it.get_sub_group(), s, (size_t) (t * R + c), q);
        } else if (inj && c - R < S) {
            inj[t * S + (c - R)] = li[t * ld + c] * inv;
        }
    });
    return 0;
    NS_CATCH
}

int ns_q4s_mix_q(ns_gpu* g, const float* xn, const float* gate, float* mixed, void* mq, int64_t T, int64_t S, int64_t N) {
    NS_TRY
    using namespace q4s_f;
    if (T <= 0) return 0;
    if (N % 256 != 0) return ns_fail("ns_q4s_mix_q: N a multiple of 256");
    const float inv = 1.0f / (float) S;
    auto* q = static_cast<block_q8_1*>(mq);
    g->q.parallel_for(sycl::nd_range<1>((size_t) (T * N), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t i = it.get_global_id(0), t = i / N, c = i % N;
        float acc = 0.0f;
        for (int64_t s = 0; s < S; ++s) {
            const int64_t o = (t * S + s) * N + c;
            acc += xn[o] * sigmoidf(gate[o]);
        }
        const float v = acc * inv;
        mixed[i] = v;
        quant_lane(it.get_sub_group(), v, (size_t) i, q);
    });
    return 0;
    NS_CATCH
}

int ns_q4s_swiglu_q(ns_gpu* g, float* gate, const float* up, void* outq, int64_t n) {
    NS_TRY
    using namespace q4s_f;
    if (n <= 0) return 0;
    if (n % 256 != 0) return ns_fail("ns_q4s_swiglu_q: n a multiple of 256");
    auto* q = static_cast<block_q8_1*>(outq);
    g->q.parallel_for(sycl::nd_range<1>((size_t) n, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t i = it.get_global_id(0);
        const float v = siluf(gate[i]) * up[i];
        gate[i] = v;
        quant_lane(it.get_sub_group(), v, i, q);
    });
    return 0;
    NS_CATCH
}

int ns_q4s_gdn_out_q(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, void* yq, int64_t T, int64_t H, int64_t d, float eps) {
    NS_TRY
    using namespace q4s_f;
    const int64_t rows = T * H;
    if (rows <= 0) return 0;
    if (d != 128) return ns_fail("ns_q4s_gdn_out_q: head dim 128");
    auto* q = static_cast<block_q8_1*>(yq);
    g->q.parallel_for(sycl::nd_range<1>((size_t) rows * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t r = it.get_group(0), t = r / H, h = r % H;
        const float* orow = o + r * d;
        float ss = 0.0f;
        for (int64_t i = it.get_local_id(0); i < d; i += 128) ss += orow[i] * orow[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float sc = 1.0f / sycl::sqrt(ss / (float) d + eps);
        const int64_t i = it.get_local_id(0);
        const float v = orow[i] * sc * w[i] * sigmoidf(z[t * zs + h * d + i]);
        y[r * d + i] = v;
        quant_lane(it.get_sub_group(), v, (size_t) (r * d + i), q);
    });
    return 0;
    NS_CATCH
}

int ns_q4s_gate_mul_q(ns_gpu* g, float* out, const float* q_full, int64_t gs, void* oq, int64_t T, int64_t H, int64_t D) {
    NS_TRY
    using namespace q4s_f;
    if (T <= 0) return 0;
    if ((H * D) % 256 != 0) return ns_fail("ns_q4s_gate_mul_q: H D a multiple of 256");
    auto* q = static_cast<block_q8_1*>(oq);
    // ns_q35_gate_mul's statement, then the row's Q8_1 blocks
    g->q.parallel_for(sycl::nd_range<1>((size_t) (T * H * D), 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int64_t i = it.get_global_id(0), d = i % D, h = (i / D) % H, t = i / (D * H);
        const float z = q_full[t * gs + h * 2 * D + D + d];
        float v = out[i];
        v *= 1.0f / (1.0f + sycl::exp(-z));
        out[i] = v;
        quant_lane(it.get_sub_group(), v, (size_t) i, q);
    });
    return 0;
    NS_CATCH
}

int ns_q4s_gdn_prep(ns_gpu* g, const float* co, int64_t cs, float* q, float* k, float* v, int64_t T, int64_t Hk, int64_t Hv, int64_t d, float eps) {
    NS_TRY
    if (T <= 0) return 0;
    if (d != 128) return ns_fail("ns_q4s_gdn_prep: head dim 128");
    const int64_t qd = Hk * d;
    // ns_q35_expand of q, k (heads h % Hk) and v, then ns_l2_norm's 128-item rows over q and k
    g->q.parallel_for(sycl::nd_range<1>((size_t) (T * Hv) * 128, 128), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0), t = r / Hv, h = r % Hv, c = it.get_local_id(0);
        const int64_t at = r * d + c;
        const float qv = co[t * cs + (h % Hk) * d + c];
        const float kv = co[t * cs + qd + (h % Hk) * d + c];
        v[at] = co[t * cs + 2 * qd + h * d + c];
        float s = 0.f;
        s += qv * qv;
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        const float iq = 1.f / sycl::sqrt(s + eps);
        float s2 = 0.f;
        s2 += kv * kv;
        s2 = sycl::reduce_over_group(it.get_group(), s2, sycl::plus<float>());
        const float ik = 1.f / sycl::sqrt(s2 + eps);
        float qo = qv;
        qo *= iq;
        float ko = kv;
        ko *= ik;
        q[at] = qo;
        k[at] = ko;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
