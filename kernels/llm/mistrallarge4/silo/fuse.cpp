// fuse.cpp: the mistrallarge4 silo's decode kernels (ml4s.h), copied from the qwen4 silo's (kernels/llm/qwen4/silo/fuse.cpp,
// gdec.cpp - docs/strategy.md 3.4a) and renamed, their arithmetic unchanged: the Q8_0 products that share one quantized
// input in one launch (the shared wide Q8_0 kernel's rows, kernels/llm/common/mmvq.cpp, a work-group's rows found in one
// of up to 4 matrices), SwiGLU with its output's Q8_1 blocks, and the router a sub-group a row. Each is the plain
// launches' result bit for bit (the same statements and work-group shapes), so each switch is a speed switch.
// Not measured yet on this model (2026-12-05: no GPU run).
#include "ns.h"
#include "ns_internal.hpp"
#include "ns_q8_1.hpp"
#include "../../common/quants.hpp"
#include "ml4s.h"

#include <sycl/sycl.hpp>
#include <limits>

namespace ml4s_f {
using namespace nsq;
constexpr int WARP = 32, WARPS = 4;
constexpr int WGN = 256;
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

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
}  // namespace ml4s_f

extern "C" {

int ns_ml4s_q80_multi_supported(int nm, int64_t n_in, int64_t ncols) {
    return nm >= 1 && nm <= 4 && n_in >= 1024 && n_in % 32 == 0 && ncols >= 1 && ncols <= 8 ? 1 : 0;
}

int ns_ml4s_q80_multi(ns_gpu* g, int nm, const void* const* w, float* const* y, const int64_t* rows, const void* x_q8_1, int64_t n_in, int64_t ncols) {
    NS_TRY
    using namespace ml4s_f;
    if (nm < 1 || nm > 4) return ns_fail("ns_ml4s_q80_multi: 1..4 matrices");
    if (n_in < 1024 || n_in % 32 != 0) return ns_fail("ns_ml4s_q80_multi: inputs a multiple of 32, at least 1,024");
    if (ncols < 1 || ncols > 8) return ns_fail("ns_ml4s_q80_multi: 1..8 columns");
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
        default: q80_multi_launch<8>(g->q, m, nm, X0, (int) n_in); break;
    }
    return 0;
    NS_CATCH
}

int ns_ml4s_swiglu_q_supported(int64_t n) { return n > 0 && n % 256 == 0 ? 1 : 0; }

int ns_ml4s_swiglu_q(ns_gpu* g, float* gate, const float* up, void* outq, int64_t n) {
    NS_TRY
    using namespace ml4s_f;
    if (n <= 0) return 0;
    if (n % 256 != 0) return ns_fail("ns_ml4s_swiglu_q: n a multiple of 256");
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

int ns_ml4s_route_supported(int64_t E, int64_t K) { return E > 0 && E <= 256 && E % 32 == 0 && K >= 1 && K <= 16 ? 1 : 0; }

int ns_ml4s_route(ns_gpu* g, const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K) {
    NS_TRY
    using namespace ml4s_f;
    constexpr int RSG = 32;
    if (T <= 0) return 0;
    if (E > 8 * RSG || E % RSG != 0 || K > 16) return ns_fail("ns_ml4s_route: at most 256 experts (a multiple of 32), 16 used");
    g->q.parallel_for(sycl::nd_range<1>((size_t) T * RSG, RSG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(RSG)]] {
        auto sg = it.get_sub_group();
        const int64_t t = it.get_group(0);
        const int lane = (int) sg.get_local_linear_id();
        const float* l = logits + t * E;
        const int per = (int) (E / RSG);   // the lane's logits: expert lane + 32 j
        float v[8];
        float mx = NEG_INF;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = j < per ? l[lane + RSG * j] : NEG_INF;
            if (j < per) mx = sycl::fmax(mx, v[j]);
        }
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        uint32_t taken = 0;
        float mine = 0.0f, sum = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            // the lane's best untaken (j ascending is the expert ascending within a lane: the lower index on a tie)
            float bv = NEG_INF;
            int be = -1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j >= per || (taken & (1u << j))) continue;
                if (be < 0 || v[j] > bv) { bv = v[j]; be = lane + RSG * j; }
            }
            // over the sub-group: the largest value, then the lowest expert holding it
            const float gb = sycl::reduce_over_group(sg, be >= 0 ? bv : NEG_INF, sycl::maximum<float>());
            const int cand = (be >= 0 && bv == gb) ? be : (int) E;
            const int best = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
            if (best % RSG == lane) taken |= 1u << (best / RSG);
            if (lane == 0) ids[t * K + k] = (int32_t) best;
            const float pk = sycl::exp(gb - mx);
            sum += pk;
            if (lane == k) mine = pk;
        }
        if (lane < K) w[t * K + lane] = mine / sum;
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
