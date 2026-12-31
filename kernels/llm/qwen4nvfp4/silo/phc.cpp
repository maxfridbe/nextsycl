// phc.cpp: the qwen4nvfp4 silo's hyper-connections for a prompt pass (q4n.h). Run as separate steps, a mix writes and reads the
// four float32 streams of every row six times over (the update, the norm, its conversion to half, the gates, the mean): on the
// B70 that memory traffic was the cost, not the products. Here the update, the norm and the conversion are one launch, whose
// normed streams are the matrix unit's row tiles; the down product ends in its SiLU, stored as the up product's row tiles; the
// up product's results are never stored: a thread holds a block's gates, multiplies them with the streams and writes the mean.
#include "q4n.hpp"

namespace q4n {
struct NormArgs {
    float* R;
    const float* blk;
    const float* inj;
    const float* nw;
    half* xa;
    int t, S, N;
    float eps;
};

// a work-group a tile of 8 rows of one stream: a thread a row for the update and the sum of squares, then a thread a slice of
// the columns for the 8 rows' normed halves
void norm_launch(sycl::queue& q, const NormArgs a) {
    const int nt = (a.t + 7) / 8;
    launch<128>(q, (size_t) nt * a.S * 8, 8, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        es::slm_init<64>();
        const int g = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const int r8 = g / a.S, s = g % a.S, row = r8 * 8 + l;
        float sc = 0.0f;
        if (row < a.t) {
            float* x = a.R + (int64_t(row) * a.S + s) * a.N;
            float w = 0.0f;
            if (a.blk) {
                V<float, 1> v = -a.inj[row * a.S + s];
                v = es::exp(v);
                w = 2.0f / (1.0f + v[0]);
            }
            V<float, 64> ss = 0.0f;
            for (int c = 0; c < a.N; c += 128) {
                V<float, 128> v = es::block_load<float, 128>(x + c, A4);
                if (a.blk) {
                    V<float, 128> b = es::block_load<float, 128>(a.blk + int64_t(row) * a.N + c, A4);
                    v = v + b * w;
                    es::block_store<float, 128>(x + c, v, A4);
                }
                ss += v.template select<64, 1>(0) * v.template select<64, 1>(0);
                ss += v.template select<64, 1>(64) * v.template select<64, 1>(64);
            }
            const float sum = es::reduce<float>(ss, std::plus<>());
            V<float, 1> m = sum / (float) a.N + a.eps;
            m = es::rsqrt(m);
            sc = m[0];
        }
        es::slm_scalar_store<float>((uint32_t) (4 * l), sc);
        if (!a.xa) return;
        if (a.blk) es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::group>();
        es::barrier();
        V<float, 8> scs = es::slm_block_load<float, 8>(0);
        // columns [l N / 8, (l + 1) N / 8): 64 at a time, 4 tiles
        const int n8 = a.N / 8;
        for (int c = l * n8; c < (l + 1) * n8; c += 64) {
            V<float, 64> nw = es::block_load<float, 64>(a.nw + s * a.N + c, A4);
            V<half, 512> h = half(0.0f);
            for (int r = 0; r < 8; ++r) {
                if (r8 * 8 + r >= a.t) break;
                V<float, 64> v = es::block_load<float, 64>(a.R + (int64_t(r8 * 8 + r) * a.S + s) * a.N + c, A4);
                const float k = scs[r];
                v = v * k * nw;
                h.template select<64, 1>(64 * r) = V<half, 64>(v);
            }
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                V<half, 128> o;
#pragma unroll
                for (int r = 0; r < 8; ++r) o.template select<16, 1>(16 * r) = h.template select<16, 1>(64 * r + 16 * q4);
                es::block_store<half, 128>(a.xa + (int64_t(r8) * (a.S * a.N / 16) + (s * a.N + c) / 16 + q4) * 128, o, A64);
            }
        }
    });
}

struct DownArgs {
    const uint8_t* w;
    const float* ws;
    const uint8_t* iw;   // the inject rows (half), null: none
    const float* is;
    const half* xa;
    half* la;
    float* inj;
    int t, R, S, cols;
};

// 32 rows x 16 outputs over a share of the inputs: M row tiles
template <int FORM, int M>
Q4N_FN void down_part(const uint8_t* w, const half* xt, int c16, int k0, int k1, V<float, 128 * M>& acc) {
    constexpr int TB = Step<FORM>::BYTES / 4;
    for (int k = k0; k < k1; k += 32) {
        // two tiles of inputs, their loads out together
        V<half, 256> b0 = tile_at<FORM>(w + int64_t(k / 16) * TB), b1 = tile_at<FORM>(w + int64_t(k / 16 + 1) * TB);
#pragma unroll
        for (int i = 0; i < M; ++i) {
            V<half, 256> x = es::block_load<half, 256>(xt + (int64_t(i) * c16 + k / 16) * 128, A64);
            V<float, 128> t = acc.template select<128, 1>(128 * i);
            t = xmx::dpas<8, 8, float, float, half, half>(t, b0, V<half, 128>(x.template select<128, 1>(0)));
            t = xmx::dpas<8, 8, float, float, half, half>(t, b1, V<half, 128>(x.template select<128, 1>(128)));
            acc.template select<128, 1>(128 * i) = t;
        }
    }
}

// a work-group: 32 rows x 16 of the down rows' outputs (or the inject rows'), its threads a share of the inputs each
constexpr int DS = 8;
void hc_down_launch(sycl::queue& q, const DownArgs a) {
    const int rb = (a.t + 31) / 32, groups = a.R / GR + (a.iw ? 1 : 0);
    launch<128>(q, (size_t) rb * groups * DS, DS, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        constexpr int M = 4;
        es::slm_init<DS * M * 512>();
        const int g = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const int r32 = g / groups, c = g % groups, c16 = a.cols / 16;
        const bool ij = c == a.R / GR;
        const half* xt = a.xa + int64_t(r32) * 4 * c16 * 128;
        V<float, 128 * M> acc = 0.0f;
        const int k0 = a.cols / DS * l, k1 = k0 + a.cols / DS;
        if (ij) down_part<Q4N_F16, M>(a.iw, xt, c16, k0, k1, acc);
        else down_part<Q4N_E4M3, M>(a.w + c * group_bytes(Q4N_E4M3, a.cols), xt, c16, k0, k1, acc);
#pragma unroll
        for (int i = 0; i < M; ++i) es::slm_block_store<float, 128>((uint32_t) ((l * M + i) * 512), V<float, 128>(acc.template select<128, 1>(128 * i)));
        es::barrier();
        // the shares' sums in order, a row tile a thread of the first four
        if (l >= M) return;
        V<float, 128> v = es::slm_block_load<float, 128>((uint32_t) (l * 512));
#pragma unroll
        for (int o = 1; o < DS; ++o) v += es::slm_block_load<float, 128>((uint32_t) ((o * M + l) * 512));
        V<float, 16> sc = es::block_load<float, 16>((ij ? a.is : a.ws + c * GR), A4);
        sc = sc * (0.25f * post_of(ij ? Q4N_F16 : Q4N_E4M3));
#pragma unroll
        for (int r = 0; r < 8; ++r) v.template select<16, 1>(16 * r) *= sc;
        const int first = r32 * 32 + l * 8;
        if (first >= a.t) return;
        if (ij) {
            for (int r = 0; r < 8; ++r)
                if (first + r < a.t) es::block_store<float, 4>(a.inj + int64_t(first + r) * a.S, V<float, 4>(v.template select<4, 1>(16 * r)), A4);
        } else {
            V<half, 128> h;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                V<float, 32> u = v.template select<32, 1>(32 * j);
                h.template select<32, 1>(32 * j) = V<half, 32>(V<float, 32>(u * sigmoid_v<32>(u)));
            }
            es::block_store<half, 128>(a.la + (int64_t(r32 * 4 + l) * (a.R / 16) + c) * 128, h, A64);
        }
    });
}

struct UpArgs {
    const uint8_t* up;
    const float* s;
    const half* la;
    const half* xa;
    float* mixed;
    int t, R, N;
};

// 32 rows x 16 of the mixed row's values: for each stream its 16 gate rows, their sigmoid x the normed stream, summed
void hc_up_launch(sycl::queue& q, const UpArgs a) {
    const int rb = (a.t + 31) / 32, ch = a.N / GR;
    launch<128>(q, (size_t) rb * ch, 32, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        constexpr int M = 4;
        const int at = (int) it.get_global_id(0), r32 = at / ch, c = at % ch;
        const int l16 = a.R / 16, x16 = 4 * a.N / 16;
        const int left = a.t - r32 * 32;
        const half* lt = a.la + int64_t(r32) * 4 * l16 * 128;
        V<float, 128 * M> sum = 0.0f;
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const uint8_t* w = a.up + int64_t(s * ch + c) * group_bytes(Q4N_E4M3, a.R);
            V<float, 16> sc = es::block_load<float, 16>(a.s + s * a.N + c * GR, A4);
            sc = sc * post_of(Q4N_E4M3);
            V<float, 128 * M> acc = 0.0f;
            down_part<Q4N_E4M3, M>(w, lt, l16, 0, a.R, acc);
#pragma unroll
            for (int i = 0; i < M; ++i) {
                V<half, 128> xh = es::block_load<half, 128>(a.xa + (int64_t(r32 * 4 + i) * x16 + s * ch + c) * 128, A64);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    V<float, 16> v = acc.template select<16, 1>(128 * i + 16 * r);
                    v = v * sc;
                    V<float, 16> x = xh.template select<16, 1>(16 * r);
                    sum.template select<16, 1>(128 * i + 16 * r) += x * sigmoid_v<16>(v);
                }
            }
        }
        sum = sum * 0.25f;
#pragma unroll
        for (int r = 0; r < 8 * M; ++r) {
            if (r >= left) break;
            es::block_store<float, 16>(a.mixed + int64_t(r32 * 32 + r) * a.N + c * GR, V<float, 16>(sum.template select<16, 1>(16 * r)), A4);
        }
    });
}
}  // namespace q4n

extern "C" {

int ns_q4n_phc_norm(ns_gpu* g, float* R, const float* blk, const float* inj, const float* nw, void* xa, int64_t t, int64_t S, int64_t N, float eps) {
    NS_TRY
    using namespace q4n;
    if (t < 1 || N % 512 != 0 || (blk && !inj) || (xa && !nw)) return ns_fail("ns_q4n_phc_norm: rows of a multiple of 512");
    norm_launch(g->q, NormArgs{R, blk, inj, nw, static_cast<half*>(xa), (int) t, (int) S, (int) N, eps});
    return 0;
    NS_CATCH
}

int ns_q4n_phc_mix(ns_gpu* g, const ns_q4n_seg* down, const ns_q4n_seg* inject, const ns_q4n_seg* up, const void* xa, void* la, float* inj, float* mixed, int64_t t, int64_t S,
                   int64_t N, int64_t R) {
    NS_TRY
    using namespace q4n;
    if (t < 1 || S != 4 || N % (32 * GR) != 0 || R % STEP != 0 || down->form != Q4N_E4M3 || up->form != Q4N_E4M3 || (inject && inject->form != Q4N_F16) || down->rows != R ||
        up->rows != S * N || (S * N) % (32 * DS) != 0 || (inject && !inj))
        return ns_fail("ns_q4n_phc_mix: a form or shape it does not take");
    const auto* x = static_cast<const half*>(xa);
    hc_down_launch(g->q, DownArgs{static_cast<const uint8_t*>(down->w), down->s, inject ? static_cast<const uint8_t*>(inject->w) : nullptr, inject ? inject->s : nullptr, x, static_cast<half*>(la), inj,
                                  (int) t, (int) R, (int) S, (int) (S * N)});
    hc_up_launch(g->q, UpArgs{static_cast<const uint8_t*>(up->w), up->s, static_cast<const half*>(la), x, mixed, (int) t, (int) R, (int) N});
    return 0;
    NS_CATCH
}

}  // extern "C"
