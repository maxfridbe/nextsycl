// pmoe.cpp: the qwen4nvfp4 silo's routed experts for a prompt pass (q4n.h). The qwen4 silo decodes a K-quant tile into local
// memory for four threads to share, because its decode is dear; NVFP4's is ~5 vector operations a 32 weights, so a thread here
// decodes the 16 x 16 tiles it multiplies in its own registers - no local memory, no barriers - for up to 32 activation rows.
// Gate and up share the thread (and the activation tiles it
// loads), and the SwiGLU of their sums is stored as the down product's activation tile.
#include "q4n.hpp"

namespace q4n {
// row tiles (of 8) a thread takes at most. 32 activation rows x 2 groups of outputs: 64 of the thread's 128 registers are sums.
// More rows a thread share a decode further but want 256 registers (half the threads) and spilled at 64 rows: B70, 2,048 rows
// of a layer, gate | up 1.12 ms so, 2.8 ms with 64 rows (docs/ports/qwen4-nvfp4.md)
constexpr int MA = 4;
constexpr int TR = 8 * MA;   // rows a tile

struct PmArgs {
    const uint8_t* base;
    int64_t stride, off;
    const float* tails;
    const int32_t* tiles;
    const half* xa;
    half* ha;
    const int32_t* out_rows;
    half* ys;
    int n, ff, ntiles;
};

// a step's 4 tiles of two matrices (16 outputs each) x M row tiles: acc0, acc1 [8 M][16]
template <int FORM, int M>
Q4N_FN void pair_step(const uint8_t* w0, const uint8_t* w1, const half* xt, int c16, int k, V<float, 128 * M>& acc0, V<float, 128 * M>& acc1) {
    Step<FORM> s0, s1;
    s0.load(w0);
    s1.load(w1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        V<half, 256> b0 = s0.tile(q), b1 = s1.tile(q);
#pragma unroll
        for (int i = 0; i < M; ++i) {
            V<half, 128> x = es::block_load<half, 128>(xt + (int64_t(i) * c16 + k / 16 + q) * 128, A64);
            V<float, 128> t = acc0.template select<128, 1>(128 * i);
            acc0.template select<128, 1>(128 * i) = xmx::dpas<8, 8, float, float, half, half>(t, b0, x);
            V<float, 128> u = acc1.template select<128, 1>(128 * i);
            acc1.template select<128, 1>(128 * i) = xmx::dpas<8, 8, float, float, half, half>(u, b1, x);
        }
    }
}

template <int FORM, int M>
Q4N_FN void pgu_body(const PmArgs& a, int e, int first, int c) {
    constexpr int B = FP4_STEP;
    const uint8_t* wg = a.base + e * a.stride + c * group_bytes(FORM, a.n);
    const uint8_t* wu = wg + a.off;
    const half* xt = a.xa + int64_t(first) * (a.n / 16) * 128;
    V<float, 128 * M> ag = 0.0f, au = 0.0f;
    for (int s = 0; s < a.n / STEP; ++s) pair_step<FORM, M>(wg + int64_t(s) * B, wu + int64_t(s) * B, xt, a.n / 16, s * STEP, ag, au);
    const float sg = a.tails[4 * e] * post_of(FORM), su = a.tails[4 * e + 1] * post_of(FORM);
    half* ht = a.ha + (int64_t(first) * (a.ff / 16) + c) * 128;
#pragma unroll
    for (int i = 0; i < M; ++i) {
        V<half, 128> h;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            V<float, 32> gv = ag.template select<32, 1>(128 * i + 32 * j), uv = au.template select<32, 1>(128 * i + 32 * j);
            gv = gv * sg;
            uv = uv * su;
            h.template select<32, 1>(32 * j) = V<half, 32>(V<float, 32>(gv * sigmoid_v<32>(gv) * uv));
        }
        es::block_store<half, 128>(ht + int64_t(i) * (a.ff / 16) * 128, h, A64);
    }
}

template <int FORM>
void pgu_launch(sycl::queue& q, const PmArgs a) {
    const int groups = a.ff / GR;
    // (a work-group a tile: its threads load the same activation tiles, from the core's cache after the first)
    launch<128>(q, (size_t) a.ntiles * groups, (size_t) groups, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int ti = (int) it.get_group(0), c = (int) it.get_local_id(0);
        const int e = a.tiles[3 * ti], first = a.tiles[3 * ti + 1], m = (a.tiles[3 * ti + 2] + 7) / 8;
        switch (m) {
            case 1: pgu_body<FORM, 1>(a, e, first, c); break;
            case 2: pgu_body<FORM, 2>(a, e, first, c); break;
            case 3: pgu_body<FORM, 3>(a, e, first, c); break;
            case 4: pgu_body<FORM, 4>(a, e, first, c); break;
            default: break;
        }
    });
}

// 32 outputs of the down product of a tile's rows, each row written where its (token, rank) slot is
template <int FORM, int M>
Q4N_FN void pdown_body(const PmArgs& a, int e, int first, int rows, int c) {
    constexpr int B = FP4_STEP;
    const int64_t gb = group_bytes(FORM, a.ff);
    const uint8_t* w = a.base + e * a.stride + a.off + int64_t(2 * c) * gb;
    const half* xt = a.ha + int64_t(first) * (a.ff / 16) * 128;
    V<float, 128 * M> a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < a.ff / STEP; ++s) pair_step<FORM, M>(w + int64_t(s) * B, w + gb + int64_t(s) * B, xt, a.ff / 16, s * STEP, a0, a1);
    const float sd = a.tails[4 * e + 2] * post_of(FORM);
#pragma unroll
    for (int i = 0; i < M; ++i) {
        V<int32_t, 8> o = es::block_load<int32_t, 8>(a.out_rows + (first + i) * 8, A4);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = o[r];
            if (8 * i + r >= rows) break;
            V<float, 32> v;
            v.template select<16, 1>(0) = a0.template select<16, 1>(128 * i + 16 * r);
            v.template select<16, 1>(16) = a1.template select<16, 1>(128 * i + 16 * r);
            v = v * sd;
            es::block_store<half, 32>(a.ys + int64_t(row) * a.n + 32 * c, V<half, 32>(v), A64);
        }
    }
}

template <int FORM>
void pdown_launch(sycl::queue& q, const PmArgs a) {
    const int blocks = a.n / 32;
    launch<128>(q, (size_t) a.ntiles * blocks, 64, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int at = (int) it.get_global_id(0), ti = at / blocks, c = at % blocks;
        const int e = a.tiles[3 * ti], first = a.tiles[3 * ti + 1], rows = a.tiles[3 * ti + 2];
        switch ((rows + 7) / 8) {
            case 1: pdown_body<FORM, 1>(a, e, first, rows, c); break;
            case 2: pdown_body<FORM, 2>(a, e, first, rows, c); break;
            case 3: pdown_body<FORM, 3>(a, e, first, rows, c); break;
            case 4: pdown_body<FORM, 4>(a, e, first, rows, c); break;
            default: break;
        }
    });
}
}  // namespace q4n

extern "C" {

int ns_q4n_tile_rows(void) { return q4n::TR; }

int ns_q4n_rowtiles(ns_gpu* g, const float* x, int64_t xs, const int32_t* idx, int64_t t, int64_t cols, void* xa) {
    NS_TRY
    using namespace q4n;
    if (t < 1 || cols % STEP != 0) return ns_fail("ns_q4n_rowtiles: rows of a multiple of 64");
    const int nt = (int) ((t + 7) / 8), steps = (int) (cols / STEP), rows = (int) t, c16 = (int) (cols / 16);
    auto* out = static_cast<half*>(xa);
    launch<128>(g->q, (size_t) nt * steps, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int at = (int) it.get_global_id(0), r8 = at / steps, k = at % steps * STEP;
        V<half, 512> h = half(0.0f);   // [8 rows][64]
        for (int r = 0; r < 8; ++r) {
            const int row = r8 * 8 + r;
            const int src = row < rows ? (idx ? idx[row] : row) : -1;
            if (src < 0) continue;
            V<float, 64> f = es::block_load<float, 64>(x + int64_t(src) * xs + k, A4);
            h.template select<64, 1>(64 * r) = V<half, 64>(f);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            V<half, 128> o;
#pragma unroll
            for (int r = 0; r < 8; ++r) o.template select<16, 1>(16 * r) = h.template select<16, 1>(64 * r + 16 * q);
            es::block_store<half, 128>(out + (int64_t(r8) * c16 + k / 16 + q) * 128, o, A64);
        }
    });
    return 0;
    NS_CATCH
}

int ns_q4n_pexperts_gu(ns_gpu* g, int form, const void* base, int64_t stride, int64_t up_off, const float* tails, const int32_t* tiles, int64_t ntiles,
                       const void* xa, void* ha, int64_t n, int64_t ff) {
    NS_TRY
    using namespace q4n;
    if (!fp4_form(form) || n % (2 * STEP) != 0 || ff % GR != 0) return ns_fail("ns_q4n_pexperts_gu: a form or shape it does not take");
    if (ntiles < 1) return 0;
    const PmArgs a{static_cast<const uint8_t*>(base), stride, up_off, tails, tiles, static_cast<const half*>(xa), static_cast<half*>(ha), nullptr, nullptr, (int) n, (int) ff, (int) ntiles};
    if (form == Q4N_NVFP4) pgu_launch<Q4N_NVFP4>(g->q, a);
    else pgu_launch<Q4N_Q2_0>(g->q, a);
    return 0;
    NS_CATCH
}

int ns_q4n_pexperts_down(ns_gpu* g, int form, const void* base, int64_t stride, int64_t down_off, const float* tails, const int32_t* tiles, int64_t ntiles,
                         const void* ha, const int32_t* out_rows, void* ys, int64_t n, int64_t ff) {
    NS_TRY
    using namespace q4n;
    if (!fp4_form(form) || ff % (2 * STEP) != 0 || n % 1024 != 0) return ns_fail("ns_q4n_pexperts_down: a form or shape it does not take");
    if (ntiles < 1) return 0;
    const PmArgs a{static_cast<const uint8_t*>(base), stride, down_off, tails, tiles, nullptr, const_cast<half*>(static_cast<const half*>(ha)), out_rows, static_cast<half*>(ys), (int) n, (int) ff,
                   (int) ntiles};
    if (form == Q4N_NVFP4) pdown_launch<Q4N_NVFP4>(g->q, a);
    else pdown_launch<Q4N_Q2_0>(g->q, a);
    return 0;
    NS_CATCH
}

int ns_q4n_pcombine(ns_gpu* g, const void* ys, const float* w, float* out, int64_t t, int64_t K, int64_t n) {
    NS_TRY
    using namespace q4n;
    if (t < 1 || n % 128 != 0) return ns_fail("ns_q4n_pcombine: rows of a multiple of 128");
    const auto* y = static_cast<const half*>(ys);
    const int c = (int) (n / 128), k_ = (int) K;
    launch<128>(g->q, (size_t) t * c, 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int at = (int) it.get_global_id(0), r = at / c, b = at % c;
        V<float, 128> acc = 0.0f;
        for (int k = 0; k < k_; ++k) {
            V<half, 128> v = es::block_load<half, 128>(y + (int64_t(r) * k_ + k) * n + 128 * b, A64);
            acc += V<float, 128>(v) * w[r * k_ + k];
        }
        es::block_store<float, 128>(out + int64_t(r) * n + 128 * b, acc, A4);
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
