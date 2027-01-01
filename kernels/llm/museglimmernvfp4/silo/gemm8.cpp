// gemm8.cpp: the museglimmernvfp4 silo's prompt products in int8 (mgn.h): the NVFP4 weights with their scales folded in rounded to int8, a
// scale every 256 inputs of a row, a matrix at a time into a work buffer; then W8A8 products on the matrix unit, which takes twice
// the inputs a step that half does. Each block of 256 inputs is summed exactly (int32), then turned to float32 with the two scales.
#include "xmx.hpp"

namespace mgn {
constexpr int64_t A4K = 4096;
inline int64_t w8_scales_at(int64_t rows, int64_t cols) { return (rows * cols + A4K - 1) / A4K * A4K; }

// a thread a block of a group, 256 inputs x 16 rows: each row's largest value, then the values rounded (the block read and decoded twice:
// its 4,096 halves would be every register a thread has)
void w8_launch(sycl::queue& q, const uint8_t* w, float scale, int64_t rows, int64_t cols, uint8_t* w8) {
    const int64_t nb = cols / BLK, groups = rows / GR, gb = group_bytes(cols);
    float* sw = reinterpret_cast<float*>(w8 + w8_scales_at(rows, cols));
    launch<128>(q, (size_t) (groups * nb), 1, [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        constexpr int NS = BLK / STEP;
        const int64_t at = (int64_t) it.get_global_id(0), g = at / nb, b = at % nb;
        const uint8_t* p = w + g * gb + b * NS * SB;
        V<half, 32> m = half(0.0f);
        for (int i = 0; i < NS; ++i) {
            Step s;
            s.load(p + i * SB);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                V<half, 256> t = s.tile(q);
#pragma unroll
                for (int j = 0; j < 8; ++j) m = es::max<half>(m, V<half, 32>(es::abs<half>(V<half, 32>(t.template select<32, 1>(32 * j)))));
            }
        }
        V<half, 16> m0 = m.template select<16, 2>(0), m1 = m.template select<16, 2>(1);
        V<float, 16> mx = V<half, 16>(es::max<half>(m0, m1));
        V<float, 16> up = 127.0f / es::max<float>(mx, V<float, 16>(1e-6f));
        es::block_store<float, 16>(sw + (g * nb + b) * 16, V<float, 16>(mx * (scale * POST / 127.0f)), A4);
        // (in half: 127 / the largest to 11 bits, within 0.06 of a step of the value it rounds)
        V<half, 16> uh = up;
        V<half, 32> up2;
        up2.template select<16, 2>(0) = uh;
        up2.template select<16, 2>(1) = uh;
        uint8_t* o = w8 + (g * cols + b * BLK) * GR;
        // two quarters are a tile of 32 inputs: fours of inputs from two pairs
        for (int i = 0; i < NS; ++i) {
            Step s;
            s.load(p + i * SB);
#pragma unroll
            for (int b2 = 0; b2 < 2; ++b2) {
                V<uint32_t, 128> t;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    V<half, 256> v = s.tile(2 * b2 + h);
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        // 1536 + n in half has its units in the last place: the sum rounds to the nearest integer and n is its low byte.
                        // Two pairs of 16 rows, a dword a row: bytes 0 and 2 of each, the second's between the first's
                        V<half, 32> a = v.template select<32, 1>(64 * f), b = v.template select<32, 1>(64 * f + 32);
                        a = a * up2 + half(1536.0f);
                        b = b * up2 + half(1536.0f);
                        V<uint32_t, 16> ad = a.template bit_cast_view<uint32_t>(), bd = b.template bit_cast_view<uint32_t>();
                        t.template select<16, 1>(16 * (4 * h + f)) = (ad & 0x00FF00FFu) | ((bd & 0x00FF00FFu) << 8);
                    }
                }
                V<uint64_t, 64> t8 = t.template bit_cast_view<uint64_t>();
                es::block_store<uint64_t, 64>(reinterpret_cast<uint64_t*>(o + (2 * i + b2) * 512), t8, A64);
            }
        }
    });
}

struct G8Args {
    const uint8_t* w8;
    const float* sw;
    const int8_t* xa;
    const float* sx;
    float* y;
    int64_t ys;
    int cols, rows, t;
};

// A thread (256 registers: xmx.hpp) takes M tiles of 8 activation rows x 2 groups of 16 outputs - columns 2 c and 2 c + 1, or (ACT) gate's c
// and up's c, their SwiGLU -, a lane an output of each. pf: the group whose tiles it asks for ahead of the work-group (2: none); px: whether
// it does so for its activation rows
constexpr int G8M = 4, G8N = 2;
template <int M, bool ACT>
inline void g8_body(const G8Args& a, sycl::sub_group sg, int r8, int c, int pf, bool px) {
    using namespace mgnx;
    const int lane = (int) sg.get_local_linear_id(), nb = a.cols / BLK, c32 = a.cols / 32, groups = a.rows / GR;
    const int64_t gb = int64_t(a.cols) * GR;
    // (an odd last group: taken twice, written once)
    const int gi[G8N] = {ACT ? c : 2 * c, ACT ? c + groups / 2 : sycl::min(2 * c + 1, groups - 1)};
    const int8_t* xt = a.xa + int64_t(r8) * c32 * 256;
    f8v f[M][G8N];
#pragma unroll
    for (int i = 0; i < M; ++i)
#pragma unroll
        for (int n = 0; n < G8N; ++n) f[i][n] = f8v{};
    for (int b = 0; b < nb; ++b) {
        i8v s[M][G8N];
#pragma unroll
        for (int i = 0; i < M; ++i)
#pragma unroll
            for (int n = 0; n < G8N; ++n) s[i][n] = i8v{};
#pragma unroll
        for (int i32 = 0; i32 < BLK / 32; ++i32) {
            const int64_t k = b * (BLK / 32) + i32;
            // (4 steps ahead: at 8 and 16 the tiles have left the core's cache again before they are used, at 2 they are not there yet)
            constexpr int PF = 4;
            if (i32 % 2 == 0 && pf < G8N && k + PF + 1 < c32) ahead(a.w8 + gi[pf] * gb + (k + PF) * 512, lane);
            if (i32 % 4 == 0 && px && k + PF + 3 < c32)
#pragma unroll
                for (int i = 0; i < M; ++i) ahead(xt + (int64_t(i) * c32 + k + PF) * 256, lane);
            i8v w[G8N];
#pragma unroll
            for (int n = 0; n < G8N; ++n) w[n] = load_b(a.w8 + gi[n] * gb + k * 512);
#pragma unroll
            for (int i = 0; i < M; ++i) {
                const s8v x = load_a(xt + (int64_t(i) * c32 + k) * 256);
#pragma unroll
                for (int n = 0; n < G8N; ++n) s[i][n] = mad8(x, w[n], s[i][n]);
            }
        }
        float sw[G8N];
#pragma unroll
        for (int n = 0; n < G8N; ++n) sw[n] = a.sw[(int64_t(gi[n]) * nb + b) * 16 + lane];
#pragma unroll
        for (int i = 0; i < M; ++i) {
            const sycl::vec<float, 8> sx = *reinterpret_cast<const sycl::vec<float, 8>*>(a.sx + (int64_t(r8 + i) * nb + b) * 8);
#pragma unroll
            for (int n = 0; n < G8N; ++n)
#pragma unroll
                for (int r = 0; r < 8; ++r) f[i][n][r] += (float) s[i][n][r] * (sw[n] * sx[r]);
        }
    }
#pragma unroll
    for (int i = 0; i < M; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = (r8 + i) * 8 + r;
            if (row >= a.t) continue;
            float* y = a.y + int64_t(row) * a.ys;
            if constexpr (ACT) {
                const float v = f[i][0][r];
                y[gi[0] * 16 + lane] = v / (1.0f + sycl::native::exp(-v)) * f[i][1][r];
            } else {
                y[gi[0] * 16 + lane] = f[i][0][r];
                if (gi[1] != gi[0]) y[gi[1] * 16 + lane] = f[i][1][r];
            }
        }
}

// a work-group: 8 blocks of 32 rows x 4 columns of threads, a core's 32 threads; its neighbour takes the next rows against the same weights: they
// run together, so a weight comes from memory about once a launch and from the shared cache for the rest
template <bool ACT>
void g8_launch(sycl::queue& q, const G8Args a) {
    constexpr int CB = 4, RB = 8;
    const int groups = a.rows / GR, nc = ACT ? groups / 2 : (groups + 1) / 2, nr = (a.t + 8 * G8M - 1) / (8 * G8M);
    const int gr = (nr + RB - 1) / RB, gc = (nc + CB - 1) / CB;
    mgnx::launch(q, (size_t) gr * gc * RB * CB, RB * CB, [=](sycl::nd_item<1> it) {
        auto sg = it.get_sub_group();
        const int g = (int) it.get_group(0), l = (int) sg.get_group_linear_id();
        const int rb = g % gr * RB + l / CB, c = g / gr * CB + l % CB;
        if (rb >= nr || c >= nc) return;
        // (the last rows: tile by tile, so none past the rows is read)
        const int left = (a.t - rb * 8 * G8M + 7) / 8;
        if (left >= G8M) g8_body<G8M, ACT>(a, sg, rb * G8M, c, l / CB, l % CB == 0);
        else
            for (int i = 0; i < left; ++i) g8_body<1, ACT>(a, sg, rb * G8M + i, c, G8N, false);
    });
}
}  // namespace mgn

extern "C" {

size_t ns_mgn_w8_scales_at(int64_t rows, int64_t cols) { return (size_t) mgn::w8_scales_at(rows, cols); }
size_t ns_mgn_w8_bytes(int64_t rows, int64_t cols) { return (size_t) (mgn::w8_scales_at(rows, cols) + rows * (cols / mgn::BLK) * 4); }

int ns_mgn_w8(ns_gpu* g, const void* w, float scale, int64_t rows, int64_t cols, void* w8) {
    NS_TRY
    if (!ns_mgn_supported(rows, cols)) return ns_fail("ns_mgn_w8: a shape it does not take");
    mgn::w8_launch(g->q, static_cast<const uint8_t*>(w), scale, rows, cols, static_cast<uint8_t*>(w8));
    return 0;
    NS_CATCH
}

int ns_mgn_gemm8(ns_gpu* g, const void* w8, const void* xa, float* y, int64_t ys, int64_t cols, int64_t rows, int64_t t, int act) {
    NS_TRY
    using namespace mgn;
    if (!ns_mgn_supported(rows, cols) || t < 1 || (act && rows % (2 * GR) != 0)) return ns_fail("ns_mgn_gemm8: a shape it does not take");
    const auto* w = static_cast<const uint8_t*>(w8);
    const auto* x = static_cast<const uint8_t*>(xa);
    const G8Args a{w, reinterpret_cast<const float*>(w + w8_scales_at(rows, cols)), reinterpret_cast<const int8_t*>(x),
                   reinterpret_cast<const float*>(x + ns_mgn_x_scales_at(cols, t)), y, ys, (int) cols, (int) rows, (int) t};
    if (act) g8_launch<true>(g->q, a);
    else g8_launch<false>(g->q, a);
    return 0;
    NS_CATCH
}

}  // extern "C"
