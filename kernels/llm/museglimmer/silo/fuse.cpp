// fuse.cpp: the museglimmer silo's joined small kernels of a decode or verify pass (1..32 rows): launches the engine
// made apart, made one, with the same arithmetic (each output the same bits as before):
//
// - ns_mg_qkv_rope: the q and k norms with their rotations (mg.cpp's ns_mg_qk_norm_rope; tree.cpp's ns_mg_tree_rope
//   for a draft tree's rows, at their depths) for every head of the stacked q / k / v / gate product's rows, read in
//   place (no columns copied out), v copied out beside them, and the rows' keys and values stored as halves in the ring
//   caches (mg.cpp's ns_mg_kv_store) - five launches a layer made one;
// - ns_mg_xq_s: the activations' quantize (ns_mg_xq) of strided rows: the attention's gate and the SwiGLU's gate and
//   up read where the stacked products left them.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"
#include "xq.hpp"

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

namespace {
constexpr int SG = 16;
using half = sycl::half;
}  // namespace

extern "C" {

int ns_mg_qkv_rope(ns_gpu* g, const float* y, int64_t ys, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, const float* qw, const float* kw, float eps,
                   int rope, float theta, int64_t p0, const int32_t* dep, float* qo, float* ko, float* vo, void* kc, void* vc, int64_t cap) {
    NS_TRY
    if (T <= 0) return 0;
    if (D % (2 * SG) != 0) return ns_fail("ns_mg_qkv_rope: D a multiple of 32");
    if (kc && T > cap) return ns_fail("ns_mg_qkv_rope: more rows than the cache's slots");
    const int64_t H = Hq + Hkv, qd = Hq * D, kd = Hkv * D;
    half* kh = (half*) kc;
    half* vh = (half*) vc;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * H) * SG), sycl::range<1>(SG)),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int l = (int) sg.get_local_linear_id();
        const int64_t th = it.get_group(0), t = th / H, hh = th % H;
        const bool isq = hh < Hq;
        const int64_t h = isq ? hh : hh - Hq;
        const float* xr = y + t * ys + (isq ? 0 : qd) + h * D;
        float* yr = isq ? qo + t * qd + h * D : ko + t * kd + h * D;
        const float* w = isq ? qw : kw;
        // (ns_mg_qk_norm_rope's arithmetic, a row at position p0 + its index or depth)
        float s = 0.0f;
        for (int64_t i = l; i < D; i += SG) s += xr[i] * xr[i];
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, s, sycl::plus<float>()) / (float) D + eps);
        const float pos = (float) (p0 + (dep ? (int64_t) dep[t] : t));
        const int64_t at = (h * cap + (p0 + t) % cap) * D;
        for (int64_t i = l; i < D / 2; i += SG) {
            const int64_t i0 = rope == 2 ? i : 2 * i, i1 = rope == 2 ? i + D / 2 : 2 * i + 1;
            const float a0 = xr[i0] * inv * w[i0], a1 = xr[i1] * inv * w[i1];
            float y0 = a0, y1 = a1;
            if (rope) {
                const float a = pos * sycl::pow(theta, -2.0f * (float) i / (float) D);
                const float c = sycl::cos(a), sn = sycl::sin(a);
                y0 = a0 * c - a1 * sn;
                y1 = a0 * sn + a1 * c;
            }
            yr[i0] = y0;
            yr[i1] = y1;
            if (!isq && kh) {
                kh[at + i0] = (half) y0;
                kh[at + i1] = (half) y1;
            }
        }
        if (!isq) {
            // the head's values: out beside the keys, and into the cache
            const float* vr = y + t * ys + qd + kd + h * D;
            for (int64_t i = l; i < D; i += SG) {
                const float v = vr[i];
                if (vo) vo[t * kd + h * D + i] = v;
                if (vh) vh[at + i] = (half) v;
            }
        }
    });
    return 0;
    NS_CATCH
}

int ns_mg_xq_s(ns_gpu* g, const float* a, int64_t as, const float* b, int64_t bs, int op, void* xq, int64_t n_in, int64_t ncols) {
    NS_TRY
    if (n_in % 32 != 0 || ncols > mgxq::MAXCOLS) return ns_fail("ns_mg_xq_s: n_in a multiple of 32, at most 32 columns");
    if (op != 0 && !b) return ns_fail("ns_mg_xq_s: op needs b");
    uint8_t* xb = (uint8_t*) xq;
    const size_t gbytes = mgxq::bytes(n_in), at_s = mgxq::scales(n_in), at_u = mgxq::sums(n_in), at_r = mgxq::rowq(n_in);
    const int64_t nbc = n_in / 32;
    const int64_t nb = ncols * (n_in / 32);
    // (ns_mg_xq's arithmetic: a sub-group of 32 a block, ggml's quantize_q8_1; column c's elements at c x as / c x bs)
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * 32), sycl::range<1>(32)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        auto sg = it.get_sub_group();
        const int64_t blk = it.get_group(0);
        const int i = (int) sg.get_local_linear_id();
        const int64_t c = blk / nbc, e = (blk % nbc) * 32 + i;
        float v = a[c * as + e];
        if (op == 1) v *= 1.0f / (1.0f + sycl::exp(-b[c * bs + e]));
        else if (op == 2) v = v / (1.0f + sycl::exp(-v)) * b[c * bs + e];
        const float amax = sycl::reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const int qi = (int) sycl::round(v * id);
        const int64_t cc = c % mgxq::XCOLS;
        uint8_t* gb = xb + (size_t) (c / mgxq::XCOLS) * gbytes;
        ((int8_t*) gb)[mgxq::at(cc, e)] = (int8_t) qi;
        ((int8_t*) (gb + at_r))[mgxq::at_a(cc, e)] = (int8_t) qi;
        const int qs = sycl::reduce_over_group(sg, qi, sycl::plus<int>());
        if (i == 0) {
            ((float*) (gb + at_s))[(blk % nbc) * 16 + cc] = (float) (half) d;
            ((float*) (gb + at_u))[(blk % nbc) * 16 + cc] = (float) (half) d * (float) qs;
        }
    });
    return 0;
    NS_CATCH
}

// ns_mg_post_rms_xq with each work-item's elements in registers (no second read of out, no read back of x): the same
// sums in the same order (a work-item's elements in turn, then the group's reduction), so the same bits. Every load
// (out, x and both weights) issued before the first reduction; the quantize from the registers too - block b's 32
// elements are sub-group b % 32's lanes' element b / 32 (element k of work-item t is t + 1024 k) - so no local memory and
// no barrier but the reductions' (round 4). C at most 8192
int ns_mg_post_rms_xq_r(ns_gpu* g, const float* out, const float* wp, float ep, float* x, const float* wn, float en, void* xq, int64_t rows, int64_t C) {
    NS_TRY
    constexpr int W = 1024, S = 32, PER = 8;
    if (C % 32 != 0 || C > (int64_t) W * PER || rows > mgxq::MAXCOLS) return ns_fail("ns_mg_post_rms_xq_r: C a multiple of 32 up to 8192, at most 32 rows");
    uint8_t* xb = (uint8_t*) xq;
    const size_t gbytes = mgxq::bytes(C), at_s = mgxq::scales(C), at_u = mgxq::sums(C), at_r = mgxq::rowq(C);
    g->q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) rows * W), sycl::range<1>(W)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(S)]] {
            auto sg = it.get_sub_group();
            const int64_t r = it.get_group(0);
            const int tid = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const float* orow = out + r * C;
            float* xr = x + r * C;
            float o[PER], xv[PER], wpv[PER], wnv[PER];
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int64_t i = tid + (int64_t) k * W;
                const bool in = i < C;
                o[k] = in ? orow[i] : 0.0f;
                xv[k] = in ? xr[i] : 0.0f;
                wpv[k] = in ? wp[i] : 0.0f;
                wnv[k] = in ? wn[i] : 0.0f;
            }
            float so = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k)
                if (tid + (int64_t) k * W < C) so += o[k] * o[k];
            const float inv_o = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), so, sycl::plus<float>()) / (float) C + ep);
            float sx = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int64_t i = tid + (int64_t) k * W;
                if (i < C) {
                    const float v = xv[k] + o[k] * inv_o * wpv[k];
                    xr[i] = v;
                    xv[k] = v;
                    sx += v * v;
                }
            }
            const float inv_x = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sx, sycl::plus<float>()) / (float) C + en);
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int64_t b = (int64_t) k * (W / S) + sgi;
                if (b * 32 >= C) break;
                const int64_t i = b * 32 + lane;
                const float v = xv[k] * inv_x * wnv[k];
                const float amax = sycl::reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
                const float d = amax / 127.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                const int qi = (int) sycl::round(v * id);
                const int64_t rc = r % mgxq::XCOLS;
                uint8_t* gb = xb + (size_t) (r / mgxq::XCOLS) * gbytes;
                ((int8_t*) gb)[mgxq::at(rc, i)] = (int8_t) qi;
                ((int8_t*) (gb + at_r))[mgxq::at_a(rc, i)] = (int8_t) qi;
                const int qs = sycl::reduce_over_group(sg, qi, sycl::plus<int>());
                if (lane == 0) {
                    ((float*) (gb + at_s))[b * 16 + rc] = (float) (half) d;
                    ((float*) (gb + at_u))[b * 16 + rc] = (float) (half) d * (float) qs;
                }
            }
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
