// act.cpp: the museglimmernvfp4 silo's activations: rows made straight into the form the products take (mgn.h: half tiles, int8 tiles
// with a scale every 256 inputs, half rows), joined with what makes them - the RMS norms and the residual before them, the
// attention's gate, SwiGLU. A sub-group of 32 holds 256 consecutive elements of a row (8 a lane) in registers throughout.
#include "mgn.hpp"

namespace mgn {
constexpr int SG = 32, PER = BLK / SG;

// a sub-group's 256 values v (element SG e + lane of the row's block b) into row r of the form
template <int FORM>
struct Sink {
    void* xa;
    int64_t cols, t, sc_at;
    inline void put(sycl::sub_group sg, int lane, int64_t r, int64_t b, const float* v) const {
        if constexpr (FORM == MGN_INT8) {
            float m = 0.0f;
#pragma unroll
            for (int e = 0; e < PER; ++e) m = sycl::fmax(m, sycl::fabs(v[e]));
            m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
            const float up = m > 0.0f ? 127.0f / m : 0.0f;
            int8_t* o = static_cast<int8_t*>(xa) + i8_at(cols, r, b * BLK + lane);
#pragma unroll
            for (int e = 0; e < PER; ++e) o[e * 256] = (int8_t) (int) sycl::rint(v[e] * up);
            if (lane == 0) reinterpret_cast<float*>(static_cast<uint8_t*>(xa) + sc_at)[(r / 8 * (cols / BLK) + b) * 8 + r % 8] = m * (1.0f / 127.0f);
        } else {
            half* o = static_cast<half*>(xa);
#pragma unroll
            for (int e = 0; e < PER; ++e) {
                const int64_t c = b * BLK + e * SG + lane;
                o[FORM == MGN_TILES ? tile_at(t, cols, r, c) : r * cols + c] = (half) v[e];
            }
        }
    }
};

template <int FORM>
void x_launch(sycl::queue& q, const float* a, int64_t as, const float* b, int64_t bs, int op, void* xa, int64_t cols, int64_t t) {
    const int64_t nb = cols / BLK;
    const Sink<FORM> out{xa, cols, t, (int64_t) ns_mgn_x_scales_at(cols, t)};
    q.parallel_for(sycl::nd_range<1>((size_t) (t * nb * SG), SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t i = (int64_t) it.get_group(0), r = i / nb, bl = i % nb;
        float v[PER];
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            const int64_t c = bl * BLK + e * SG + lane;
            float x = a[r * as + c];
            if (op == 1) x *= 1.0f / (1.0f + sycl::exp(-b[r * bs + c]));
            else if (op == 2) x = x / (1.0f + sycl::exp(-x)) * b[r * bs + c];
            v[e] = x;
        }
        out.put(sg, lane, r, bl, v);
    });
}

// a work-group a row, a sub-group a block of it
template <int FORM>
void norm_launch(sycl::queue& q, const float* out, const float* wp, float ep, float* x, const float* wn, float en, void* xa, int64_t t, int64_t C) {
    const int64_t nb = C / BLK;
    const Sink<FORM> dst{xa, C, t, (int64_t) ns_mgn_x_scales_at(C, t)};
    q.parallel_for(sycl::nd_range<1>((size_t) (t * nb * SG), (size_t) (nb * SG)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        auto sg = it.get_sub_group();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t r = (int64_t) it.get_group(0), b = (int64_t) sg.get_group_linear_id();
        float* xr = x + r * C + b * BLK + lane;
        const float* wnr = wn + b * BLK + lane;
        float xv[PER], w2[PER];
        if (out) {
            const float* orow = out + r * C + b * BLK + lane;
            const float* wpr = wp + b * BLK + lane;
            float o[PER], w1[PER], s = 0.0f;
#pragma unroll
            for (int e = 0; e < PER; ++e) {
                o[e] = orow[e * SG];
                xv[e] = xr[e * SG];
                w1[e] = wpr[e * SG];
                w2[e] = wnr[e * SG];
            }
#pragma unroll
            for (int e = 0; e < PER; ++e) s += o[e] * o[e];
            const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C + ep);
#pragma unroll
            for (int e = 0; e < PER; ++e) {
                xv[e] += o[e] * inv * w1[e];
                xr[e * SG] = xv[e];
            }
        } else {
#pragma unroll
            for (int e = 0; e < PER; ++e) {
                xv[e] = xr[e * SG];
                w2[e] = wnr[e * SG];
            }
        }
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < PER; ++e) s += xv[e] * xv[e];
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) C + en);
#pragma unroll
        for (int e = 0; e < PER; ++e) xv[e] = xv[e] * inv * w2[e];
        dst.put(sg, lane, r, b, xv);
    });
}

int norm_any(ns_gpu* g, int form, const float* out, const float* wp, float ep, float* x, const float* wn, float en, void* xa, int64_t t, int64_t C) {
    if (t < 1 || C % BLK != 0 || C > 8192 || (form == MGN_TILES && t > MGN_FEW)) return ns_fail("ns_mgn_(post_)rms_x: rows of a multiple of 256 up to 8192");
    switch (form) {
        case MGN_TILES: norm_launch<MGN_TILES>(g->q, out, wp, ep, x, wn, en, xa, t, C); return 0;
        case MGN_INT8: norm_launch<MGN_INT8>(g->q, out, wp, ep, x, wn, en, xa, t, C); return 0;
        case MGN_HALF: norm_launch<MGN_HALF>(g->q, out, wp, ep, x, wn, en, xa, t, C); return 0;
        default: return ns_fail("ns_mgn_(post_)rms_x: a form it does not have");
    }
}
}  // namespace mgn

extern "C" {

size_t ns_mgn_x_scales_at(int64_t cols, int64_t t) { return (size_t) ((t + 7) / 8 * 8 * cols); }

size_t ns_mgn_x_bytes(int form, int64_t cols, int64_t t) {
    const size_t rows = (size_t) (t > 8 ? (t + 7) / 8 * 8 : mgn::tile_rows(t));
    switch (form) {
        case MGN_TILES: return rows * (size_t) cols * 2;
        case MGN_INT8: return ns_mgn_x_scales_at(cols, t) + (size_t) ((t + 7) / 8 * 8 * (cols / MGN_BLOCK)) * 4;
        default: return (size_t) (t * cols) * 2;
    }
}

int ns_mgn_x(ns_gpu* g, int form, const float* a, int64_t as, const float* b, int64_t bs, int op, void* xa, int64_t cols, int64_t t) {
    NS_TRY
    using namespace mgn;
    if (t < 1 || cols % BLK != 0 || (op != 0 && !b) || (form == MGN_TILES && t > MGN_FEW)) return ns_fail("ns_mgn_x: rows of a multiple of 256");
    switch (form) {
        case MGN_TILES: x_launch<MGN_TILES>(g->q, a, as, b, bs, op, xa, cols, t); return 0;
        case MGN_INT8: x_launch<MGN_INT8>(g->q, a, as, b, bs, op, xa, cols, t); return 0;
        case MGN_HALF: x_launch<MGN_HALF>(g->q, a, as, b, bs, op, xa, cols, t); return 0;
        default: return ns_fail("ns_mgn_x: a form it does not have");
    }
    NS_CATCH
}

int ns_mgn_rms_x(ns_gpu* g, int form, const float* x, const float* w, float eps, void* xa, int64_t t, int64_t C) {
    NS_TRY
    return mgn::norm_any(g, form, nullptr, nullptr, 0.0f, const_cast<float*>(x), w, eps, xa, t, C);
    NS_CATCH
}

int ns_mgn_post_rms_x(ns_gpu* g, int form, const float* out, const float* wp, float ep, float* x, const float* wn, float en, void* xa, int64_t t, int64_t C) {
    NS_TRY
    return mgn::norm_any(g, form, out, wp, ep, x, wn, en, xa, t, C);
    NS_CATCH
}

}  // extern "C"
