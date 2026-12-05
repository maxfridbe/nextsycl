// loop.cpp: the Looped DeepSeek-V4.1-Flash adapter's row-wise steps (sliderforthewin/Looped-DeepSeek-V4.1-Flash, MIT;
// llm/deepseek41/src/looped.rs): the rank-r LoRA products (x . A then . B, float32, each output summed in one fixed order
// whatever the rows - a verify pass equals one-row passes), the workspace entry between passes and LoopCD-Hidden.
// The math is the vLLM plugin's math_ops.py (entry_apply, loop_cd, lora_delta) in float32.
#include "ns.h"
#include "ns_internal.hpp"
#include "ds41.h"

#include <sycl/sycl.hpp>

namespace {

constexpr int WG = 256;

// the sum of v over the work-group (every item gets it); red holds WG / 16 floats
inline float wg_sum(sycl::nd_item<1> it, float v, float* red) {
    const auto sg = it.get_sub_group();
    v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
    const int sgi = sg.get_group_id()[0], nsg = sg.get_group_range()[0];
    if (sg.get_local_id()[0] == 0) red[sgi] = v;
    sycl::group_barrier(it.get_group());
    float s = 0.f;
    for (int i = 0; i < nsg; ++i) s += red[i];
    sycl::group_barrier(it.get_group());
    return s;
}

}  // namespace

extern "C" {

int ns_ds41_lr_down(ns_gpu* g, const float* x, int64_t ldx, const float* at, float* mid, int64_t T, int64_t in, int64_t r) {
    NS_TRY
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(WG / 16), h);
        h.parallel_for(sycl::nd_range<1>(T * r * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t grp = it.get_group(0), t = grp / r, j = grp % r;
            const int lid = it.get_local_id(0);
            const float* xr = x + t * ldx;
            const float* ar = at + j * in;
            float s = 0.f;
            for (int64_t k = lid; k < in; k += WG) s += xr[k] * ar[k];
            s = wg_sum(it, s, &red[0]);
            if (lid == 0) mid[t * r + j] = s;
        });
    });
    return 0;
    NS_CATCH
}

int ns_ds41_lr_up(ns_gpu* g, const float* mid, const float* b, float* y, int64_t ldy, int64_t T, int64_t r, int64_t out, float scale, int acc) {
    NS_TRY
    g->q.parallel_for(sycl::range<2>(T, out), [=](sycl::id<2> id) {
        const int64_t t = id[0], o = id[1];
        float s = 0.f;
        for (int64_t j = 0; j < r; ++j) s += mid[t * r + j] * b[j * out + o];
        s *= scale;
        y[t * ldy + o] = acc ? y[t * ldy + o] + s : s;
    });
    return 0;
    NS_CATCH
}

int ns_ds41_loop_pair(ns_gpu* g, const float* anchor, const float* s, float* pair, float* fac, int64_t rows, int64_t D) {
    NS_TRY
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(WG / 16), h);
        h.parallel_for(sycl::nd_range<1>(rows * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t row = it.get_group(0);
            const int lid = it.get_local_id(0);
            const float* a = anchor + row * D;
            const float* sr = s + row * D;
            float sa = 0.f, ss = 0.f;
            for (int64_t k = lid; k < D; k += WG) {
                sa += a[k] * a[k];
                ss += sr[k] * sr[k];
            }
            sa = wg_sum(it, sa, &red[0]);
            ss = wg_sum(it, ss, &red[0]);
            const float eps = 1e-6f;
            const float rms_a = sycl::sqrt(sa / (float) D + eps), rms_s = sycl::sqrt(ss / (float) D + eps);
            float* pr = pair + row * 2 * D;
            float sn = 0.f;
            for (int64_t k = lid; k < D; k += WG) {
                const float ns = sr[k] / rms_s;
                pr[k] = ns;
                pr[D + k] = a[k] / rms_a;
                sn += ns * ns;
            }
            sn = wg_sum(it, sn, &red[0]);
            if (lid == 0) {
                fac[row] = rms_a / sycl::sqrt(sn / (float) D + eps);
                fac[rows + row] = rms_a;
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_ds41_loop_combine(ns_gpu* g, const float* anchor, const float* pair, const float* fac, const float* delta, const float* tgs, const float* gm,
                         float* out, int64_t rows, int64_t D, int64_t hc, int rms_match) {
    NS_TRY
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(WG / 16), h);
        h.parallel_for(sycl::nd_range<1>(rows * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t row = it.get_group(0), st = row % hc;
            const int lid = it.get_local_id(0);
            const float* a = anchor + row * D;
            const float* ns = pair + row * 2 * D;
            const float* dl = delta + row * D;
            float dscale = 1.f;
            if (rms_match) {
                float sd = 0.f;
                for (int64_t k = lid; k < D; k += WG) sd += dl[k] * dl[k];
                sd = wg_sum(it, sd, &red[0]);
                dscale = fac[rows + row] / sycl::sqrt(sd / (float) D + 1e-6f);
            }
            const float f = fac[row];
            for (int64_t k = lid; k < D; k += WG) {
                const float af = a[k];
                const float s_hat = ns[k] * f;
                out[row * D + k] = af + tgs[st * D + k] * (s_hat - af) + gm[st * D + k] * (dl[k] * dscale);
            }
        });
    });
    return 0;
    NS_CATCH
}

int ns_ds41_loop_cd(ns_gpu* g, const float* m, const float* r, float* out, int64_t rows, int64_t D, float omega) {
    NS_TRY
    g->q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(WG / 16), h);
        h.parallel_for(sycl::nd_range<1>(rows * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t row = it.get_group(0);
            const int lid = it.get_local_id(0);
            const float* mr = m + row * D;
            const float* rr = r + row * D;
            float sm = 0.f, sp = 0.f;
            for (int64_t k = lid; k < D; k += WG) {
                const float p = mr[k] + omega * (mr[k] - rr[k]);
                sm += mr[k] * mr[k];
                sp += p * p;
            }
            sm = wg_sum(it, sm, &red[0]);
            sp = wg_sum(it, sp, &red[0]);
            const float k_ = sycl::sqrt(sm / (float) D + 1e-6f) / sycl::sqrt(sp / (float) D + 1e-6f);
            for (int64_t k = lid; k < D; k += WG) out[row * D + k] = (mr[k] + omega * (mr[k] - rr[k])) * k_;
        });
    });
    return 0;
    NS_CATCH
}

}  // extern "C"
