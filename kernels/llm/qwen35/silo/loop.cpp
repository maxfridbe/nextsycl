// loop.cpp: the qwen35 silo's kernels for the Looped Qwen3.8 adapter (silo.h: ns_q35_loop_*; llm/qwen35/src/looped.rs and
// docs/ports/looped-qwen38.md say what the adapter is). Its products are oneMKL's (ns_gemm, ranks 16 and 128) and its
// norms the shared ns_rms_norm; what is new is three row-wise float32 steps: the workspace entry's combine, the cross-pass
// mixer's update and LoopCD-Hidden. A work-group a row (its RMS over 5,120 values), the arithmetic in the reference's
// order (layers.py / loop_guards.py: float32 throughout).
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <sycl/sycl.hpp>
#include <cstdint>

namespace {
constexpr int WG = 256;
}  // namespace

extern "C" {

int ns_q35_loop_entry(ns_gpu* g, const float* a, const float* ns, const float* delta, const float* gs, const float* gm, float* out, int64_t rows,
                      int64_t C, float eps) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) rows * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int tid = (int) it.get_local_id(0);
        const float* ar = a + r * C;
        const float* nr = ns + r * C;
        float sa = 0.f, sn = 0.f;
        for (int64_t i = tid; i < C; i += WG) {
            sa += ar[i] * ar[i];
            sn += nr[i] * nr[i];
        }
        sa = sycl::reduce_over_group(it.get_group(), sa, sycl::plus<float>());
        sn = sycl::reduce_over_group(it.get_group(), sn, sycl::plus<float>());
        // rms_match(ns, anchor) = ns * (rms(anchor) / rms(ns)), each rms sqrt(mean + eps)
        const float k = sycl::sqrt(sa / (float) C + eps) / sycl::sqrt(sn / (float) C + eps);
        const float* dr = delta + r * C;
        float* orow = out + r * C;
        for (int64_t i = tid; i < C; i += WG) {
            const float af = ar[i];
            const float s_hat = nr[i] * k;
            orow[i] = af + gs[i] * (s_hat - af) + gm[i] * dr[i];
        }
    });
    return 0;
    NS_CATCH
}

int ns_q35_loop_mix(ns_gpu* g, float* x, const float* delta, const float* gv, const float* dk, int64_t rows, int64_t C) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::range<1>((size_t) (rows * C)), [=](sycl::id<1> id) {
        const int64_t i = id[0], c = i % C;
        const float xf = x[i];
        x[i] = xf + dk[c] * xf + gv[c] * delta[i];
    });
    return 0;
    NS_CATCH
}

int ns_q35_loop_cd(ns_gpu* g, float* m, const float* ref, float omega, int64_t rows, int64_t C, float eps) {
    NS_TRY
    if (rows <= 0) return 0;
    g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) rows * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
        const int64_t r = it.get_group(0);
        const int tid = (int) it.get_local_id(0);
        float* mr = m + r * C;
        const float* rr = ref + r * C;
        float sm = 0.f, sh = 0.f;
        for (int64_t i = tid; i < C; i += WG) {
            const float mf = mr[i];
            const float h = mf + omega * (mf - rr[i]);
            sm += mf * mf;
            sh += h * h;
        }
        sm = sycl::reduce_over_group(it.get_group(), sm, sycl::plus<float>());
        sh = sycl::reduce_over_group(it.get_group(), sh, sycl::plus<float>());
        // rms_match(h, m) = h * (rms(m) / rms(h))
        const float k = sycl::sqrt(sm / (float) C + eps) / sycl::sqrt(sh / (float) C + eps);
        for (int64_t i = tid; i < C; i += WG) {
            const float mf = mr[i];
            mr[i] = (mf + omega * (mf - rr[i])) * k;
        }
    });
    return 0;
    NS_CATCH
}

int ns_q35_loop_gemv(ns_gpu* g, int64_t T, int64_t N, int64_t K, const float* x, int64_t ldx, const float* w, float* y, int64_t ldy, int acc) {
    NS_TRY
    if (T <= 0 || N <= 0) return 0;
    if (K >= 32) {
        // a work-group an output: its lanes stride K, then one reduction - the group's size, so the order, fixed by K alone
        // (1,024 lanes from 4,096 values: the down LoRA's 16 outputs of 17,408 were 16 groups of 256, 25 us at 47 GB/s;
        // 32 lanes below 256: the mixer's 5,120 outputs of 128 were a lane each, 19 us)
        const size_t wg = K >= 4096 ? 1024 : K >= 256 ? 256 : 32;
        g->q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (T * N) * wg), sycl::range<1>(wg)), [=](sycl::nd_item<1> it) {
            const int64_t o = it.get_group(0), t = o / N, n = o % N;
            const int64_t tid = (int64_t) it.get_local_id(0);
            const float* xr = x + t * ldx;
            const float* wr = w + n * K;
            float s = 0.f;
            for (int64_t i = tid; i < K; i += (int64_t) wg) s += xr[i] * wr[i];
            s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
            if (tid == 0) y[t * ldy + n] = acc ? y[t * ldy + n] + s : s;
        });
    } else {
        g->q.parallel_for(sycl::range<1>((size_t) (T * N)), [=](sycl::id<1> id) {
            const int64_t t = id[0] / N, n = id[0] % N;
            const float* xr = x + t * ldx;
            const float* wr = w + n * K;
            float s = 0.f;
            for (int64_t i = 0; i < K; ++i) s += xr[i] * wr[i];
            y[t * ldy + n] = acc ? y[t * ldy + n] + s : s;
        });
    }
    return 0;
    NS_CATCH
}

}  // extern "C"
