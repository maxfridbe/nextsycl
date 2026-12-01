// vis.cpp: the Voice Isolator's silo (vis.h) - its products in oneMKL's XMX compute modes.
#include "ns.h"
#include "ns_internal.hpp"
#include "vis.h"

#include <oneapi/mkl.hpp>
#include <sycl/sycl.hpp>

namespace {
using oneapi::mkl::blas::compute_mode;

bool mode_of(int mode, compute_mode* out) {
    switch (mode) {
        case 1: *out = compute_mode::float_to_bf16x3; return true;
        case 2: *out = compute_mode::float_to_bf16x2; return true;
        case 3: *out = compute_mode::float_to_tf32; return true;
        case 4: *out = compute_mode::float_to_bf16; return true;
        default: return false;
    }
}
}  // namespace

extern "C" {

int ns_vis_supported(int mode) {
    compute_mode m;
    return mode_of(mode, &m) ? 1 : 0;
}

int ns_vis_gemm(ns_gpu* g, int mode, int trans_b, int64_t M, int64_t N, int64_t K, const float* a, int64_t lda, int64_t sa, const float* b, int64_t ldb,
                int64_t sb, float* c, int64_t ldc, int64_t sc, float beta, int64_t batch) {
    NS_TRY
    compute_mode m;
    if (!mode_of(mode, &m)) return ns_fail("ns_vis_gemm: compute mode 1 to 4");
    if (M <= 0 || N <= 0 || batch <= 0) return 0;
    if (K <= 0) return ns_fail("ns_vis_gemm: K must be positive");
    using oneapi::mkl::transpose;
    const transpose tb = trans_b ? transpose::trans : transpose::nontrans;
    if (batch == 1)
        oneapi::mkl::blas::row_major::gemm(g->q, transpose::nontrans, tb, M, N, K, 1.0f, a, lda, b, ldb, beta, c, ldc, m);
    else
        oneapi::mkl::blas::row_major::gemm_batch(g->q, transpose::nontrans, tb, M, N, K, 1.0f, a, lda, sa, b, ldb, sb, beta, c, ldc, sc, batch, m);
    return 0;
    NS_CATCH
}

}  // extern "C"
