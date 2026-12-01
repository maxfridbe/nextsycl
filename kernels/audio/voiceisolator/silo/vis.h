/* vis.h: the Voice Isolator's silo (dist/silo/libnextsycl-voiceisolator.so): its products on the XMX units. The engine's
 * own products (vi.h's ns_audio_vi_gemm) are oneMKL's float32 on the vector units - the reference's numbers; these take
 * the same float32 operands and let oneMKL split them for the matrix engines (its compute modes): bf16x3 (each value as
 * three bfloat16 parts: float32's accuracy to within its rounding noise), tf32, bf16x2 or bf16 (faster, coarser). The
 * engine takes them for its `precision` option other than fp32 (NS_VI_PRECISION). 0 or -1 (ns_last_error). */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when this silo runs products in compute mode `mode`: 1 bf16x3, 2 bf16x2, 3 tf32, 4 bf16 (the engine takes 2 and 4:
 * on the B70 bf16x3 ran no faster than float32 and tf32 changed no bit) */
int ns_vis_supported(int mode);

/* ns_audio_vi_gemm's product (same arguments, same layout) in compute mode `mode` */
int ns_vis_gemm(ns_gpu* g, int mode, int trans_b, int64_t M, int64_t N, int64_t K, const float* a, int64_t lda, int64_t sa, const float* b, int64_t ldb,
                int64_t sb, float* c, int64_t ldc, int64_t sc, float beta, int64_t batch);

#ifdef __cplusplus
}
#endif
