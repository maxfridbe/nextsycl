/* silo.h: the Qwen-Image-Layered engine's silo (dist/silo/libnextsycl-qwenimagelayered.so): the denoiser's joint attention
 * in the SageAttention form with its own preparation passes, reading the engine's float32 q | k | v rows - the engine
 * (image/qwenimagelayered/src/silo.rs) uses it when the library is there and the shared diffusion kernels' (nsd_attention)
 * otherwise. Every call is queued on the GPU's queue and returns 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_IMAGE_QIL_SILO_H
#define NS_IMAGE_QIL_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Whether `sage` runs these sizes (1) or the engine must use the shared attention (0): D 128, S from 64 to what fits int32
 * indexing, and a kernel found: this silo's own (libnextsycl-qwenimagelayered-tla.so beside it, tla/sage.cpp; unless
 * NS_QIL_SAGE_TLA=0) or libnextsycl-flash.so's SageAttention entry (ARK's) */
int ns_image_qil_silo_sage_supported(ns_gpu* g, int64_t S, int64_t H, int64_t D);

/* SageAttention v1 over the packed q | k | v rows, as the shared nsd attention's Sage form computes it (q and k - k's mean
 * over the sequence to int8, one scale per head per 64 rows; v in half; the int8 kernel; the result in bfloat16) with the
 * passes around the kernel made to stream: k's column sums in parallel slices, q / k / v converted by one launch reading
 * 32-byte vectors, the result written back 16 bytes a work-item. qkv float32 [S, stride] with q at column 0, k at H * D, v at
 * 2 H * D (stride a multiple of 8); out bfloat16 [S, H * D]. */
int ns_image_qil_silo_sage(ns_gpu* g, const float* qkv, int64_t S, int64_t H, int64_t D, int64_t stride, void* out);

#ifdef __cplusplus
}
#endif
#endif
