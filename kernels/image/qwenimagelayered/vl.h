/* vl.h: the Qwen-Image-Layered engine's captioner kernels (image/qwenimagelayered/src/vl*.rs: Qwen2.5-VL writing the caption) -
 * its own C ABI beside qil.h, bound by its crate by name (image/qwenimagelayered/src/vlffi.rs). The window attention, the row
 * copies, the gather and the one-row attention are copies of olmOCR-2's (kernels/image/olmocr2/olm.cpp: the same Qwen2.5-VL),
 * renamed so neither engine's tuning touches the other; the bf16 product for one row is new. Every buffer is device memory of
 * g; the work is queued on g's queue (the caller syncs). Each returns 0, or -1 and ns_last_error(). */
#ifndef NS_IMAGE_QIL_VL_H
#define NS_IMAGE_QIL_VL_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* y [n] = W x (+ bias) for one row: W bf16 [n][k] as stored (k a multiple of 128), x float32 [k], bias float32 [n] or NULL.
 * A sub-group of 16 a row, 8 bf16 (16 bytes) a lane a step, float32 sums */
int ns_image_qil_vl_bf16_gemv(ns_gpu* g, const void* w, const float* x, int64_t n, int64_t k, const float* bias, float* y);
/* float32 -> bf16 (round to nearest even), n values */
int ns_image_qil_vl_to_bf16(ns_gpu* g, const float* x, void* out, int64_t n);
/* dst [rows][..] (row stride ds) = src [rows][..] (row stride ss), cols values a row */
int ns_image_qil_vl_copy_rows(ns_gpu* g, const float* src, int64_t ss, float* dst, int64_t ds, int64_t rows, int64_t cols);
/* out [n][C] = src[idx[i]] */
int ns_image_qil_vl_gather(ns_gpu* g, const float* src, int64_t C, const int32_t* idx, int64_t n, float* out);
/* Attention within segments: token i (of N, rows `stride` apart in q / k / v) attends to the tokens [lo[i], hi[i]);
 * H heads of D (D a multiple of 16, at most 256); out [N][H * D] */
int ns_image_qil_vl_seg_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t stride, int64_t N, int64_t H, int64_t D,
                             const int32_t* lo, const int32_t* hi, float* out);
/* One query row over n cached rows (flash decoding, chunks of 256 keys): q [Hq][D], k / v [n][Hkv * D] (row stride kvs);
 * out [Hq][D]; scratch of ns_image_qil_vl_attn1_scratch(n, Hq, D) floats */
int64_t ns_image_qil_vl_attn1_scratch(int64_t n, int64_t Hq, int64_t D);
int ns_image_qil_vl_attn1(ns_gpu* g, const float* q, const float* k, const float* v, int64_t n, int64_t kvs, int64_t Hq, int64_t Hkv,
                          int64_t D, float* scratch, float* out);

#ifdef __cplusplus
}
#endif
#endif
