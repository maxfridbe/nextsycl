/* mm3v.h: the minimaxm3 silo's vision-tower kernels (vision.cpp): the steps of the mmproj's ViT and projector that the
 * shared GEMMs, layer norm and add (../../glm5next/glm.h) do not cover. The engine reads pictures only with the silo
 * (llm/minimaxm3/src/vision.rs); float32 rows, all queued on the GPU's queue. */
#ifndef NS_MM3V_H
#define NS_MM3V_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Whether ns_mm3v_rope takes heads of D values with two turned sections of sec values from off (sec even, inside the head) */
int ns_mm3v_supported(int64_t D, int64_t off, int64_t sec);

/* n bfloat16 values turned into fp16 in place (the mmproj's matrices for the half GEMMs) */
int ns_mm3v_bf16_to_f16(ns_gpu* g, uint16_t* x, int64_t n);

/* y [rows][N] += b (b nullable), then act: 0 none, 1 GELU (erf form) */
int ns_mm3v_bias_act(ns_gpu* g, float* y, const float* b, int64_t rows, int64_t N, int act);

/* The tower's 3-D rotary positions on q and k (qkv: n rows of [q | k | v], H heads of D each): per head, the values
 * [off, off + sec) turned by the patch's row and [off + sec, off + 2 sec) by its column, NEOX halves (i with i + sec / 2);
 * cs [n][2][sec / 2] (cos, sin). q in place; k, turned, into kh [H][n][D] (its other values copied) */
int ns_mm3v_rope(ns_gpu* g, float* qkv, int64_t n, int64_t H, int64_t D, int64_t off, int64_t sec, const float* cs, float* kh);

/* ob [H][r][D] -> out [r][H * D] */
int ns_mm3v_heads(ns_gpu* g, const float* ob, int64_t H, int64_t r, int64_t D, float* out);

/* each of rows rows of n: softmax(x * scale) in place */
int ns_mm3v_softmax_rows(ns_gpu* g, float* x, int64_t rows, int64_t n, float scale);

#ifdef __cplusplus
}
#endif
#endif
