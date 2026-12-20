/* ncv.h: the nemochonk silo's vision-tower kernels (vision.cpp): the steps of NemoChonk's Pixtral-style tower (30 blocks of
 * 2048, 16 heads of 128 with 2-D rotary positions, SwiGLU MLPs, RMS norms), its patch merger and adapter that the shared
 * half GEMMs, batch GEMMs, RMS norm and add (../../glm5next/glm.h) do not cover. The engine reads pictures only with
 * the silo (llm/nemochonk/src/vision.rs); float32 rows, all queued on the GPU's queue. */
#ifndef NS_NCV_H
#define NS_NCV_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ns_gpu ns_gpu;
/* n bfloat16 values turned into fp16 in place (the mmproj's matrices for the half GEMMs) */
int ns_ncv_bf16_to_f16(ns_gpu* g, uint16_t* x, int64_t n);
/* The tower's 2-D rotary positions on q and k (qkv: n rows of [q | k | v], H heads of D each): value pair i of a head
 * (2 i, 2 i + 1: Mistral's interleaved pairs) turned by the angle cs[r][i] (cos, sin), cs [n][D / 2][2]. q in place;
 * k, turned, into kh [H][n][D] */
int ns_ncv_rope(ns_gpu* g, float* qkv, int64_t n, int64_t H, int64_t D, const float* cs, float* kh);
/* ob [H][r][D] -> out [r][H * D] */
int ns_ncv_heads(ns_gpu* g, const float* ob, int64_t H, int64_t r, int64_t D, float* out);
/* each of rows rows of n: softmax(x * scale) in place */
int ns_ncv_softmax_rows(ns_gpu* g, float* x, int64_t rows, int64_t n, float scale);
/* out [rows][F] (half) = silu(gu[r][j]) * gu[r][F + j] / scale[r]: gu [rows][2 F] (the gate's outputs, then the up's);
 * scale[r] the least power of two that brings the row's largest value within 16384 (1 for most rows: the tower's last
 * blocks reach 1e5, past half's range) */
int ns_ncv_swiglu_f16(ns_gpu* g, const float* gu, int64_t rows, int64_t F, uint16_t* out, float* scale);
/* x [rows][D] += scale[r] * y[r] */
int ns_ncv_add_scaled(ns_gpu* g, float* x, const float* y, const float* scale, int64_t rows, int64_t D);
/* y = GELU(y), the tanh form (projector_gelu_tanh_approximate), n values in place */
int ns_ncv_gelu_tanh(ns_gpu* g, float* y, int64_t n);
/* The patch merger's input: x [gh * gw][D] (patches in reading order) -> out [(gh / m) * (gw / m)][D * m * m], unit u
 * (reading order of the m x m units) value c * m * m + ky * m + kx = x[patch (uy * m + ky, ux * m + kx)][c] (torch's
 * unfold: the channel outer, the place in the unit inner) */
int ns_ncv_merge(ns_gpu* g, const float* x, int64_t gh, int64_t gw, int64_t D, int64_t m, float* out);
#ifdef __cplusplus
}
#endif
#endif
