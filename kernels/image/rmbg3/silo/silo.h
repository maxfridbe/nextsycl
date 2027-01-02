/* silo.h: the RMBG-3.0 engine's silo (dist/silo/libnextsycl-rmbg3.so): the transformer's int8 products with what comes
 * before each made in one pass with the rotation and the quantization their inputs take, the text encoder's causal
 * attention, and the VAE's group norm - the engine (image/rmbg3/src/ffi.rs) uses them when the library is there and its own kernels (rm3.h) with the shared
 * diffusion ones otherwise. 16-bit buffers are IEEE half; every call is queued on the GPU's queue and returns 0, or -1
 * with the reason in ns_last_error(). */
#ifndef NS_IMAGE_RMBG3_SILO_H
#define NS_IMAGE_RMBG3_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Whether this GPU runs the passes below for rows of C values (1) or the engine must use its other kernels (0):
 * sub-groups of 16, C whole groups of 256, at most 4,096 */
int ns_image_rmbg3_silo_supported(ns_gpu* g, int64_t C);

/* The input of an int8 product (ComfyUI's int8_convrot, as nsd_int8_linear makes it): a row y times H (the normalized
 * regular Hadamard matrix, 256 values at a time), its largest magnitude / 127 in rs [M] float32, the row over that
 * rounded to int8 in q [M, K] packed. Each call below makes one from a different y.
 *
 * norm: y = rmsnorm(x [M, C] float32, eps) * w * (1 + s), s = s_in for the rows [r0, r1), s_out for the others (both
 * NULL: no modulation) */
int ns_image_rmbg3_silo_norm(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* w, float eps, const float* s_in, const float* s_out, int64_t r0,
                             int64_t r1, int8_t* q, float* rs);
/* residual: x += rmsnorm(o, eps_a) * wa * g (g_in for the rows [r0, r1), g_out for the others), then y as `norm`'s of the
 * new x with wb, eps_b, s (q NULL: x alone): ns_image_rm3_residual (rm3.h) with the next product's input made in the
 * same pass. o [M, C] half is a product made without its rows' scales; rs holds them on entry (the norm is blind to a
 * row's scale but for eps, so they never have to fit half), and the next input's on return */
int ns_image_rmbg3_silo_residual(ns_gpu* g, const void* o, float* x, int64_t M, int64_t C, const float* wa, float eps_a, const float* g_in, const float* g_out,
                                 int64_t r0, int64_t r1, const float* wb, float eps_b, const float* s_in, const float* s_out, int8_t* q, float* rs);
/* swiglu: y = silu(x[:, :C]) * x[:, C:] of x [M, 2C] half, C whole groups of 256, at most 16,384 (float32 up to the
 * rounding: no scale needed) */
int ns_image_rmbg3_silo_swiglu(ns_gpu* g, const void* x, int64_t M, int64_t C, int8_t* q, float* rs);
/* rows: y = x [M, K] half, K whole groups of 256, at most 4,096 */
int ns_image_rmbg3_silo_rows(ns_gpu* g, const void* x, int64_t M, int64_t K, int8_t* q, float* rs);

/* out [M, N] half = q . W^T * rs (a row; NULL: 1, for `residual`) * scale (a column): W int8 [N, K] */
int ns_image_rmbg3_silo_product(ns_gpu* g, const int8_t* q, const float* rs, int64_t M, int64_t K, const int8_t* w, int64_t N, const float* scale, void* out);

/* nsd_attention_causal for float32 heads of 128, the same result (float32 sums in another order): q, k and v rows `stride`
 * floats apart, Hq query heads over Hkv key / value heads, row i over the keys up to i; out [L, Hq * 128] */
int ns_image_rmbg3_silo_causal(ns_gpu* g, const float* q, const float* k, const float* v, int64_t L, int64_t Hq, int64_t Hkv, int64_t stride, float* out);

/* ns_image_rm3_group_norm (rm3.h), the same arguments and result, the picture read as a stream of 8-half vectors: C a
 * power of two from 8 to 2,048, a multiple of the groups. floats of scratch it needs: _gn_scratch */
int ns_image_rmbg3_silo_gn_supported(int64_t C, int64_t groups);
int64_t ns_image_rmbg3_silo_gn_scratch(int64_t groups);
int ns_image_rmbg3_silo_group_norm(ns_gpu* g, const void* x, int64_t px, int64_t C, int64_t groups, float eps, const float* gamma, const float* beta, int silu,
                                   void* out, float* scratch);

#ifdef __cplusplus
}
#endif
#endif
