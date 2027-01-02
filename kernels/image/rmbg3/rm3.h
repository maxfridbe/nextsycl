/* rm3.h: the RMBG-3.0 engine's own kernels (kernels/image/rmbg3), beside the shared diffusion kernels (nsd.h). Bound by
 * its crate by name (image/rmbg3/src/ffi.rs). 16-bit buffers are IEEE half; every call is queued on the GPU's queue (the
 * caller syncs) and returns 0, or -1 with the reason in ns_last_error(). The transformer's passes began as the Z-Image
 * silo's (kernels/image/zimage/silo/norm.cpp: the same block), with two modulations in one launch: Fibo 2.0 gives the
 * rows being drawn the step's timestep and every other row timestep 0. The VAE's are Z-Image's (zi.cpp), copied. */
#ifndef NS_IMAGE_RM3_H
#define NS_IMAGE_RM3_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* out [M, C] half, rows `ld` halves apart = rmsnorm(x [M, C] float32, eps) * w (float32 [C], NULL: 1) * (1 + s) with
 * s = s_in for the rows [r0, r1), s_out for the others (float32 [C] each, both NULL: no modulation). C a multiple of 4, at
 * most 4,096. */
int ns_image_rm3_norm(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* w, float eps, const float* s_in, const float* s_out, int64_t r0,
                      int64_t r1, void* out, int64_t ld);
/* A block's residual step and the norm after it, in one pass over a row (x, o float32 [M, C]):
 *   x += rmsnorm(o, eps_a) * wa * g       g = g_in for the rows [r0, r1), g_out for the others
 *   out half = rmsnorm(x, eps_b) * wb * (1 + s)      s likewise (both NULL: no modulation); out NULL: x alone */
int ns_image_rm3_residual(ns_gpu* g, const float* o, float* x, int64_t M, int64_t C, const float* wa, float eps_a, const float* g_in, const float* g_out,
                          int64_t r0, int64_t r1, const float* wb, float eps_b, const float* s_in, const float* s_out, void* out);
/* The q and k heads of the packed q | k | v rows (half, a row `stride` halves, q at column 0, k at `kcol`): each head's RMS
 * norm (wq / wk float32 [D], eps) and the rotation of the pairs (j, D / 2 + j) by cs float32 [M, D] ((cos, sin) a pair), in
 * place, both in one launch. D = 128. */
int ns_image_rm3_qk_rope(ns_gpu* g, void* qkv, int64_t M, int64_t H, int64_t D, int64_t stride, int64_t kcol, const float* wq, const float* wk, float eps,
                         const float* cs);
/* out [M, C] half = silu(x[r, c]) * x[r, C + c] * s of x [M, 2C] half; C a multiple of 8 */
int ns_image_rm3_swiglu(ns_gpu* g, const void* x, int64_t M, int64_t C, float s, void* out);
/* out [M, C] float32 = layernorm(x [M, C] float32, no affine, eps) * (1 + scale[c]): the final layer's */
int ns_image_rm3_ln_mod(ns_gpu* g, const float* x, int64_t M, int64_t C, float eps, const float* scale, float* out);
/* The modulations of one block for T timesteps: out [T, 4, C] float32 = emb [T, E] . w^T + b (w [4C, E]), its second and
 * fourth quarters (the gates) through tanh */
int ns_image_rm3_mods(ns_gpu* g, const float* emb, int64_t T, int64_t E, const float* w, const float* b, int64_t C, float* out);
/* x float32 += a * y float32, n values: the sampler's step */
int ns_image_rm3_axpy(ns_gpu* g, float* x, const float* y, int64_t n, float a);
/* float32 <-> half, n values */
int ns_image_rm3_to_half(ns_gpu* g, const float* x, void* out, int64_t n);
int ns_image_rm3_to_float(ns_gpu* g, const void* x, float* out, int64_t n);

/* The VAE's (FLUX.2's, both ways), channels last. floats of scratch a group norm of `groups` needs */
int64_t ns_image_rm3_group_norm_scratch(int64_t groups);
/* out [px, C] half = group norm of x [px, C] half (`groups` groups over every pixel, eps, gamma / beta float32 [C]), SiLU
 * after it when `silu` */
int ns_image_rm3_group_norm(ns_gpu* g, const void* x, int64_t px, int64_t C, int64_t groups, float eps, const float* gamma, const float* beta, int silu,
                            void* out, float* scratch);
/* out [M, N] half = softmax(x * scale) a row of x [M, N] float32: the middle's attention */
int ns_image_rm3_softmax_rows(ns_gpu* g, const float* x, int64_t M, int64_t N, float scale, void* out);
/* out [2H, 2W, C] half = nearest 2x of x [H, W, C] half */
int ns_image_rm3_up2(ns_gpu* g, const void* x, int64_t H, int64_t W, int64_t C, void* out);
/* out [H + 1, W + 1, C] half = x [H, W, C] half with a row and a column of zeros after it: what the encoder's stride-2
 * convolutions read */
int ns_image_rm3_pad_br(ns_gpu* g, const void* x, int64_t H, int64_t W, int64_t C, void* out);

#ifdef __cplusplus
}
#endif
#endif
