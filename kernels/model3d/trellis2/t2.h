/* t2.h: the TRELLIS.2 engine's kernels (model3d/trellis2, Pixal3D too) - its own C ABI, bound by its crate by name
 * (model3d/trellis2/src/ffi.rs). Buffers are device memory of g; dt 0 = float32, 1 = half. Every call is queued on g's
 * queue (the caller syncs); 0, or -1 and ns_last_error(). */
#ifndef NS_MODEL3D_TRELLIS2_H
#define NS_MODEL3D_TRELLIS2_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* out [M, N] float32 = x [M, K] . w^T + bias, x and w [N, K] half, bias float32 [N] or NULL: accumulated and written
 * in float32 (oneDNN) - the products that feed a float32 residual stream */
int ns_model3d_trellis2_linear_f32(ns_gpu* g, const void* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out);
/* Layer norm of each row of x [M, C] (x_dt), affine (weight, bias float32 [C]) when given, then * (1 + scale) + shift
 * (float32 [C]) when given; out [M, C] in out_dt (it may be x when the types match: a row is read whole first) */
int ns_model3d_trellis2_ln_mod(ns_gpu* g, const void* x, int x_dt, int64_t M, int64_t C, float eps, const float* weight, const float* bias,
                               const float* scale, const float* shift, void* out, int out_dt);
/* TRELLIS's MultiHeadRMSNorm then its rotary embedding, in place on half rows: each of H heads of D features of row m
 * (rows `stride` values apart) -> x / max(|x|, 1e-12) * sqrt(D) * gamma[h, :]; then with cs (float32 [M, D/2, 2]:
 * cos, sin) feature pairs (2i, 2i + 1) rotated as complex numbers by angle i (cs NULL: the norm alone) */
int ns_model3d_trellis2_qk_norm_rope(ns_gpu* g, void* x, int64_t M, int64_t H, int64_t D, int64_t stride, const float* gamma, const float* cs);
/* x [M, C] float32 += h [M, C] (h_dt) * gate (float32 [C]; NULL: a plain add) */
int ns_model3d_trellis2_gate_add(ns_gpu* g, float* x, int64_t M, int64_t C, const void* h, int h_dt, const float* gate);
/* x [M, C] float32 += row [C] (float32) on every row */
int ns_model3d_trellis2_add_row(ns_gpu* g, float* x, int64_t M, int64_t C, const float* row);
/* dst = src over n values, converting between float32 and half */
int ns_model3d_trellis2_convert(ns_gpu* g, const void* src, int src_dt, int64_t n, void* dst, int dst_dt);
/* x = silu(x) in place over n values */
int ns_model3d_trellis2_silu(ns_gpu* g, void* x, int dt, int64_t n);
/* x += y over n values (x_dt, y_dt) */
int ns_model3d_trellis2_add(ns_gpu* g, void* x, int x_dt, const void* y, int y_dt, int64_t n);
/* The submanifold convolution's gather: rows [row0, row0 + rows) of out [rows, 27 C] (half) = for each tap t the
 * feature row nmap[r, t] of feats [*, C] (half), zero where nmap is -1 */
int ns_model3d_trellis2_gather27(ns_gpu* g, const void* feats, int64_t C, const int32_t* nmap, int64_t row0, int64_t rows, void* out);
/* out [n, C] = src[idx[j]] row by row (dt both) */
int ns_model3d_trellis2_gather_rows(ns_gpu* g, const void* src, int dt, int64_t C, const int32_t* idx, int64_t n, void* out);
/* The channel-to-space skip connection of a subdividing block: x [*, Cin] float32 repeated r times a channel and seen
 * as 8 children of Cout: out[j, c] = x[parent[j], (sub[j] Cout + c) / r], out float32 [n, Cout] */
int ns_model3d_trellis2_c2s_skip(ns_gpu* g, const float* x, int64_t Cin, const int32_t* parent, const int32_t* sub, int64_t n, int64_t Cout,
                                 int64_t r, float* out);
/* 3-D pixel shuffle, channels-last half: x [D, D, D, 8 C] -> out [2D, 2D, 2D, C], input channel c 8 + s1 4 + s2 2 + s3
 * to output voxel (2 i + s1, 2 j + s2, 2 k + s3) */
int ns_model3d_trellis2_pixel_shuffle3d(ns_gpu* g, const void* x, int64_t D, int64_t C, void* out);
/* Bilinear samples of a feature map (Pixal3D's projection): feat [Hf, Wf, C] float32, uv [n, 2] float32 in
 * grid_sample's normalized [-1, 1] (x, y), align_corners=False, padding_mode border (clipped to the map); out [n, C] float32, rows `stride` apart */
int ns_model3d_trellis2_grid_sample2d(ns_gpu* g, const float* feat, int64_t Hf, int64_t Wf, int64_t C, const float* uv, int64_t n, float* out,
                                      int64_t stride);

/* NAF, Pixal3D's image-guided feature upsampler (naf.cpp), all float32, maps channels-last:
 * im2col3: rows [row0, row0 + rows) of the pixels of x [H, W, C] as 3 x 3 patches, padding 0 reflect / 1 replicate, out
 *   [rows, 9 C] in a convolution weight's (c, ky, kx) order (NAF's and MoGe-2's convolutions);
 * gn_partial: for each of G channel groups and B blocks of the N pixels of x [N, C], the sum and the sum of squares of
 *   the block's values in the group: partial [G, B, 2];
 * gn_silu: out = silu((x - mean[g]) rstd[g] gamma[c] + beta[c]) over x [N, C] (out may be x);
 * concat_pool: out [H / f, W / f, Ca + Cb] = the f x f means of [a | b] (a [H, W, Ca], b [H, W, Cb]);
 * rope: in place on x [H, W, heads D]: each head's features d < D/4 turned by its pixel's row centre in [-1, 1], D/4 <=
 *   d < D/2 by its column's, angle 2 pi centre / periods[d mod D/4], each paired with feature d + D/2 (DINOv3's axial
 *   rotary embedding);
 * sample: NAF's upsampled map at n grid_sample points (uv [n, 2] in [-1, 1], align_corners=False, border) without the
 *   map: each bilinear corner pixel of the O x O map attends (softmax of q.k scale) to the ks x ks cells of the h x w
 *   grid of NATTEN's window around its cell (dilation O / h), q [O, O, heads dq], k [h, w, heads dq], values v
 *   [h, w, heads dv]; out [n, heads dv], rows `stride` apart. */
int ns_model3d_trellis2_im2col3(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, int64_t row0, int64_t rows, int pad, float* out);
int ns_model3d_trellis2_naf_gn_partial(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t G, int64_t B, float* partial);
int ns_model3d_trellis2_naf_gn_silu(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t G, const float* mean, const float* rstd,
                                    const float* gamma, const float* beta, float* out);
int ns_model3d_trellis2_naf_concat_pool(ns_gpu* g, const float* a, int64_t Ca, const float* b, int64_t Cb, int64_t H, int64_t W, int64_t f,
                                        float* out);
int ns_model3d_trellis2_naf_rope(ns_gpu* g, float* x, int64_t H, int64_t W, int64_t heads, int64_t D, const float* periods);
/* MoGe-2's: relu in place over n values; space2: a 2 x 2 transposed convolution's product x [H, W, 2, 2, C] (rows (a, b, c))
 * to out [2H, 2W, C] (pixel (2i + a, 2j + b)); up2: out [2H, 2W, C] = x [H, W, C] upsampled 2x, bilinear, align_corners=False */
int ns_model3d_trellis2_relu(ns_gpu* g, float* x, int64_t n);
int ns_model3d_trellis2_space2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, float* out);
int ns_model3d_trellis2_up2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, float* out);
int ns_model3d_trellis2_naf_sample(ns_gpu* g, const float* q, int64_t O, const float* k, const float* v, int64_t h, int64_t w, int64_t heads,
                                   int64_t dq, int64_t dv, int64_t ks, float scale, const float* uv, int64_t n, float* out, int64_t stride);

#ifdef __cplusplus
}
#endif
#endif
