/* frs.h: FireRedTTS3's silo (dist/silo/libnextsycl-fireredtts3.so): a patch on the GPU as two recorded SYCL command
 * graphs (the flow head's ten guided evaluations; the patch encoder and one backbone step), the backbone's decode step
 * in fused kernels (an RMS norm read into the product before it, SwiGLU taken out of the gate / up product, q / k norm +
 * rotary positions + the cache's store + the attention in one kernel), everything that changes from patch to patch (the
 * backbone's position, the noise, the history) read from device memory so one recording serves every patch of every
 * request. Float32 activations, half weights, a half cache. 0 or -1 (ns_last_error). */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when this silo's kernels take these shapes: heads of 128, `group` query heads a key head (1, 2 or 4), products whose
 * K is a multiple of 256 */
int ns_frs_supported(int64_t head, int64_t group, int64_t k);

/* gemv flags */
#define NS_FRS_ACC 1    /* out += x . W^T (a residual) instead of out = */
#define NS_FRS_NORM 2   /* each x row RMS-normed with norm_w (eps) first (K <= 2,048) */
#define NS_FRS_SWIGLU 4 /* W is [gate; up] (N rows: N/2 each): out[m, n] = silu(gate_n . x) * (up_n . x), N/2 wide */

/* out[m] = x[m] . W^T (+ bias), m < M <= 8; W [N, K] half; out rows ldo apart */
int ns_frs_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
                const float* norm_w, float eps);

/* Floats of scratch ns_frs_attn needs for `splits` */
int64_t ns_frs_attn_scratch(int64_t Hq, int64_t splits);
/* The backbone's attention for its one row, whole: q / k of the qkv row RMS-normed per head and rotated (rotate-half,
 * 128 wide) at the position *pos (device), k and v stored (half) at that position of the cache [Hkv, T, 128], then the
 * H query heads over the cache's keys 0..*pos in parts of about 32 keys (at most `splits`, at most 24 used), merged by
 * the last part to finish (counters: Hkv zeroed ints, left zeroed); out [H x 128] */
int ns_frs_attn(ns_gpu* g, float* qkv, int64_t H, int64_t Hkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq,
                const int32_t* pos, void* kc, void* vc, int64_t T, int64_t splits, float* out, float* part, int32_t* counters);

/* *pos += n */
int ns_frs_pos_add(ns_gpu* g, int32_t* pos, int32_t n);

/* The flow head's start of a patch: xt [rows, C]: its last `keep` rows to its first, the other rows from noise [(rows - keep), C] */
int ns_frs_flow_in(ns_gpu* g, float* xt, const float* noise, int64_t rows, int64_t keep, int64_t C);
/* ring [rows, C]: rows 1.. moved to rows 0.. (the last row is the caller's to write) */
int ns_frs_ring_push(ns_gpu* g, float* ring, int64_t rows, int64_t C);

/* The flow head's kernels (frd.cpp): rows of 1,024, groups of 12 rows (a guided and an unguided evaluation: 2 groups), heads of 64 */
int ns_frs_dit_supported(int64_t c, int64_t rows, int64_t head);

#define NS_FRS_LN 1 /* ns_frs_norm_mod: a layer norm (no weight) instead of the RMS norm */

/* A block's step: (when y: x += y * gate[c], written back) then x [n, 1,024] RMS-normed by w [1,024] (a layer norm with
 * NS_FRS_LN), * (1 + scale[c]) + shift[c], written as half to out: [n, 1,024]; with `unfold` > 0 (the rows in a group) as
 * the input of a width-3 convolution as a product: out [n, 3 x 1,024], row r = [x[r - 1], x[r], x[r + 1]] of its group
 * (zeros beyond the group) */
int ns_frs_norm_mod(ns_gpu* g, float* x, const float* y, const float* gate, const float* w, const float* scale, const float* shift, float eps, int64_t n,
                    int64_t C, void* out, int64_t unfold, int flags);
/* Mish of x [n, C], written as half, unfolded as above (`unfold` rows a group) */
int ns_frs_mish_unfold(ns_gpu* g, const float* x, int64_t n, int64_t C, void* out, int64_t unfold);
/* out [M, N] = x [M, K] . W^T (+ bias[N]) (then GELU, tanh form), x and W [N, K] half on oneDNN's matrix engine, the result
 * written as half (out_half) or float32 straight from its accumulators */
int ns_frs_linear(ns_gpu* g, const void* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, void* out, int out_half, int gelu);
/* B groups of 12 rows of qkv [B x 12, 3 x 1,024] (16 heads of 64; q and k's feature pairs as halves): q and k rotated by
 * the row's position in its group (inv_freq [32]), full attention within the group, out [B x 12, 1,024] half */
int ns_frs_dit_attn(ns_gpu* g, const float* qkv, const float* inv_freq, int64_t B, void* out);

/* The CAM++ speaker encoder (frc.cpp), float32: 1 when `co` output channels are served (a multiple of 4) */
int ns_frs_cp_supported(int64_t co);
/* out [co, lo] = a convolution of x [ci, l] (w [ci][k][co]): stride, dilation, zero padding `pad` both ends; `pre` (null,
 * or [scale ci; shift ci]): the input is relu(x * scale + shift) first; bias [co] or null; `gate` (null, or [co, lo]):
 * out = gate / (1 + exp(-acc)); `relu` clamps the result */
int ns_frs_cp_conv1d(ns_gpu* g, const float* x, int64_t ci, int64_t l, const float* w, int64_t co, int64_t k, int64_t stride, int64_t dil, int64_t pad,
                     const float* pre, const float* bias, const float* gate, int relu, float* out);
/* out [co, fo, t] = a (kf x kt) convolution of x [ci, f, t] (w [ci][kf][kt][co]), padding (kf - 1) / 2, the stride over
 * the frequency; bias [co] or null; `res` (null, or [co, fo, t]) added before the optional ReLU */
int ns_frs_cp_conv2d(ns_gpu* g, const float* x, int64_t ci, int64_t f, int64_t t, const float* w, int64_t co, int64_t kf, int64_t kt, int64_t stride,
                     const float* bias, const float* res, int relu, float* out);
/* out [c, l]: each channel's mean over time plus the mean of each `seg`-frame segment of m [c, l], repeated over the segment */
int ns_frs_cp_ctx(ns_gpu* g, const float* m, int64_t c, int64_t l, int64_t seg, float* out);
/* out [2 c]: each channel of relu(x [c, l] * scale + shift) (pre = [scale c; shift c]): its mean, then its unbiased standard deviation */
int ns_frs_cp_stats(ns_gpu* g, const float* x, int64_t c, int64_t l, const float* pre, float* out);

/* A SYCL command graph of the queue's work between begin and end (recorded, not run), replayed by launch */
int ns_frs_graph_begin(ns_gpu* g, void** graph);
int ns_frs_graph_end(ns_gpu* g, void* graph, void** exec);
int ns_frs_graph_launch(ns_gpu* g, void* exec);
void ns_frs_graph_free(void* exec);

#ifdef __cplusplus
}
#endif
