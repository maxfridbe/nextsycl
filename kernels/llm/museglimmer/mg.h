/* mg.h: the museglimmer engine's own kernels (Muse Glimmer 30B: llama.cpp's src/models/muse-glimmer.cpp) - what it
 * has that the shared ones do not: the q / k norms with rotary positions on the sliding-window layers only (llama.cpp's
 * NORM rotation: adjacent pairs), the key / value caches as rings (a sliding-window layer keeps its window and a
 * pass's rows), the causal attention over a window of them, and the attention's sigmoid output gate. */
#ifndef NS_MG_H
#define NS_MG_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Each of T x H rows of x (row t, head h at x[t * xs + h * D]) RMS-normed with w [D], then rotated at position p0 + t
 * into y (same layout, ys apart): rope 0 none, 1 llama.cpp's NORM (pairs 2i, 2i + 1 at angle pos theta^(-2i / D)), 2 its
 * NEOX (pairs i, i + D / 2 at the same angles: the DFlash drafter's) */
int ns_mg_qk_norm_rope(ns_gpu* g, const float* x, int64_t xs, float* y, int64_t ys, int64_t T, int64_t H, int64_t D, const float* w, float eps,
                       int rope, float theta, int64_t p0);
/* Rows k, v [T, Hkv x D] (float32) at positions p0.. into the half caches [Hkv][cap][D], slot pos % cap */
int ns_mg_kv_store(ns_gpu* g, const float* k, const float* v, int64_t T, int64_t Hkv, int64_t D, int64_t cap, int64_t p0, void* kc, void* vc);
/* Floats of scratch ns_mg_attn needs (0: none) */
int64_t ns_mg_attn_scratch(int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, int64_t win, int causal);
/* Attention of rows q [T, Hq x D] at positions p0.. against the ring caches (cap slots; row p sees positions
 * max(0, p - win + 1) ..= p - causal - or ..= p0 + T - 1, the whole block - not causal: the DFlash drafter's noise block;
 * win <= 0: from 0), softmax(q k^T / sqrt(D)) v: out [T, Hq x D]. D 128, Hq / Hkv a multiple of 4 */
int ns_mg_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
               int64_t win, int causal, float* out, float* scratch);
/* src [T, n] into columns col0 .. col0 + n of dst [T, ld] */
int ns_mg_put_cols(ns_gpu* g, const float* src, float* dst, int64_t T, int64_t n, int64_t ld, int64_t col0);
/* Columns col0 .. col0 + n of src [T, ld] into dst [T, n] */
int ns_mg_get_cols(ns_gpu* g, const float* src, float* dst, int64_t T, int64_t n, int64_t ld, int64_t col0);
/* Each row's draw, on the GPU: the host sampler's distribution (nextsycl-llm sampling.rs: softmax(x / temp) over the
 * 256 likeliest - a higher value first, then a lower index - cut to the smallest prefix holding top_p, renormalized)
 * drawn with one uniform a position (row t at position pos0 + t) from seed: x [T, n] -> out [T] */
int ns_mg_sample(ns_gpu* g, const float* x, int32_t* out, int64_t T, int64_t n, float temp, float top_p, unsigned long long seed, int64_t pos0);
/* Each row's largest: x [T, n] -> out [T] (the first of equals) */
int ns_mg_argmax(ns_gpu* g, const float* x, int32_t* out, int64_t T, int64_t n);
/* The post norm into the residual: res [rows, C] += x / rms(x) * w */
int ns_mg_rms_add(ns_gpu* g, const float* x, const float* w, float* res, int64_t rows, int64_t C, float eps);
/* The logits' output multiplier and soft cap in place: x = cap tanh(x scale / cap) (cap <= 0: x scale) */
int ns_mg_softcap(ns_gpu* g, float* x, int64_t n, float scale, float cap);
/* x [n] *= sigmoid(gate [n]) */
int ns_mg_gate_mul(ns_gpu* g, float* x, const float* gate, int64_t n);
/* DFlash2's local convolution over a draft block's rows (llama.cpp's build_dflash2_conv): y [T, C] at row i, channel c =
 * sum over taps t < min(K, T) of (base[c + C (t + K side)] + dyn[i][grp + (C / G) (t + K side)]) x[i - t][c] (rows before
 * the block read as 0), grp = c / G; dyn [T][(C / G) K 2] the rows' predicted kernels, side 0 or 1 (in, out); y apart from x */
int ns_mg_dconv(ns_gpu* g, const float* x, const float* dyn, const float* base, float* y, int64_t T, int64_t C, int64_t G, int64_t K, int side);
/* The vision tower (vit.rs). A stored matrix's n values as half: type 0 F32, 1 F16, 3 Q4_1, 8 Q8_0, 30 BF16 */
int ns_mg_expand_f16(ns_gpu* g, int type, const void* src, int64_t n, uint16_t* dst);
/* The same as float32 (NS_MG_VISION_F32: the tower in float32, a check of the half products) */
int ns_mg_expand_f32(ns_gpu* g, int type, const void* src, int64_t n, float* dst);
/* y [rows, n] = y * mul[row] (mul nullable: 1) + bias [n] (nullable), then act: 0 none, 1 GELU (erf) */
int ns_mg_bias_act(ns_gpu* g, float* y, const float* mul, const float* bias, int64_t rows, int64_t n, int act);
/* Rows to half within its range: each row of x [rows, n] divided by the power of two p (>= 1) that brings its largest
 * magnitude to 32768 or under, y = x / p as half, p into mul[row] (the product's rows are multiplied back by it) */
int ns_mg_to_f16_rows(ns_gpu* g, const float* x, uint16_t* y, float* mul, int64_t rows, int64_t n);
/* 2D rotary positions in place on x [n][ld] (heads H of D at column 0): each adjacent pair j of a head turned by cs [n][D/2][2] */
int ns_mg_vit_rope(ns_gpu* g, float* x, int64_t ld, int64_t n, int64_t H, int64_t D, const float* cs);
/* dir 0: rows src [n][H*D] -> heads dst [H][n][D]; dir 1: heads src [H][n][D] -> rows dst [n][H*D] */
int ns_mg_vit_heads(ns_gpu* g, const float* src, float* dst, int64_t n, int64_t H, int64_t D, int dir);
/* Row softmax in place: s [rows][n] = softmax(s * scale) */
int ns_mg_softmax_rows(ns_gpu* g, float* s, int64_t rows, int64_t n, float scale);
/* The pixel shuffle: y [n / 4][C * 4] with y[o][c * 4 + s] = x[idx[o * 4 + s]][c] */
int ns_mg_vit_shuffle(ns_gpu* g, const float* x, const int32_t* idx, float* y, int64_t n_out, int64_t C);
/* Rows' values at their picks: out [T][K] = x[t * n + sel[t][K]] */
int ns_mg_pick(ns_gpu* g, const float* x, const int32_t* sel, float* out, int64_t T, int64_t n, int64_t K);

#ifdef __cplusplus
}
#endif
#endif
