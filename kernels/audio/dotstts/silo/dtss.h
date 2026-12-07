/* dtss.h: dots.tts's silo (dist/silo/libnextsycl-dotstts.so): a patch on the GPU as two recorded SYCL command graphs
 * (the flow head's evaluations with their solver steps; the made patch through the flow head's cache, the patch encoder,
 * one LLM step and the stop head). Everything that changes from patch to patch - the three positions (the flow head's
 * block, the patch encoder's, the LLM's) - is read from device memory, so one recording serves every patch of a request.
 * The flow head's products are half rows by half weights on oneDNN with the result written straight from the
 * accumulators (float32, or half for the next product's input) and the bias / GELU applied there; the adaptive norms and
 * the attention write the next product's half input themselves. Float32 activations, half weights. 0 or -1
 * (ns_last_error). */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when this silo takes these shapes: the flow head's width (1,024) and heads of 64, the LLM's heads of 128 */
int ns_dtss_supported(int64_t hid, int64_t head, int64_t lm_head);

/* q and k of `rows` rows (`xs` floats apart: Hq heads of D, then Hk heads, the values `voff` floats into the row): each
 * head RMS-normed by its weight (qw / kw [D], or none) and rotated in halves (inv_freq [D / 2]) at position *pos + r % S;
 * the rotated q written back, k and v stored at position *pos + r % S of group r / S's cache [G, Hk, T, D] (half, or float
 * with f32cache) */
int ns_dtss_qk_rope_store(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t Hq, int64_t Hk, int64_t D, const float* qw,
                          const float* kw, float eps, const float* inv_freq, const int32_t* pos, int64_t voff, void* kc, void* vc, int64_t T,
                          int f32cache);

/* Attention of G groups of S rows (q `qs` floats apart, Hq heads of D = 64 or 128) against their caches [G, Hkv, T, D]
 * over keys 0 .. *pos + s (causal) or 0 .. *pos + S - 1; out [G x S, Hq x D] half (out_half) or float */
int ns_dtss_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv, int64_t D,
                 int64_t T, const int32_t* pos, int causal, int f32cache, void* out, int out_half);

/* dts.h's ns_audio_dts_ln_mod with the result written as half: (when y) x[r] += y[r] * gate[group], then out[r] =
 * LN(x[r]) * (1 + scale[group]) + shift[group] */
int ns_dtss_ln_mod(ns_gpu* g, float* x, const float* y, const float* gate, int64_t gstride, int64_t M, int64_t C, int64_t rows_per_group,
                   const float* mod, int64_t mstride, float eps, void* out);

/* out [M, N] = x [M, K] . W^T (+ bias[N]) (then GELU, tanh form), x and W [N, K] half on oneDNN, the result written as half
 * (out_half) or float32 straight from the accumulators (dtsm.cpp) */
int ns_dtss_linear(ns_gpu* g, const void* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, void* out, int out_half, int gelu);

/* The flow head's block as the input projection's half input: B branches of R rows [B x R, C], row 0 of branch b its
 * conditioning row (cond0 / cond1, C floats), rows 1.. the noisy patch's rows zp [R - 1, C] */
int ns_dtss_block_in(ns_gpu* g, const float* cond0, const float* cond1, const float* zp, int64_t B, int64_t R, int64_t C, void* out);

/* The rows to cache for every condition, half: [conds x R, C], condition c's row 0 the conditioning row of its branch
 * (cond0, or cond1 for odd c when `branches` is 2), rows 1.. lat [R - 1, C] */
int ns_dtss_stage(ns_gpu* g, const float* cond0, const float* cond1, const float* lat, int64_t conds, int64_t branches, int64_t R, int64_t C,
                  void* out);

/* A solver step over n values, then zh = half(z): mode 0 z += dt (vc + cfg (vc - vu)) (vu null: z += dt vc); mode 1
 * z = a z + b vc (+ d noise when noise) */
int ns_dtss_update(ns_gpu* g, float* z, const float* vc, const float* vu, int64_t n, int mode, float cfg, float dt, float a, float b,
                   const float* noise, float d, void* zh);

/* The patch encoder's window [5, C]: row 0 the last latent before the patch (row 4 of the window before), rows 1..4 the
 * patch's latents denormalized (z * std + mean) */
int ns_dtss_pe_in(ns_gpu* g, float* win, const float* z, const float* mean, const float* std_, int64_t C);

/* The LLM's prompt products in two half GEMMs (its float32 rows pass half precision's range): each row of x [M, K] scaled
 * by s_r = max|x_r| / 1024 and split into hi = half(x / s) and lo = half(x / s - hi), written as hilo [2 Mp, K] (hi rows
 * 0..M, lo rows Mp..Mp + M, the rows up to Mp zeros) and s [M]; ns_dtss_linear of hilo (float32 out, y [2 Mp, N]); then
 * out[r] (+)= s_r (y[r] + y[Mp + r]) (+ bias), out rows ldo apart */
int ns_dtss_split(ns_gpu* g, const float* x, int64_t M, int64_t Mp, int64_t K, void* hilo, float* s);
int ns_dtss_combine(ns_gpu* g, const float* y, int64_t M, int64_t Mp, int64_t N, const float* s, const float* bias, float* out, int64_t ldo, int acc);

/* pos[i] += a_i, i < 3 */
int ns_dtss_pos_add(ns_gpu* g, int32_t* pos, int32_t a0, int32_t a1, int32_t a2);

/* A SYCL command graph of the queue's work between begin and end (recorded, not run), replayed by launch */
int ns_dtss_graph_begin(ns_gpu* g, void** graph);
int ns_dtss_graph_end(ns_gpu* g, void* graph, void** exec);
int ns_dtss_graph_launch(ns_gpu* g, void* exec);
void ns_dtss_graph_free(void* exec);

#ifdef __cplusplus
}
#endif
