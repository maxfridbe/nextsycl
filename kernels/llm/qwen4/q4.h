/* q4.h: the qwen4 engine's own kernels (Qwen4-35B-A3B, the `qwen4exp` architecture in its fused layout: llama.cpp's
 * src/models/qwen4exp.cpp), its C ABI, bound by its crate by name (llm/qwen4/src/ffi.rs). The products, norms, the conv +
 * SiLU, the L2 norm and the delta-rule scan are the glm5next engine's generic ones (glm.h), the gated full attention's
 * rotary / cache / dense attention and DeltaNet's gates the qwen35 engine's (q35.h); this file has what the Qwen4 layout
 * adds: the hyper-connections, the sigmoid-gated DeltaNet norm, the router, the engram block, the QSA indexer and the
 * sparse attention over its selection. Float32 activations, row-major, all queued on the GPU's queue; 0 or -1 (the reason:
 * ns_last_error). */
#ifndef NS_Q4_H
#define NS_Q4_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ns_gpu ns_gpu;

/* ---- hyper-connections: S streams of N (2048), x [T, S, N] ---- */
/* y [T, S, N] = x / rms(x) (per stream, eps inside the root) * w [S, N] */
int ns_q4_hc_norm(ns_gpu* g, const float* x, const float* w, float* y, int64_t T, int64_t S, int64_t N, float eps);
/* li [T, ld] = the down | inject product: lo [T, R] = silu(li[:, :R] / S), inj [T, S] = li[:, R:R + S] / S (inj null: the
 * product has the down rows only) */
int ns_q4_hc_lo(ns_gpu* g, const float* li, int64_t ld, float* lo, float* inj, int64_t T, int64_t R, int64_t S);
/* mixed [T, N] = mean over the streams of xn [T, S, N] * sigmoid(gate [T, S, N]) */
int ns_q4_hc_mix(ns_gpu* g, const float* xn, const float* gate, float* mixed, int64_t T, int64_t S, int64_t N);
/* R [T, S, N] += blk [T, N] * 2 sigmoid(inj [T, S]) */
int ns_q4_hc_combine(ns_gpu* g, float* R, const float* blk, const float* inj, int64_t T, int64_t S, int64_t N);
/* R [T, S, N] = e [T, N] in every stream */
int ns_q4_bcast(ns_gpu* g, const float* e, float* R, int64_t T, int64_t S, int64_t N);

/* ---- DeltaNet / MoE ---- */
/* DeltaNet's output: y [T, H, d] = rms_norm(o) * w * sigmoid(z) per head; z rows zs floats apart */
int ns_q4_gdn_out(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps);
/* The router: per row of logits [T, E] the K best (softmax order; ties the lower index), their softmax probabilities
 * renormalized to sum 1: ids [T, K], w [T, K] */
int ns_q4_route(ns_gpu* g, const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K);
/* out = silu(gate) * up, n values (out may be gate) */
int ns_q4_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n);
/* out [T, N] += sum over k of w [T, K] * ys [T, K, N] */
int ns_q4_moe_combine(ns_gpu* g, float* out, const float* ys, const float* w, int64_t T, int64_t K, int64_t N);
/* out [T] = x [T, N] . w [N] */
int ns_q4_dot_rows(ns_gpu* g, const float* x, const float* w, float* out, int64_t T, int64_t N);
/* y [T, N] += sigmoid(gl [T]) * sh [T, N] */
int ns_q4_shared_add(ns_gpu* g, float* y, const float* sh, const float* gl, int64_t T, int64_t N);
/* y [rows, N] += x [rows, N] (a vector of n) */
int ns_q4_add(ns_gpu* g, float* y, const float* x, int64_t n);

/* y [n] = x rounded to half (mode 0) or bfloat16 (mode 1: round to nearest even, ggml's fp32 -> bf16), as float32 (y may be x) */
int ns_q4_round(ns_gpu* g, const float* x, float* y, int64_t n, int mode);

/* ---- a Basalt pack's matrices without its silo (kernels/llm/qwen4nvfp4/silo): the plain path ---- */
/* n values of the stored form as half (to_half 1) or float32 (0), each exact in both: 24 int8 codes, 1043 E4M3 codes, 1 half,
 * 40 NVFP4 blocks (value x its UE4M3 scale), 42 Q2_0 blocks; the row or matrix scale beside them is not in the values */
int ns_q4_pack_expand(ns_gpu* g, int form, const void* src, int64_t n, void* dst, int to_half);
/* y [T][rows] (rows ys floats apart) *= s [rows], or *= s[0] when one is set */
int ns_q4_scale_rows(ns_gpu* g, float* y, int64_t T, int64_t ys, int64_t rows, const float* s, int one);

/* ---- the engram block (layer 1) ---- */
/* gate [T, S]: key / hid [T, S, N] each RMS-normed per stream (weights nk, nq [S, N]), s = (key . query) / sqrt(N),
 * gate = sigmoid(sign(s) sqrt(max(|s|, 1e-6))) */
int ns_q4_ple_gate(ns_gpu* g, const float* key, const float* hid, const float* nk, const float* nq, float* gate, int64_t T, int64_t S, int64_t N, float eps);
/* gated [T, S, N] = value [T, N] * gate [T, S] */
int ns_q4_ple_gated(ns_gpu* g, const float* value, const float* gate, float* gated, int64_t T, int64_t S, int64_t N);
/* The dilated causal depthwise conv with SiLU over x [T, C] after hist [(kern - 1) dil, C] (oldest first), taps w [C, kern]:
 * out [T, C] = silu(sum_k w[c, k] x[t - (kern - 1 - k) dil]); the history then holds the last (kern - 1) dil rows (hist2: scratch) */
int ns_q4_ple_conv(ns_gpu* g, const float* x, float* hist, float* hist2, const float* w, float* out, int64_t T, int64_t C, int64_t kern, int64_t dil);
/* hid [T, S, N] += gated + conv (both [T, S, N]) */
int ns_q4_ple_add(ns_gpu* g, float* hid, const float* gated, const float* conv, int64_t n);

/* ---- the QSA indexer: pooled keys of blocks of 4 cells ---- */
/* Pool the blocks that cells [p0, p0 + T) complete: block b = cells 4b .. 4b + 3, each cell's raw key (kraw [T, D] for cells
 * from p0, ring [4, D] before them), their mean, RMS-normed (kw [D]) and rotated (rotate-half on the first n_rot of D, at
 * position 4b, base theta), as half into pooled [b, D] */
int ns_q4_idx_pool(ns_gpu* g, const float* kraw, const float* ring, const float* kw, void* pooled, int64_t T, int64_t p0, int64_t D, float eps, int64_t n_rot, float theta);
/* As ns_q4_idx_pool, each block rotated at its own positions: ppos [nb][3] (t, h, w of the block's first cell, a row for each
 * block b0 .. b1 the pass completes), pair k turning by one of them as the interleaved sections (s0, s1, s2) choose (a picture's
 * cells have row and column positions; text after it, all three equal, comes out as ns_q4_idx_pool at that position) */
int ns_q4_idx_pool_rows(ns_gpu* g, const float* kraw, const float* ring, const float* kw, void* pooled, int64_t T, int64_t p0, int64_t D, float eps, int64_t n_rot, float theta,
                        const int32_t* ppos, int64_t s0, int64_t s1, int64_t s2);
/* ring [4, D] <- the raw keys of the incomplete block's cells after cells [p0, p0 + T) (run after ns_q4_idx_pool) */
int ns_q4_idx_ring(ns_gpu* g, const float* kraw, float* ring, int64_t T, int64_t p0, int64_t D);
/* score [T, ld]: row t (position p0 + t) over pools j < (p0 + t + 1) / 4: scale * sum over the H heads of
 * relu(qi [t, h, :] . pooled [j]); -inf from there to n */
int ns_q4_idx_score(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, int64_t H, int64_t D, float scale);
/* Attention of rows q [T, Hq x D] (qs floats apart) at positions p0.. over the cells the indexer picked: for row t the
 * pools sel [t, K] that are visible (< (p0 + t + 1) / 4: the others are skipped), their 4 cells each, and the cells of the
 * incomplete block; against the half caches [Hkv][cap][D] (D 256, Hq / Hkv 8): out [T, Hq x D] = softmax(q k^T / sqrt(D)) v
 * (before the output gate) */
int ns_q4_sattn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* sel, int64_t K, int64_t T, int64_t Hq,
                int64_t Hkv, int64_t D, int64_t cap, int64_t p0, float* out);
/* Dense attention over the cells [0, p0 + t] of each row t (the same layout and softmax as ns_q4_sattn: a check that the sparse kernel,
 * with every pool selected, equals a dense pass) */
int ns_q4_dattn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap,
                int64_t p0, float* out);
#ifdef __cplusplus
}
#endif
#endif
