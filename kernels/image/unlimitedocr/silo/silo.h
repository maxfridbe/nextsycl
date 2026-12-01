/* silo.h: the Unlimited-OCR / Unlimited-SVG engine's silo (dist/silo/libnextsycl-unlimitedocr.so): the decoder's
 * writing step and SAM's big attention as this model needs them. The engine (image/unlimitedocr/src/ffi.rs) calls an op
 * when the library is there and its `_supported` check says yes, and its own kernels (uocr.cpp, the shared diffusion
 * kernels, the host's routing) otherwise. Every call is queued on the GPU's queue and returns 0, or -1 with the
 * reason in ns_last_error(). */
#ifndef NS_IMAGE_UNLIMITEDOCR_SILO_H
#define NS_IMAGE_UNLIMITEDOCR_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Whether this silo runs a decoder of these sizes: C (the width) 1280 or another multiple of 128 up to 4096, E experts up
 * to 256, K used up to 16, F (an expert's width) a multiple of 16 up to 8192, D (a head) 128 */
int ns_image_unlimitedocr_silo_decode_supported(ns_gpu* g, int64_t C, int64_t E, int64_t K, int64_t F, int64_t D);

/* The router of one written token: scores f32 [E] (the gate's logits) -> softmax, the K largest (torch.topk: largest
 * first, a tie to the lower index), not renormalized: ids int32 [K], w f32 [K]. One work-group. (The shared path reads
 * the scores back and routes on the host: a wait a layer.) */
int ns_image_unlimitedocr_silo_route(ns_gpu* g, const float* scores, int64_t E, int64_t K, int32_t* ids, float* w);

/* The experts' gate | up products for one token: x half [C]; weights half [E][2F][C] (each expert's gate rows then up
 * rows); for slot s < n, expert ids[s] (ids null: expert s) -> out f32 [n][2F]. A sub-group a row, the row's 16 lanes
 * reading 8 halves at a time. */
int ns_image_unlimitedocr_silo_moe_gate_up(ns_gpu* g, const void* x, const void* w, int64_t C, int64_t F, const int32_t* ids, int64_t n, float* out);

/* The experts' down products, weighted into the residual: gu f32 [n][2F] (gate_up's), down half [E][C][F]; for each row
 * r of x f32 [C]: x[r] += sum_s ws[s] * down[ids[s]][r] . (silu(gate_s) * up_s) (ids null: expert s; ws null: 1). */
int ns_image_unlimitedocr_silo_moe_down(ns_gpu* g, const float* gu, const void* down, int64_t C, int64_t F, const int32_t* ids, const float* ws, int64_t n, float* x);

/* Decode attention of one query over a cache: q f32 [H][D], k / v f32 [N][H D] (row stride C = H D);
 * out f32 [H][D] = softmax(q.k / sqrt(D)) v. Flash-decoding: the keys in chunks of 256 across work-groups (a work-item a
 * key), a combine pass. The shared kernel (nsd_attention_qk) walks every key in one work-group a head. N up to 65536. */
int ns_image_unlimitedocr_silo_decode_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t N, int64_t H, int64_t D, float* out);
/* The same over a half cache (k, v half [N][H D]): Unlimited-SVG's whole-sequence cache, read every token */
int ns_image_unlimitedocr_silo_decode_attn_half(ns_gpu* g, const float* q, const void* k, const void* v, int64_t N, int64_t H, int64_t D, float* out);
/* Rows into a half cache: dst half [rows][ds] (its first cols) = src f32 [rows][ss] */
int ns_image_unlimitedocr_silo_kv_store(ns_gpu* g, const float* src, int64_t ss, void* dst, int64_t ds, int64_t rows, int64_t cols);

/* Q8_0 copies of the writing step's biggest reads (the routed experts and the vocabulary's head: the `weights q8`
 * option): values int8 [rows][K], a half scale a block of 32 [rows][K / 32]. Whether rows of K run: K a multiple of 128 */
int ns_image_unlimitedocr_silo_q8_supported(ns_gpu* g, int64_t K);
/* src half [rows][K] -> qs, d (Q8_0's rounding: scale amax / 127, values rounded to the nearest) */
int ns_image_unlimitedocr_silo_quant_q8(ns_gpu* g, const void* src, int64_t rows, int64_t K, int8_t* qs, void* d);
/* out f32 [n][R] = W[ids[s]] (R rows of K, Q8_0 copies [E][R][K]) . x half [K] (ids null: matrix s) */
int ns_image_unlimitedocr_silo_gemv_q8(ns_gpu* g, const void* x, const int8_t* qs, const void* d, int64_t R, int64_t K, const int32_t* ids, int64_t n, float* out);
/* moe_down's product over Q8_0 copies of the down matrices [E][C][F] */
int ns_image_unlimitedocr_silo_moe_down_q8(ns_gpu* g, const float* gu, const int8_t* qs, const void* d, int64_t C, int64_t F, const int32_t* ids, const float* ws, int64_t n,
                                           float* x);

/* Whether the SAM attention below runs these sizes: heads of 64 (D), grid sides up to 256 */
int ns_image_unlimitedocr_silo_sam_attn_supported(ns_gpu* g, int64_t B, int64_t Gh, int64_t Gw, int64_t heads, int64_t D);

/* SAM's attention with decomposed relative positions (uocr.h's ns_image_uocr_sam_attn, the same arguments): qkv f32
 * [B][N][3][heads][D], out [B][N][heads][D] = softmax_j(q.k_j / sqrt(D) + q.Rh[qy - ky + Gh - 1] + q.Rw[qx - kx + Gw - 1]) v_j.
 * Tiled: 64 queries a work-group, the keys through local memory 32 at a time, a running softmax (windows, small grids). */
int ns_image_unlimitedocr_silo_sam_attn(ns_gpu* g, const float* qkv, int64_t B, int64_t Gh, int64_t Gw, int64_t heads, int64_t D, const float* rh,
                                        const float* rw, float* out);

/* A big grid's attention as two products (the engine's oneDNN linears) and these between them. sam_rel: the relative
 * terms rel f32 [B][heads][N][Gh + Gw] = (q . Rh[qy - r + Gh - 1] for r < Gh, q . Rw[qx - (r - Gh) + Gw - 1] after) */
int ns_image_unlimitedocr_silo_sam_rel(ns_gpu* g, const float* qkv, int64_t B, int64_t Gh, int64_t Gw, int64_t heads, int64_t D, const float* rh,
                                       const float* rw, float* rel);
/* Rows of scores s f32 [M][N = Gh Gw] (q . k) in place to softmax(s scale + rel[m][ky] + rel[m][Gh + kx]); rel [M][Gh + Gw] */
int ns_image_unlimitedocr_silo_sam_softmax_rows(ns_gpu* g, float* s, int64_t M, int64_t N, const float* rel, int64_t Gh, int64_t Gw, float scale);
/* out f32 [cols][rows] = x [rows][cols] (row stride `stride`) transposed */
int ns_image_unlimitedocr_silo_transpose(ns_gpu* g, const float* x, int64_t rows, int64_t cols, int64_t stride, float* out);

#ifdef __cplusplus
}
#endif
#endif
