/* ml4.h: the mistrallarge4 engine's kernels (Mistral-Large-4, GGUF arch mistral-large4) - its own C ABI, bound by its
 * crate by name (llm/mistrallarge4/src/ffi.rs). The bring-up kernels: plain and exact, float32 arithmetic. What the
 * model has that no other engine's kernels take: RoPE with learned frequency factors (LeRoPE) under YaRN, the latent
 * cache's rows with or without a rotated part (the model's NoPE layers), the scalable-softmax query scale
 * (s * log(pos + 1) + b a head), MLA attention over the latent cache restricted to the DSA indexer's selection, the
 * lightning indexer's scores and its top-k as a bitmask, and the final logit soft cap. The generic steps (norms, GEMMs,
 * dequantization, the decode products) are the glm5next engine's (glm.h) and the deepseek2 engine's (ds2.h: IQ1_S). */
#ifndef NS_LLM_MISTRALLARGE4_H
#define NS_LLM_MISTRALLARGE4_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* RoPE (ggml's NORM: pairs of adjacent values) with YaRN and per-pair frequency factors ff [n_dims / 2] (nullable: all
 * 1), in place on x: T rows `row` floats apart, H heads `head` floats apart, the rotated part n_dims values from float
 * `off` of each head; row t at position pos0 + t. The pair's angle is ggml's rope_yarn of theta_extrap =
 * pos * base^(-2i / n_dims) / ff[i]; mscale multiplies cos and sin (the magnitude after the attention factor). out
 * (nullable): the rotated pairs also written there, rows out_row / heads out_head floats apart (from its front) */
int ns_llm_mistrallarge4_rope(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t row, int64_t head, int64_t off, int64_t n_dims, int64_t pos0,
                              float freq_base, float freq_scale, float ext_factor, float mscale, float corr0, float corr1, const float* ff,
                              float* out, int64_t out_row, int64_t out_head);

/* The latent cache's rows pos0 .. pos0 + T - 1 (fp16, [L + R] each): kv [T, L + R] float32 (kv_a's output) -> the
 * first L RMS-normed with w (eps), the last R rotated as ns_llm_mistrallarge4_rope at the row's position (R = 0: a NoPE
 * layer's cache, the latent alone) */
int ns_llm_mistrallarge4_kv_store(ns_gpu* g, const float* kv, const float* w, float eps, uint16_t* cache, int64_t T, int64_t L, int64_t R,
                                  int64_t pos0, float freq_base, float freq_scale, float ext_factor, float mscale, float corr0, float corr1,
                                  const float* ff);

/* Scalable softmax's query scale: x[t][h][0, D) *= s[h] * log(pos0 + t + 1) + b[h] (x [T] rows `row` floats apart) */
int ns_llm_mistrallarge4_ssmax(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t D, int64_t row, const float* s, const float* b, int64_t pos0);

/* MLA at decode widths, a work-group a (row, head): q [T, H, D] float32 (the absorbed latent query and the rotated part,
 * D = L + R), the cache [n, D] fp16 (row t sees positions 0 .. pos0 + t); bits (nullable): the indexer's selection
 * [T][nw] (bit j of row t: position j kept) -> u [T, H, L] = sum_j softmax_j(scale q . c_j) c_j[0, L) */
int ns_llm_mistrallarge4_mla_attend(ns_gpu* g, const float* q, const uint16_t* cache, float* u, int64_t T, int64_t H, int64_t L, int64_t D,
                                    int64_t pos0, float scale, const uint32_t* bits, int64_t nw);

/* The prompt path's softmax over score rows S [R, H, NC]: row r keeps positions j < n[r] that its selection bits
 * [R][nw] (nullable: all) keep, scaled; the others 0 */
int ns_llm_mistrallarge4_softmax_sel(ns_gpu* g, float* S, int64_t R, int64_t H, int64_t NC, const int32_t* n, float scale, const uint32_t* bits,
                                     int64_t nw);

/* The lightning indexer's scores: score[t][j] = sum_h relu(q[t][h] . k[j]) * w[t][h] * wscale for j < pos0 + t + 1,
 * -inf for the later positions up to nc; q [T, HI, DI] float32, k [n, DI] fp16 (the layer's indexer keys), w [T, HI];
 * score rows ld floats apart */
int ns_llm_mistrallarge4_idx_score(ns_gpu* g, const float* q, const uint16_t* k, const float* w, float wscale, float* score, int64_t T, int64_t HI,
                                   int64_t DI, int64_t pos0, int64_t nc, int64_t ld);

/* Each row's top K of its first n[t] scores as a bitmask bits [T][nw] (bit j set: position j selected): all of them
 * when n[t] <= K; else the K largest (ties at the K-th value: the lowest positions first). Positions past n[t] clear */
int ns_llm_mistrallarge4_topk_bits(ns_gpu* g, const float* score, int64_t ld, const int32_t* n, int64_t T, int64_t K, uint32_t* bits, int64_t nw);

/* x = cap * tanh(x / cap), n values (the final logits' soft cap) */
int ns_llm_mistrallarge4_softcap(ns_gpu* g, float* x, int64_t n, float cap);

#ifdef __cplusplus
}
#endif
#endif
