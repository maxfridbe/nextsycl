/* l3v.h: the ling3 engine's kernels for pictures (Ling-3.3's vision: llm/ling3/src/vision.rs, vit.rs) - its own C ABI, bound
 * by name (llm/ling3/src/vit.rs). A picture's cells take M-RoPE positions whose height and width differ from their time, so
 * the MLA's and the indexer's rotated pairs turn each by one of a row's three positions (t, h, w). The rotated values are
 * adjacent pairs here (the engine's q_b / kv_a rows reordered at load; the indexer's as stored), pair i keeping its own
 * frequency (the angle by i products of base^(-2 / n_rot), as ns_ds2_rope and ns_llm_ling3_pool_keys compute it), and its
 * position by the VL model's sections [t, h, w]: pairs below h + w alternate h (even) and w (odd), the rest take t
 * (llama.cpp-xylo's bailingmoe3-mrope.h, its pairs moved into ggml's contiguous sections). A row with t = h = w comes out
 * as the text kernels at that position, bit for bit. */
#ifndef NS_LLM_LING3_VISION_H
#define NS_LLM_LING3_VISION_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* As ns_ds2_rope (NORM: adjacent pairs; no YaRN), each row at its own positions pos [T][3] (t, h, w): pair i of the
 * rotated part (n_dims values from float `off` of each head) turns by pos[t][1] (i < sec_hw, i even), pos[t][2]
 * (i < sec_hw, i odd) or pos[t][0] (i >= sec_hw). out (nullable): the rotated part also written there, rows `out_row` /
 * heads `out_head` floats apart */
int ns_llm_ling3_rope3(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t row, int64_t head, int64_t off, int64_t n_dims, const int32_t* pos,
                       int64_t sec_hw, float freq_base, float* out, int64_t out_row, int64_t out_head);

/* As ns_ds2_kv_store (no YaRN): the latent cache's rows pos0 .. pos0 + T - 1 (fp16 [L + R]) from kv [T, L + R] - the first L
 * RMS-normed with w, the last R rotated as ns_llm_ling3_rope3 at the row's positions pos [T][3] */
int ns_llm_ling3_kv_store3(ns_gpu* g, const float* kv, const float* w, float eps, uint16_t* cache, int64_t T, int64_t L, int64_t R, int64_t pos0,
                           const int32_t* pos, int64_t sec_hw, float freq_base);

/* As ns_llm_ling3_pool_keys, each pool's rotation at its own positions ppos [n][3] (the M-RoPE position of its first cell,
 * as llama.cpp-xylo's kpool inputs give it) instead of kpool * j */
int ns_llm_ling3_pool_keys3(ns_gpu* g, float* pooled, const float* w, const float* b, int64_t j0, int64_t n, int64_t D, int64_t n_rot, float eps,
                            float freq_base, const int32_t* ppos, int64_t sec_hw);

#ifdef __cplusplus
}
#endif
#endif
