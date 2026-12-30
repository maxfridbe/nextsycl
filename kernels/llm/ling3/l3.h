/* l3.h: the ling3 engine's kernels (Ling-3.1 / 3.3-flash, bailingmoe3) - its own C ABI, bound by its crate by name
 * (llm/ling3/src/ffi.rs). The bring-up kernels: exact and plain, float32 activations, checked against llama.cpp's
 * dumps (docs/ports/ling3.md). The generic steps (norms, GEMMs, dequantization, the KDA convolution / scan / output
 * gate) are the glm5next engine's (glm.h), the MLA cache rows, rotation and decode attention the deepseek2 engine's
 * (ds2.h): the same shapes as DeepSeek-V3's (latent 512, rope 64, nope 128, value 128). */
#ifndef NS_LLM_LING3_H
#define NS_LLM_LING3_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* SwiGLU as llama.cpp's build_ffn / build_moe_ffn run it for bailingmoe3: with limit > 0 (swiglu_clamp_exp /
 * swiglu_clamp_shexp of the layer) out = min(silu(gate), limit) * clamp(up, -limit, limit), else silu(gate) * up;
 * n values */
int ns_llm_ling3_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float limit);

/* The MLA layer's head gate: out[t][h][j] *= sigmoid(gate[t][h]), out [T][H][V], gate [T][H] */
int ns_llm_ling3_head_gate(ns_gpu* g, float* out, const float* gate, int64_t T, int64_t H, int64_t V);

/* A routed expert's n rows scaled and placed: ys[rank[i] * plane + tok[i] * C + j] = w[i] * eo[i * C + j]. Each token has one
 * expert at each rank, so every (rank, token) row is written once and the planes are summed in rank order afterwards: the sum
 * does not depend on which experts were on the card or when they ran */
int ns_llm_ling3_scatter_rank(ns_gpu* g, float* ys, const float* eo, const int32_t* tok, const float* w, const int32_t* rank, int64_t n, int64_t C,
                              int64_t plane);

/* y = sum of the `used` planes of ys in rank order, plus sh and res: y[i] = ((ys[0][i] + ys[1][i]) + ...) + sh[i] + res[i]
 * (the MoE output, the shared expert and the residual), n values a plane */
int ns_llm_ling3_moe_sum(ns_gpu* g, const float* ys, int64_t used, const float* sh, const float* res, float* y, int64_t n);

/* Ling-3.3's indexer keys of the pools j0 .. j0 + n - 1, in place in pooled [pools][D] (the shared ns_idx_pool's pooling of the
 * raw keys): each row LayerNormed - (x - mean) / sqrt(var + eps) * w + b - then its first n_rot values rotated in adjacent
 * pairs (ggml's NORM rope, the angle of pair i by i products of base^(-2 / n_rot)) at the pool's first position kpool * j */
int ns_llm_ling3_pool_keys(ns_gpu* g, float* pooled, const float* w, const float* b, int64_t j0, int64_t n, int64_t D, int64_t n_rot, int64_t kpool,
                           float eps, float freq_base);

#ifdef __cplusplus
}
#endif
#endif
