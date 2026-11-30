/* llama.h: the llama-architecture engine's kernels (llm/llama): rotary embedding in llama.cpp's NORM form (adjacent
 * pairs), the key / value cache store, attention over the cache (any head count: Janus-Pro's DeepSeek-LLM 7B has 32 query
 * heads over 32 key heads, which the shared attention does not take), SwiGLU. Every product, norm and expansion comes from
 * the shared llm kernels (glm.h). Symbols ns_llm_llama_*; queued on g's queue (the caller syncs); 0, or -1 and ns_last_error(). */
#ifndef NS_LLM_LLAMA_H
#define NS_LLM_LLAMA_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* x [t, stride] float32, in place: heads of `hd` values at each row's start, the pair (2i, 2i + 1) of a head turned by
 * (p0 + row) * theta^(-2i / hd) */
int ns_llm_llama_rope(ns_gpu* g, float* x, int64_t t, int64_t heads, int64_t hd, int64_t stride, int64_t p0, float theta);

/* k, v [t, kvw] float32 -> the half caches kc, vc [cap, kvw] at rows p0 .. p0 + t */
int ns_llm_llama_kv_store(ns_gpu* g, const float* k, const float* v, int64_t t, int64_t kvw, int64_t p0, uint16_t* kc, uint16_t* vc);

/* causal attention: q [t, hq x d] float32 (row stride q_stride), the caches [cap, hk x d] half holding positions
 * 0 .. p0 + t; out [t, hq x d]. Row r reads positions 0 .. p0 + r. p0 + t <= 8192. */
int ns_llm_llama_attn(ns_gpu* g, const float* q, int64_t q_stride, const uint16_t* kc, const uint16_t* vc, int64_t t, int64_t hq, int64_t hk, int64_t d,
                      int64_t p0, float* out);

/* gate[i] = silu(gate[i]) * up[i] */
int ns_llm_llama_swiglu(ns_gpu* g, float* gate, const float* up, int64_t n);

#ifdef __cplusplus
}
#endif
#endif
