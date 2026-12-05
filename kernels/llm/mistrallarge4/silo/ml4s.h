/* ml4s.h: the mistrallarge4 silo (dist/silo/libnextsycl-mistrallarge4.so, opened at load; without it, or with NS_SILO=0,
 * the engine runs the shared kernels). Copies of the qwen4 silo's fused decode kernels (docs/strategy.md 3.4a), renamed,
 * the arithmetic unchanged - each op gated by its `_supported` check, each behind an engine switch (NS_ML4_FUSE,
 * NS_ML4_SILO_ROUTE) with the plain path as the fallback. */
#ifndef NS_ML4S_H
#define NS_ML4S_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* y_m [ncols][rows_m] = W_m . x for nm (1..4) Q8_0 matrices of n_in (>= 1,024) inputs sharing the Q8_1 columns x_q8_1
 * (w, y, rows: host arrays of nm) - the shared wide Q8_0 kernel's rows, one launch. Here: kv_a | the indexer's k (the
 * normed input), the shared expert's gate | up, layer 0's gate | up */
int ns_ml4s_q80_multi_supported(int nm, int64_t n_in, int64_t ncols);
int ns_ml4s_q80_multi(ns_gpu* g, int nm, const void* const* w, float* const* y, const int64_t* rows, const void* x_q8_1, int64_t n_in, int64_t ncols);

/* gate = silu(gate) up (n values) and its Q8_1 blocks (the down product's input) */
int ns_ml4s_swiglu_q_supported(int64_t n);
int ns_ml4s_swiglu_q(ns_gpu* g, float* gate, const float* up, void* outq, int64_t n);

/* The router, a sub-group a row: ids [T][K] the K largest logits of each row of E (the lower index on a tie), w [T][K]
 * their softmax renormalized over the K (exp(l - max) summed in pick order) - llama.cpp's softmax gating with
 * expert_weights_norm, scale 1 */
int ns_ml4s_route_supported(int64_t E, int64_t K);
int ns_ml4s_route(ns_gpu* g, const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K);

#ifdef __cplusplus
}
#endif
#endif
