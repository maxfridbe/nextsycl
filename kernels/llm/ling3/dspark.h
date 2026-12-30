/* dspark.h: the ling3 engine's kernels for Ling-3.3's DSpark drafter (llm/ling3/src/engine/dspark.rs) - its own C ABI,
 * bound by the crate by name. Everything else the drafter runs is the engine's own steps (glm.h, ds2.h, l3.h, the silo). */
#ifndef NS_LLM_LING3_DSPARK_H
#define NS_LLM_LING3_DSPARK_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* The drafter's latent rows into a session's ring of `cap` slots, each position written twice - slot p % cap and
 * slot p % cap + cap - so that any `cap` consecutive positions are rows one after another (the ring holds 2 x cap
 * rows of L + R fp16): kv [T, L + R] float32 (kv_a's output for positions pos0 .. pos0 + T - 1) -> the first L
 * RMS-normed with w (eps), the last R rotated in adjacent pairs at the row's position (ggml's NORM rope, the angle of
 * pair i by i products of freq_base^(-2 / R): ns_ds2_kv_store's arithmetic without YaRN) */
int ns_llm_ling3_ds_ring_store(ns_gpu* g, const float* kv, const float* w, float eps, uint16_t* ring, int64_t T, int64_t L, int64_t R, int64_t pos0,
                               int64_t cap, float freq_base);

#ifdef __cplusplus
}
#endif
#endif
