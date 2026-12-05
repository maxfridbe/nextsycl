/* q4s.h: the qwen4 engine's silo (dist/silo/libnextsycl-qwen4.so, opened at load; without it, or with NS_SILO=0, the engine
 * runs its own plain kernels, kernels/llm/qwen4/q4.h). Kernels tuned for Qwen4-35B-A3B's shapes alone (CONTRIBUTING.md
 * rule 6). Every call is queued on the GPU's queue and returns 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_Q4S_H
#define NS_Q4S_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* ---- QSA attention over the indexer's cells (ns_q4_sattn's rows, selection and result: q4.h) ----
 * The cache in two tiers: K / V rows of cells [0, ndev) at kd / vd ([Hkv][ndev][D] half, VRAM), of cells [ndev, ndev + hcap)
 * at kh / vh ([Hkv][hcap][D] half, pinned host memory read in place); one tier alone: ndev = 0 (all at kh / vh) or hcap = 0.
 * ns_q4s_sattn_split, for a few rows (decode, verify): each row's cells - its K selected pools of 4 and the incomplete
 * pool's - cut into parts of `part` cells, a work-group a (row, key head, part) keeps the softmax's running max, sum and
 * the 8 query heads' weighted values of its part, a second launch merges the parts (the plain kernel runs a work-group a
 * (row, key head): 2 at decode). scratch: ns_q4s_sattn_split_scratch bytes. ns_q4s_sattn_tiered: the plain kernel's scheme
 * (a prompt pass) over the two tiers. */
int ns_q4s_sattn_split_supported(int64_t D, int64_t Hq, int64_t Hkv);
size_t ns_q4s_sattn_split_scratch(int64_t T, int64_t Hkv, int64_t K, int64_t part);
int ns_q4s_sattn_split(ns_gpu* g, const float* q, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                       const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, float* out, void* scratch, int64_t part);
int ns_q4s_sattn_tiered(ns_gpu* g, const float* q, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                        const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, float* out);

/* ---- the routed experts of a decode row, their matrices found on the card ----
 * y [k][n_out] = W_e [n_out, n_in] . x_k for the K experts e = ids[k] (device memory: the router's output, never read back
 * by the host), W_e at base + e * stride bytes (ggml type `type`: 12 Q4_K, 13 Q5_K, 14 Q6_K), x_k the Q8_1 column at
 * x_q8_1 + k * xstep blocks of 32 (xstep 0: one column for every expert). Bit for bit the shared ns_mmvq's one-column call
 * on each expert. */
int ns_q4s_experts_supported(int type, int64_t n_in);
int ns_q4s_experts(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* ids, const void* x_q8_1, int64_t xstep, float* y, int64_t n_in,
                   int64_t n_out, int64_t K);

#ifdef __cplusplus
}
#endif
#endif
