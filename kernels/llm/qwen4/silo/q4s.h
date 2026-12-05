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
 * x_q8_1 + (k / xdiv) * xstep blocks of 32 (xstep 0: one column for every expert; xdiv K / rows: the experts of each row of a
 * few-row pass on that row's column). Bit for bit the shared ns_mmvq's one-column call
 * on each expert. */
int ns_q4s_experts_supported(int type, int64_t n_in);
int ns_q4s_experts(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* ids, const void* x_q8_1, int64_t xstep, int64_t xdiv, float* y, int64_t n_in,
                   int64_t n_out, int64_t K);

/* ---- the prompt pass's routed experts on XMX (pmoe.cpp) ----
 * tiles [ntiles][3] = (expert, first row, rows - at most ns_q4s_moe_tile_rows()) over x [rows][n_in] half in expert order
 * (readable to the last tile's first row + the tile rows: ns_q4s_gather_f16 pads with zeros); the expert's matrix at
 * base + expert * stride bytes (ggml type 12 Q4_K, 13 Q5_K, 14 Q6_K) decoded a step of 128 inputs at a time into local
 * memory, a weight the value ns_dequant_f16 gives. y [rows][n_out] float, row r at out_rows[r] (null: at r). */
int ns_q4s_moe_tile_rows(void);
int ns_q4s_moe_gemm_supported(int type, int64_t n_in, int64_t n_out);
int ns_q4s_moe_gemm(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* tiles, int64_t ntiles, const void* x, int64_t n_in, int64_t n_out,
                    float* y, const int32_t* out_rows);
/* y [n_pad][cols] half = x [rows[r]][cols] for r < n, zeros after */
int ns_q4s_gather_f16(ns_gpu* g, const float* x, const int32_t* rows, int64_t n, int64_t n_pad, int64_t cols, void* y);

/* ---- the prompt pass's QSA attention on XMX (xattn.cpp): ns_q4s_sattn_tiered's rows, cells, tiers and result, the 8 query
 * heads of a key head as the DPAS rows, Q and P as hi + lo halves (float accuracy); NS_Q4_XATTN_CH cells a chunk (16, 32,
 * 64; default 32) */
int ns_q4s_sattn_xmx_supported(int64_t D, int64_t Hq, int64_t Hkv);
int ns_q4s_sattn_xmx(ns_gpu* g, const float* q, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                     const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, float* out);

/* ---- a decode pass as a graph (gdec.cpp, attn.cpp): the kernels that took the first position by value read it from pos[0]
 * (device memory) - ns_q35_kv_store's store into the cache's tier (q4s_sattn's two tiers), ns_q4_idx_pool / ns_q4_idx_ring /
 * ns_q4_idx_score (q4.h), ns_q4s_sattn_split; bit for bit the by-value kernels */
int ns_q4s_kv_store_pos(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, const int64_t* pos, void* kd,
                        void* vd, int64_t ndev, void* kh, void* vh, int64_t hcap);
int ns_q4s_idx_pool_pos(ns_gpu* g, const float* kraw, const float* ring, const float* kw, void* pooled, int64_t T, const int64_t* pos, int64_t D, float eps,
                        int64_t n_rot, float theta);
int ns_q4s_idx_ring_pos(ns_gpu* g, const float* kraw, float* ring, int64_t T, const int64_t* pos, int64_t D);
int ns_q4s_idx_score_pos(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, const int64_t* pos, int64_t H, int64_t D,
                         float scale);
int ns_q4s_sattn_split_pos(ns_gpu* g, const float* q, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                           const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, const int64_t* pos, float* out, void* scratch, int64_t part);

/* ---- the MTP block's input: x [T][S][2N] = [e_t ; h_{t,s}] for e [T][N], h [T][S][N] */
int ns_q4s_cat_streams(ns_gpu* g, const float* e, const float* h, float* x, int64_t T, int64_t S, int64_t N);

/* ---- the router: ns_q4_route's ids [T][K] and weights [T][K] (q4.h) bit for bit, a sub-group a row (gdec.cpp) */
int ns_q4s_route(ns_gpu* g, const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K);

#ifdef __cplusplus
}
#endif
#endif
