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
/* the gate and up matrices (both Q4_K or both Q5_K, the same stride) in one launch: y and y2 as two ns_q4s_experts calls */
int ns_q4s_experts_pair(ns_gpu* g, int type, const void* base, const void* base2, int64_t stride, const int32_t* ids, const void* x_q8_1, int64_t xstep, int64_t xdiv, float* y,
                        float* y2, int64_t n_in, int64_t n_out, int64_t K);
/* ns_q4s_experts with type | 0x100: Q6_K rows of at most 512 two a sub-group (the same sums). The union of a few-row
 * pass's experts: experts_union_index makes the table of the K <= 64 ids' distinct experts (uni: 1 + 64 x 10 ints, on
 * the card), experts_union then runs ns_q4s_experts (base2 null) or ns_q4s_experts_pair (base2) over it - each distinct
 * expert's rows read once for every slot that picked it, each slot's y[k] the per-slot call's bit for bit */
int ns_q4s_experts_union_index(ns_gpu* g, const int32_t* ids, int64_t K, int32_t* uni);
int ns_q4s_experts_union(ns_gpu* g, int type, const void* base, const void* base2, int64_t stride, const int32_t* uni, const void* x_q8_1, int64_t xstep, int64_t xdiv, float* y,
                         float* y2, int64_t n_in, int64_t n_out, int64_t K);
/* the same for a wide verify pass (up to 32 rows: K <= 256 slots): the table's entries of at most Q4S_UNION_W_COLS slots
 * each (an expert picked by more rows takes several entries; uni: 1 + K x (2 + Q4S_UNION_W_COLS) ints), each slot's y[k]
 * the per-slot call's bit for bit */
#define Q4S_UNION_W_COLS 16
#define Q4S_UNION_W_MAXK 256
int ns_q4s_experts_union_index_w(ns_gpu* g, const int32_t* ids, int64_t K, int32_t* uni);
int ns_q4s_experts_union_w(ns_gpu* g, int type, const void* base, const void* base2, int64_t stride, const int32_t* uni, const void* x_q8_1, int64_t xstep, int64_t xdiv,
                           float* y, float* y2, int64_t n_in, int64_t n_out, int64_t K);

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

/* the same, a block of 4 consecutive rows a work-group over the union of their pools (each cell read once for the 4 rows;
 * a cell a row did not pick masked); K at most 512; the one-row kernel's result to float rounding (the online softmax's
 * chunks are the union's) */
int ns_q4s_sattn_xmx_rb(ns_gpu* g, const float* q, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                        const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, float* out);

/* ---- a few-row pass's top-k over many work-groups (idx.cpp): ns_topk's selection; scratch ns_q4s_topk_dec_scratch bytes,
 * kept 1: its histograms and counts zero on entry (left zero on exit) */
size_t ns_q4s_topk_dec_scratch(int64_t T, int64_t K, int64_t n);
int ns_q4s_topk_dec(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K, void* scratch, int64_t kept);

/* ---- a few-row pass's VRAM cache of a layer's picked host-tier pools (dcache.cpp, NS_Q4_KV_DCACHE) ----
 * ns_q4s_dc_prepare (one work-group): the picks sel [T][K] at p0 (or pp[0]) against the layer's cache - map [nmap] (host pool
 * relative to ndev / 4 -> slot or -1), owner [slots] (slot -> pool or -1), stamp [slots] (the step that last used it), state
 * [4] (ring pointer, step, misses copied): hits stamped, misses given slots in ring order (slots this pass uses skipped),
 * sel2 [T][K] the picks with a cached one as 0x40000000 + slot, list [2 x T x K] (slot, pool) of the misses to copy;
 * ns_q4s_dc_copy: those pools' 4 cells of every key head copied from the host tier into the cache ([Hkv][4 x cstride][D] half
 * from ck / cv); ns_q4s_sattn_split_dc: ns_q4s_sattn_split (pos not null: _pos) reading a cached pool from its slot - the same
 * halves, the same result bit for bit */
int ns_q4s_dc_prepare(ns_gpu* g, const int32_t* sel, int64_t K, int64_t T, int64_t p0, const int64_t* pp, int64_t ndev, int32_t* map, int64_t nmap, int32_t* owner,
                      uint32_t* stamp, uint32_t* state, int64_t slots, int32_t* sel2, int32_t* list);
int ns_q4s_dc_copy(ns_gpu* g, const void* kh, const void* vh, int64_t hcap, int64_t Hkv, int64_t D, void* ck, void* cv, int64_t cstride, const int32_t* list,
                   const uint32_t* state, int64_t launch);
int ns_q4s_sattn_split_dc(ns_gpu* g, const float* q, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                          const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, const int64_t* pos, float* out, void* scratch, int64_t part,
                          const void* ck, const void* cv, int64_t cstride);

/* ---- a prompt pass's host-tier cells staged in VRAM (stage.cpp, NS_Q4_KV_STAGE) ----
 * ns_q4s_kv_stage: for a group of T rows at p0 with their picks sel [T][K] (the attention's arguments), every host-tier pool
 * (cells [ndev, ndev + hcap) at kh / vh) a row picks among its complete pools, and the pools of the rows' own incomplete
 * cells, copied once into the stage ks / vs ([Hkv][4 * slots][D] half each); map [nmap] (int32, pools relative to ndev / 4)
 * gets each such pool's slot, -1 for the rest (and for those past the stage's room: read from the host as before), list
 * [slots] the slots' pools, count[0] the slots used; `launch` bounds the copy's work-groups (<= slots).
 * ns_q4s_sattn_xmx_rb_staged: ns_q4s_sattn_xmx_rb reading a staged cell from the stage - the same halves, the same result bit
 * for bit (scells = 4 * slots) */
int ns_q4s_kv_stage(ns_gpu* g, const int32_t* sel, int64_t K, int64_t T, int64_t p0, int64_t ndev, const void* kh, const void* vh, int64_t hcap, int64_t Hkv,
                    int64_t D, int32_t* map, int64_t nmap, int32_t* list, int32_t* count, void* ks, void* vs, int64_t slots, int64_t launch);
int ns_q4s_sattn_xmx_rb_staged(ns_gpu* g, const float* q, int64_t qs, const void* kd, const void* vd, int64_t ndev, const void* kh, const void* vh, int64_t hcap,
                               const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, float* out, const int32_t* smap,
                               const void* ks, const void* vs, int64_t scells);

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

/* ---- the drafter's greedy token on the card: out[0] = the first index of the largest of x [n], out[1] its softmax probability (float bits) (gdec.cpp) */
int ns_q4s_argmax(ns_gpu* g, const float* x, int64_t n, int32_t* out);

/* ---- the prompt pass's indexer scores, blocked (idx.cpp): ns_q4_idx_score's arguments and numbers bit for bit (q4.h), a
 * work-group a tile of 64 rows x 64 pools, its query values and keys staged in local memory; 4 heads of 128 */
int ns_q4s_idx_score_tiled_supported(int64_t H, int64_t D);
int ns_q4s_idx_score_tiled(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, int64_t H, int64_t D,
                           float scale);
/* the same blocked scores, the query values in registers (sub-group broadcasts) instead of local memory: bit for bit */
int ns_q4s_idx_score_tiled2(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, int64_t H, int64_t D,
                            float scale);
/* the same for a few rows (T <= 8: decode, verify), a work-item a pool for every row, the queries in local memory; the first
 * position p0, or pp[0] when pp is not null (a recorded pass) */
int ns_q4s_idx_score_dec(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, int64_t H,
                         int64_t D, float scale);
/* the same scores, a work-item P pools (each query value read from local memory once for them; P 0: by T - 4 at 1-3 rows,
 * 2 at 4-5, 1 at 6-8): the scores bit for bit */
int ns_q4s_idx_score_dec2(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, int64_t H,
                          int64_t D, float scale, int64_t P);
/* the same again, the work-group's pools' inputs copied to local memory 32 at a time in whole lines first (coalesced) */
int ns_q4s_idx_score_dec3(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, int64_t H,
                          int64_t D, float scale, int64_t P);
/* dec3 with the query values in registers, taken by sub-group broadcasts */
int ns_q4s_idx_score_dec4(ns_gpu* g, const float* qi, const void* pooled, float* score, int64_t T, int64_t n, int64_t ld, int64_t p0, const int64_t* pp, int64_t H,
                          int64_t D, float scale, int64_t P);

/* ---- fused decode kernels (fuse.cpp): each the plain launches' numbers bit for bit ----
 * ns_q4s_q80_multi: y_m [ncols][rows_m] = W_m . x for nm (1..4) Q8_0 matrices of n_in (>= 1,024) inputs sharing the Q8_1
 *   columns x_q8_1 (w, y, rows: host arrays of nm) - the shared wide Q8_0 kernel's rows, one launch
 * ns_q4s_ffn_tail: out [T][N] = moe_combine(ys [T][K][N], wk [T][K]) + sigmoid(gl [T]) sd [T][N] (as moe_combine into a zeroed
 *   row, shared_add into another and add sum it)
 * ns_q4s_combine_norm: R [T][S][N] += blk [T][N] x 2 sigmoid(inj [T][S]) (hc_combine; blk null: no update); then with
 *   nw [S][N]: xn = hc_norm(R) and xq its Q8_1 blocks (T columns of S N)
 * ns_q4s_lo_q: hc_lo (inj may be null) + the Q8_1 blocks of lo [T][R]
 * ns_q4s_mix_q: hc_mix + the Q8_1 blocks of mixed [T][N]
 * ns_q4s_swiglu_q: gate = silu(gate) up (n values) + its Q8_1 blocks
 * ns_q4s_gdn_out_q: ns_q4_gdn_out (d 128) + the Q8_1 blocks of y [T][H d]
 * ns_q4s_gdn_prep: q, k [T][Hv][d] = co's q / k heads (h % Hk) L2-normed, v = co's v heads (ns_q35_expand x 3 + ns_l2_norm x 2) */
int ns_q4s_q80_multi(ns_gpu* g, int nm, const void* const* w, float* const* y, const int64_t* rows, const void* x_q8_1, int64_t n_in, int64_t ncols);
/* the columns ns_q4s_q80_multi and ns_q4s_q6k_cols take a launch (a wide verify pass's products: the weights read once for
 * that many rows, each column's sums the 1-column kernel's); ns_q4s_q6k_cols: y [ncols][n_out] = W . x for a Q6_K matrix, the
 * shared wide Q6_K kernel's rows */
#define Q4S_WIDE_COLS 16
int ns_q4s_wide_cols(void);
int ns_q4s_q6k_cols(ns_gpu* g, const void* w, const void* x_q8_1, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
int ns_q4s_ffn_tail(ns_gpu* g, const float* ys, const float* wk, int64_t K, const float* sd, const float* gl, float* out, int64_t T, int64_t N);
int ns_q4s_combine_norm(ns_gpu* g, float* R, const float* blk, const float* inj, const float* nw, float* xn, void* xq, int64_t T, int64_t S, int64_t N, float eps);
int ns_q4s_lo_q(ns_gpu* g, const float* li, int64_t ld, float* lo, float* inj, void* loq, int64_t T, int64_t R, int64_t S);
int ns_q4s_mix_q(ns_gpu* g, const float* xn, const float* gate, float* mixed, void* mq, int64_t T, int64_t S, int64_t N);
int ns_q4s_swiglu_q(ns_gpu* g, float* gate, const float* up, void* outq, int64_t n);
int ns_q4s_gdn_out_q(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, void* yq, int64_t T, int64_t H, int64_t d, float eps);
/* ns_q35_gate_mul (out [T][H D] *= sigmoid of q_full's gate halves) + the Q8_1 blocks of out */
int ns_q4s_gate_mul_q(ns_gpu* g, float* out, const float* q_full, int64_t gs, void* oq, int64_t T, int64_t H, int64_t D);
int ns_q4s_gdn_prep(ns_gpu* g, const float* co, int64_t cs, float* q, float* k, float* v, int64_t T, int64_t Hk, int64_t Hv, int64_t d, float eps);

/* ---- the DFlash2 block drafter (dflash.cpp, NS_Q4_DFLASH) ----
 * ns_q4s_df_tap: taps [T][ntap][N] at `slot` = the mean of R [T][S][N]'s S streams
 * ns_q4s_df_conv: the grouped dynamic two-tap convolution over a block's rows, acc[b][c] = sum_o (base[o][c] + dyn[b][o][c / group])
 *   x[b - o][c]; h null: out = acc, else h += acc
 * ns_q4s_df_swiglu: out = silu(gate) up
 * ns_q4s_df_ring: K / V rows [T][Hkv][128] of positions pos0 + r into slot (pos0 + r) % slots of [Hkv][slots][128]
 * ns_q4s_df_attn: query rows [R][Hq][128] at s + row over the ring's window (positions > s + row - window, below s) and the block's
 *   own rows (causal: up to the row's) -> out [R][Hq][128]
 * ns_q4s_df_topk: the top 16 of each logit row (val, index), scratch rows x 8 KiB
 * ns_q4s_df_select: the candidate selector's walk from `anchor` (Q8_0 codebook rows of 256) -> out_tok (ids), out_prob */
int ns_q4s_df_tap(ns_gpu* g, const float* R, int64_t T, int64_t S, int64_t N, float* taps, int64_t ntap, int64_t slot);
int ns_q4s_df_conv(ns_gpu* g, const float* x, const float* dyn, int64_t dyn_stride, const float* base, float* h, float* out, int64_t rows, int64_t H, int64_t group);
int ns_q4s_df_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n);
int ns_q4s_df_ring(ns_gpu* g, const float* k, const float* v, int64_t T, int64_t Hkv, int64_t pos0, float* kring, float* vring, int64_t slots);
int ns_q4s_df_attn(ns_gpu* g, const float* q, const float* kring, const float* vring, int64_t slots, const float* kblk, const float* vblk, int64_t R, int64_t Hq,
                   int64_t Hkv, int64_t s, int64_t window, int causal, float* out);
int ns_q4s_df_topk(ns_gpu* g, const float* logits, int64_t n, int64_t rows, void* scratch, float* val, int32_t* tok);
int ns_q4s_df_select(ns_gpu* g, const float* hp, const float* val, const int32_t* tok, const int32_t* idmap, const void* pred_cb, const void* succ_cb, int64_t rows,
                     int32_t anchor, int32_t* out_tok, float* out_prob);

#ifdef __cplusplus
}
#endif
#endif
