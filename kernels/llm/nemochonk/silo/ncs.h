/* ncs.h: the nemochonk engine's silo (dist/silo/libnextsycl-nemochonk.so, opened by the engine at load): the products of
 * the types NemoChonk's files hold that the shared kernels lack (Q3_K, MXFP4) and the ones it reads most, for decode
 * rows (mmvq.cpp) and for prompt passes' GEMMs (dequant.cpp), copied from the ricursive silo (rule 6: copied, never
 * shared), MXFP4 from the deepseek41 silo's. Each op says what it covers (`_supported`); the engine uses the shared
 * kernels for everything else, and refuses a file of a type neither covers. */
#ifndef NS_NCS_H
#define NS_NCS_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Decode products: y [ncols, n_out] = W [n_out, n_in] (ggml type, stored blocks) . x (ncols 1..8, the split Q8_1 layout
 * below). Covers Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, MXFP4 at a width of whole
 * 256-blocks, and IQ4_NL at whole 32-blocks */
int ns_ncs_mmvq_supported(int type, int64_t n_in);
/* The split Q8_1 layout: a column's quants [ncols][n_in] int8, then the blocks' scales [ncols][n_in / 32] half, then
 * each 16 quants' sum [ncols][n_in / 16] int16 - from standard Q8_1 blocks (column j's at j x n_in / 32) */
int ns_ncs_q8_split(ns_gpu* g, const void* q8_1, void* xs, int64_t n_in, int64_t ncols);
size_t ns_ncs_q8_split_bytes(int64_t n_in, int64_t ncols);
/* x [ncols, n_in] float32 -> its Q8_1 blocks (nullable; ns_quantize_q8_1's bits) and the split layout, one launch */
int ns_ncs_quantize_q8(ns_gpu* g, const float* x, void* q8_1, void* xs, int64_t n_in, int64_t ncols);
int ns_ncs_mmvq(ns_gpu* g, int type, const void* w, const void* x_q8_1, const void* x_split, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
/* The routed experts' decode products: y [entries][n_out], entry e = expert ids[e]'s matrix (base + ids[e] * stride
 * bytes, n_out rows of n_in) against column cols[e] of x (ncols columns, the split layout). The types of
 * ns_ncs_mmvq_supported but IQ4_NL and IQ3_S (which read the standard blocks) */
int ns_ncs_mmvq_ids_supported(int type, int64_t n_in);
int ns_ncs_mmvq_ids(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* ids, const int32_t* cols, int64_t entries, const void* x_split,
                    int64_t ncols, float* y, int64_t n_in, int64_t n_out);

/* Weights to half for a prompt pass's GEMMs: n values (a multiple of 256) of a stored matrix into dst. Covers Q8_0,
 * Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ3_S, IQ4_XS, MXFP4 */
int ns_ncs_dequant_f16_supported(int type);
int ns_ncs_dequant_f16(ns_gpu* g, int type, const void* src, int64_t n, uint16_t* dst);

/* The prompt pass's routed experts on XMX (moe.cpp): tiles [ntiles][3] = (expert, first row, rows - at most
 * ns_ncs_moe_tile_rows()) over x [rows][n_in] half in expert order (readable to the last tile's first row + the tile
 * rows); the expert's matrix (base + expert * stride, n_out rows of n_in in its blocks) decoded 32 inputs at a time
 * into local memory. Out: y [rows][n_out] float, or (y_relu2_half not null) relu(limit tanh(v / limit))^2 as half there
 * (limit <= 0: relu(v)^2). Covers Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS (n_in a multiple of 256), Q8_0, MXFP4 */
int ns_ncs_moe_tile_rows(void);
int ns_ncs_moe_gemm_supported(int type, int64_t n_in);
int ns_ncs_moe_gemm(ns_gpu* g, int type, const void* base, int64_t stride, const int32_t* tiles, int64_t ntiles, const void* x, int64_t n_in, int64_t n_out,
                    float* y, void* y_relu2_half, float limit);

#ifdef __cplusplus
}
#endif
#endif
