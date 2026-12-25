/* silo.h: the museglimmer engine's silo - kernels tuned for Muse Glimmer 30B (Q8_0; Q4_K and Q6_K: kq.cpp), in their own
 * library (dist/silo/libnextsycl-museglimmer.so, opened by the engine at load; without it the engine uses the shared
 * ones). A Q8_0 matrix is repacked once at load into its quants and its scales apart (lossless): 34-byte blocks leave
 * the quants 2-byte aligned, the repacked rows are 16-byte loads. */
#ifndef NS_MG_SILO_H
#define NS_MG_SILO_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* A repacked Q8_0 matrix [rows, n_in] (n_in a multiple of 32): its quants [rows][n_in] int8, then (from
 * ns_mg_q8r_scales_at) its scales [rows][n_in / 32] half */
size_t ns_mg_q8r_bytes(int64_t rows, int64_t n_in);
size_t ns_mg_q8r_scales_at(int64_t rows, int64_t n_in);
int ns_mg_q8r_pack(ns_gpu* g, const void* q8_0, int64_t rows, int64_t n_in, void* dst);
/* Float rows [rows, n_in] quantized into that layout (Q8_0's rounding): the DFlash drafter's K-quant matrices, so its
 * 16-row passes take the products below */
int ns_mg_q8r_from_f32(ns_gpu* g, const float* x, int64_t rows, int64_t n_in, void* dst);
/* Activations of a decode pass (1..16 columns) quantized for the XMX products: each 32 by amax / 127 (rounded as
 * ggml's Q8_1 does), block b's quants at b x 512 bytes - word w (quants 4w .. 4w + 3) of column c at w x 64 + c x 4: the
 * packed int8 B operand - then the scales [n_in / 32][16] float, then the blocks' sums [n_in / 32][16] float (scale x its quants' sum: a K-quant's
 * minimum against them) - of x = a (op 0), a * sigmoid(b) (op 1: the attention's
 * gate), silu(a) * b (op 2: SwiGLU); a and b [ncols, n_in] */
size_t ns_mg_xq_bytes(int64_t n_in, int64_t ncols);
int ns_mg_xq(ns_gpu* g, const float* a, const float* b, int op, void* xq, int64_t n_in, int64_t ncols);
/* RMS norm straight to that layout (decode rows, at most 16): x [rows, C] / rms(x) * w, its quants into xq (y nullable: the
 * normed rows too) */
int ns_mg_rms_xq(ns_gpu* g, const float* x, const float* w, float* y, void* xq, int64_t rows, int64_t C, float eps);
/* A post norm into the residual, then the next norm straight to the split Q8 layout (decode rows): x [rows, C] +=
 * out / rms(out) * wp (eps ep), then xq = (x / rms(x) * wn) quantized (eps en) - one launch for the two */
int ns_mg_post_rms_xq(ns_gpu* g, const float* out, const float* wp, float ep, float* x, const float* wn, float en, void* xq, int64_t rows, int64_t C);
/* Decode products on XMX: y [ncols, n_out] = W [n_out, n_in] . x (ns_mg_xq), ncols 1..32 (a verify pass; 17..32: one
 * work-group both groups of 16), n_out a multiple of 8; a column's sums the same however many columns; W repacked: its quants wq [n_out][n_in]
 * and scales ws [n_out][n_in / 32] (a repacked matrix's rows r0.. are wq + r0 n_in, ws + r0 n_in / 32) */
int ns_mg_mmvq(ns_gpu* g, const void* wq, const void* ws, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
/* the same with the products of before (17..32 columns: neighbouring work-groups each 16), for checking their bits */
int ns_mg_mmvq_ref(ns_gpu* g, const void* wq, const void* ws, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
/* Prompt attention (attn.cpp; the engine's own is ns_mg_attn): flash attention on XMX. out [T, Hq x 128] = softmax(q
 * k^T / sqrt(128)) v for rows q [T, Hq x 128] at positions p0.., causal, within the window (win <= 0: all), against
 * the ring caches [Hkv][cap][128] (slot pos % cap). Covers more than 16 rows, heads of 128, 16 query heads a key head */
int ns_mg_attn_prompt_supported(int64_t T, int64_t Hq, int64_t Hkv, int64_t D);
int ns_mg_attn_prompt(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                      int64_t win, float* out);
/* Decode attention (attn.cpp: the same flash kernel in its split form): 1..16 rows (a verify pass's) at positions
 * p0.., causal, within the window, the keys cut at absolute positions over ~512 work-groups, merged through `scratch`
 * (ns_mg_attn_decode_scratch floats); a row's result the same whatever rows share its pass */
int ns_mg_attn_decode_supported(int64_t T, int64_t Hq, int64_t Hkv, int64_t D);
int64_t ns_mg_attn_decode_scratch(int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, int64_t win);
int ns_mg_attn_decode(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                      int64_t win, float* out, float* scratch);
/* The DFlash drafter's block attention (the same kernel, not causal: every row sees to the block's last; 4 query heads a
 * key head), split over the keys and merged through `scratch` (ns_mg_attn_block_scratch floats) */
int64_t ns_mg_attn_block_scratch(int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, int64_t win);
int ns_mg_attn_block(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                     int64_t win, float* out, float* scratch);
/* K-quant matrices (kq.cpp; type: ggml's code, 12 Q4_K or 14 Q6_K; n_in a multiple of 256) repacked a row at a time,
 * losslessly: row r at r x ns_mg_kr_row_bytes (16-byte aligned, so rows r0.. are a view); raw: the GGUF blocks */
int ns_mg_kr_supported(int type, int64_t n_in);
size_t ns_mg_kr_row_bytes(int type, int64_t n_in);
int ns_mg_kr_pack(ns_gpu* g, int type, const void* raw, int64_t rows, int64_t n_in, void* dst);
/* Their decode products on XMX, as ns_mg_mmvq: y [ncols, n_out] = W . x (ns_mg_xq), ncols 1..32, n_out a multiple of 16;
 * a column's sums the same however many columns (each lane's weight row decoded in its registers straight to the DPAS) */
int ns_mg_kr_mmvq(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
/* the same through the reference kernel (the weights unpacked to a tile in local memory: kmmvq), for checking the
 * default's bits (each lane's row decoded in its registers straight to the DPAS: kfrag; NS_MG_KQ_FRAG=0 the reference) */
int ns_mg_kr_mmvq_ref(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
/* Repacked K-quant rows expanded to half (a prompt pass's GEMMs): dst [rows, n_in] */
int ns_mg_kr_f16(ns_gpu* g, int type, const void* w, int64_t rows, int64_t n_in, uint16_t* dst);
/* Repacked Q8_0 rows expanded to half (a prompt pass's GEMMs): dst [rows, n_in] */
int ns_mg_q8r_f16(ns_gpu* g, const void* wq, const void* ws, int64_t rows, int64_t n_in, uint16_t* dst);

/* ---- TurboQuant caches (tq.cpp; crates/kvquant, docs/kv-quant.md) for the full-attention layers ---- */
/* a cached row of d values at `bits`: d bits / 8 bytes of codes, then the float32 scale (the crate's row_bytes) */
int64_t ns_mg_tq_row_bytes(int64_t d, int bits);
/* whether the kernels below take keys at kb and values at vb bits */
int ns_mg_tq_supported(int kb, int vb);
/* k, v [T, Hkv, 128] (float, as cached) rotated, coded and scaled into the caches [Hkv, cap, row] at positions p0..
 * (slot = position % cap); ktab / vtab the crate's tables (signs, centroids, bounds) of the keys' / values' role; kmu
 * (nullable) [Hkv, 128]: each key head's mean, taken from the keys first (centring: without a sink the softmax ignores
 * the constant q . mean it takes from a row's scores) */
int ns_mg_tq_store(ns_gpu* g, int kb, int vb, const float* k, const float* v, const float* kmu, int64_t T, int64_t Hkv, int64_t cap, int64_t p0,
                   const float* ktab, const float* vtab, void* kc, void* vc);
/* n vectors of 128 in place: rotated (y = H D x / sqrt(128)) or back (inverse) by a table's signs */
int ns_mg_tq_rotate(ns_gpu* g, float* x, int64_t n, const float* tab, int inverse);
/* ns_mg_attn_prompt / ns_mg_attn_decode over the quantized caches (the same rows, splits and scratch): q rotated by the
 * keys' table already, out in the values' rotated space (ns_mg_tq_rotate both) */
int ns_mg_tq_attn_prompt(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap,
                         int64_t p0, int64_t win, float* out, const float* ktab, const float* vtab);
int ns_mg_tq_attn_decode(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap,
                         int64_t p0, int64_t win, float* out, float* scratch, const float* ktab, const float* vtab);

/* ---- Draft trees (tree.cpp; the engine's tree.rs): a verify pass over a tree of drafted tokens. Node r of T (at most 32)
 * is row r of the pass, its keys and values at slot p0 + r, its position p0 + dep[r]; `tree` (on the device) holds [32]
 * depths, then [32][32] ancestors (node r's ancestor at depth k, for k <= dep[r]; its own index at its depth), parents
 * before their children. More than 16 rows: the activations' layout (ns_mg_xq) is two groups of 16 columns, and the
 * decode products above take up to 32 columns. ---- */
/* q / k norms and rotations as mg.h's ns_mg_qk_norm_rope, row t at position p0 + dep[t] (dep on the device) */
int ns_mg_tree_rope(ns_gpu* g, const float* x, int64_t xs, float* y, int64_t ys, int64_t T, int64_t H, int64_t D, const float* w, float eps, int rope,
                    float theta, int64_t p0, const int32_t* dep);
/* ns_mg_attn_decode over a tree's nodes: node r sees the context's keys and its ancestors' in place of positions p0 ..
 * p0 + dep[r] (a node's result its one-row pass's at its position, bit for bit); dep: the depths in host memory (the
 * splits), tree: the table on the device; scratch: ns_mg_attn_tree_scratch floats */
int64_t ns_mg_attn_tree_scratch(int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0, int64_t win, const int32_t* dep);
int ns_mg_attn_tree(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                    int64_t win, float* out, float* scratch, const int32_t* dep, const int32_t* tree);
/* the same over TurboQuant caches (as ns_mg_tq_attn_decode: q rotated already, out in the values' rotated space) */
int ns_mg_tq_attn_tree(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap,
                       int64_t p0, int64_t win, float* out, float* scratch, const float* ktab, const float* vtab, const int32_t* dep, const int32_t* tree);
/* the two above as before round 4: the bits the defaults must give, for checking them (`llm kernels`). The defaults
 * (round 4, attn.cpp tree_flash<true>) run a long pass's splits before the one holding p0 on a form of the kernel with
 * the tree's tail compiled out (a kernel holding it ran ~40% slower even where the tail never runs), the line test a row
 * a work-item and the rows' positions read once; NS_MG_ATTN_TREE=ref makes the defaults these */
int ns_mg_attn_tree_ref(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                        int64_t win, float* out, float* scratch, const int32_t* dep, const int32_t* tree);
int ns_mg_tq_attn_tree_ref(ns_gpu* g, int kb, int vb, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                           int64_t cap, int64_t p0, int64_t win, float* out, float* scratch, const float* ktab, const float* vtab, const int32_t* dep,
                           const int32_t* tree);/* the accepted path's rows moved down: path[0..m] ascending (path[0] = 0), row (p0 + path[i]) % cap to (p0 + i) % cap
 * in each of `heads` heads of the key and value caches ([heads][cap] rows of kb / vb bytes); path on the device */
int ns_mg_keep_path(ns_gpu* g, void* kc, void* vc, int64_t heads, int64_t cap, int64_t kb, int64_t vb, int64_t p0, const int32_t* path, int64_t m);
/* each row's 256 largest values (x [T][n]) and their indices, in order: a larger value first, then a lower index */
int ns_mg_top256(ns_gpu* g, const float* x, int32_t* ids, float* vals, int64_t T, int64_t n);
/* ---- Joined small kernels of a decode or verify pass (fuse.cpp; the same bits as the launches they join) ---- */
/* the q and k norms with their rotations (ns_mg_qk_norm_rope; a row at position p0 + dep[t] when dep, on the device, is
 * given, else p0 + t) of rows y [T][ys] holding q [Hq x D], k [Hkv x D], v [Hkv x D] from column 0 (the stacked product's,
 * read in place): q into qo [T][Hq x D], k into ko and v into vo [T][Hkv x D] (each nullable), and the keys and values as
 * halves into the ring caches kc / vc [Hkv][cap][D] at slot (p0 + t) % cap (ns_mg_kv_store; nullable: not stored) */
int ns_mg_qkv_rope(ns_gpu* g, const float* y, int64_t ys, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, const float* qw, const float* kw, float eps,
                   int rope, float theta, int64_t p0, const int32_t* dep, float* qo, float* ko, float* vo, void* kc, void* vc, int64_t cap);
/* ns_mg_xq of strided rows: column c of a at a + c x as, of b at b + c x bs */
int ns_mg_xq_s(ns_gpu* g, const float* a, int64_t as, const float* b, int64_t bs, int op, void* xq, int64_t n_in, int64_t ncols);
/* ns_mg_post_rms_xq with a row's elements held in registers and local memory (C at most 8192): the same bits */
int ns_mg_post_rms_xq_r(ns_gpu* g, const float* out, const float* wp, float ep, float* x, const float* wn, float en, void* xq, int64_t rows, int64_t C);
/* each row's 16 largest values (x [T][n]) - their positions in ascending order, ties at the 16th value by the lower
 * position, as ns_topk selects them - and the values at those positions (ns_mg_pick's); scratch ns_mg_top16_scratch bytes */
size_t ns_mg_top16_scratch(int64_t T);
int ns_mg_top16(ns_gpu* g, const float* x, int32_t* ids, float* vals, int64_t T, int64_t n, void* scratch);

#ifdef __cplusplus
}
#endif
#endif
