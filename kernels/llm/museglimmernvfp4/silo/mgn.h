/* mgn.h: the products of Basalt's NVFP4 pack of Muse Glimmer 1.5 30B (dist/silo/libnextsycl-museglimmernvfp4.so), opened by the
 * museglimmer engine (llm/museglimmer) for a `.basalt` file; without it (or with NS_SILO=0 / NS_MGN=0) the engine expands the
 * pack's matrices to half and multiplies them with the shared GEMM. What is not a product of a stored matrix or the
 * activations made for one (decode and tree attention, caches, rotations, draft trees) stays the museglimmer silo's, but for a prompt's
 * attention (pattn.cpp).
 *
 * The method is Basalt's (Jesús Gulfo's Basalt and its ROCm fork, dardeaw/basalt-rocm; both MIT; read, not copied): NVFP4 has a
 * UE4M3 scale every 16 values, which a matrix unit cannot apply in the middle of a sum. A code times its scale has at most 6
 * significant bits, so it is exact in a wider small float: fold the scale into the weight and let the matrix unit add across the
 * groups. RDNA4's wider float is E4M3 (FP8 WMMA); Xe2's XMX has no FP8, so it is half here, with half activations (what
 * kernels/llm/qwen4nvfp4 does; this silo is its sibling for a dense model whose every matrix is NVFP4).
 *
 * A matrix is repacked at load, value for value, into tiles of 16 output rows in the order the unit's packed B operand wants
 * them, so a thread streams one contiguous run and widens it in registers - no gathers, no tables, no local memory. An activation
 * row is one row of a DPAS, its sums taken in the same order at any width: its result has the same bits however many rows share
 * the launch (what exact draft verification rests on).
 *
 * A prompt pass (more than MGN_FEW rows) has a second form, W8A8: the folded weights rounded to int8 with a scale every 256 inputs
 * of a row (into a work buffer, a matrix at a time) and int8 activations with a scale every 256 inputs, which the unit multiplies
 * at twice half's rate. */
#ifndef NS_MGN_H
#define NS_MGN_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* the rows a few-row product takes (decode and verify passes) */
#define MGN_FEW 32
/* the inputs that share a scale in the int8 form */
#define MGN_BLOCK 256

/* 1 when matrices of this shape are taken: rows a multiple of 16, cols of 256, at most 65536 */
int ns_mgn_supported(int64_t rows, int64_t cols);
/* the bytes of a repacked matrix: 9 / 16 a value */
size_t ns_mgn_bytes(int64_t rows, int64_t cols);
/* dst: `rows` rows of the planes matrix `src` (Basalt's NVFP4_PLANES [src_rows][cols]: codes, then the scales in tiles of 128 rows x 4),
 * row r of dst its row map[r] (map on the device; null: row r); the same values (NVFP4's -0 becomes +0, a scale 0x7F, NaN, 0). They are
 * columns at_col.. of dst, a matrix of dst_cols (a matrix stored in blocks of columns: a call each) */
int ns_mgn_pack(ns_gpu* g, const void* src, int64_t src_rows, int64_t cols, const int32_t* map, int64_t rows, void* dst, int64_t dst_cols, int64_t at_col);
/* a repacked matrix's values as float32 [rows][cols], without its matrix scale: by plain scalar code (the check of the repacking) */
int ns_mgn_unpack_f32(ns_gpu* g, const void* w, int64_t rows, int64_t cols, float* out);
/* the same values through the products' own decoder: bit for bit ns_mgn_unpack_f32's */
int ns_mgn_decode_f32(ns_gpu* g, const void* w, int64_t rows, int64_t cols, float* out);
/* the same values as half rows [rows][cols] (a prompt pass's shared GEMM, exact) */
int ns_mgn_f16(ns_gpu* g, const void* w, int64_t rows, int64_t cols, uint16_t* out);

/* ---- activations ---- the forms a product takes them in, by `form`:
 *   MGN_TILES  half, 1..32 rows: tiles of 8 rows [cols / 16][8][16] one after another (up to 8 rows: one tile of 1, 2, 4 or 8), so a
 *              DPAS's A operand is consecutive bytes
 *   MGN_INT8   int8 tiles [t / 8][cols / 32][8][32] (each four inputs in the order 0, 2, 1, 3), then (ns_mgn_x_scales_at) the scales [t / 8][cols / 256][8] float32
 *   MGN_HALF   half rows [t][cols] */
#define MGN_TILES 0
#define MGN_INT8 1
#define MGN_HALF 2
size_t ns_mgn_x_bytes(int form, int64_t cols, int64_t t);
size_t ns_mgn_x_scales_at(int64_t cols, int64_t t);
/* xa = a (op 0), a * sigmoid(b) (op 1: the attention's gate), silu(a) * b (op 2: SwiGLU) of rows a [t][as], b [t][bs] */
int ns_mgn_x(ns_gpu* g, int form, const float* a, int64_t as, const float* b, int64_t bs, int op, void* xa, int64_t cols, int64_t t);
/* xa = x [t][C] / rms(x) * w */
int ns_mgn_rms_x(ns_gpu* g, int form, const float* x, const float* w, float eps, void* xa, int64_t t, int64_t C);
/* a post norm into the residual, then the next norm: x [t][C] += out / rms(out) * wp (eps ep), xa = x / rms(x) * wn (eps en) */
int ns_mgn_post_rms_x(ns_gpu* g, int form, const float* out, const float* wp, float ep, float* x, const float* wn, float en, void* xa, int64_t t, int64_t C);

/* ---- products ---- */
/* y [t][rows] = scale W . x for 1..32 rows as MGN_TILES; split: the threads a group of 16 rows' inputs are shared by (0: by cols) */
int ns_mgn_mv(ns_gpu* g, const void* w, float scale, const void* xa, float* y, int64_t cols, int64_t rows, int64_t t, int split);
/* SwiGLU of 1..32 rows in one launch: W is gate | up (rows: both), h = silu(gate . x) (up . x) as MGN_TILES of rows / 2 columns; split 1, 2, 4 or 8 */
int ns_mgn_gu(ns_gpu* g, const void* w, float scale, const void* xa, void* h, int64_t cols, int64_t rows, int64_t t, int split);
/* W rounded to int8: w8 [rows / 16][cols / 32][8 fours][16 rows][4: inputs 0, 2, 1, 3] int8, then (ns_mgn_w8_scales_at) a float32 scale every 256
 * inputs of a row [rows / 16][cols / 256][16], the matrix's scale in them */
size_t ns_mgn_w8_bytes(int64_t rows, int64_t cols);
size_t ns_mgn_w8_scales_at(int64_t rows, int64_t cols);
int ns_mgn_w8(ns_gpu* g, const void* w, float scale, int64_t rows, int64_t cols, void* w8);
/* y [t][ys] = W . x for the rows of an MGN_INT8 xa; act 1: W is gate | up (rows: both), y [t][rows / 2] = silu(gate . x) (up . x) */
int ns_mgn_gemm8(ns_gpu* g, const void* w8, const void* xa, float* y, int64_t ys, int64_t cols, int64_t rows, int64_t t, int act);

/* ---- a prompt pass's attention (pattn.cpp; more than MGN_FEW rows, heads of 128) ---- out [T][Hq x 128] = softmax(q k^T / sqrt(128)) v for rows q
 * [T][Hq x 128] at positions p0.., causal, within the window (win <= 0: all), against the ring caches (slot = position % cap): halves
 * [Hkv][cap][128], or with kcb / vcb (the roles' 256 centroids) TurboQuant rows at 8 bits [Hkv][cap][132] (q rotated already, out in the
 * values' rotated space); scratch: ns_mgn_pattn_scratch bytes */
int ns_mgn_pattn_supported(int64_t T, int64_t Hq, int64_t Hkv, int64_t D);
int64_t ns_mgn_pattn_scratch(int64_t T, int64_t Hq, int64_t Hkv, int64_t p0, int64_t win);
int ns_mgn_pattn(ns_gpu* g, const float* q, const void* kc, const void* vc, const float* kcb, const float* vcb, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap,
                 int64_t p0, int64_t win, float* out, void* scratch);

#ifdef __cplusplus
}
#endif
#endif
