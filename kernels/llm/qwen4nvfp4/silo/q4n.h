/* q4n.h: the products of Basalt's NVFP4 pack of Qwen4-35B-A3B (dist/silo/libnextsycl-qwen4nvfp4.so), opened by the qwen4 engine
 * (llm/qwen4) for a `.basalt` file; without it (or with NS_SILO=0 / NS_Q4N=0) the engine expands the pack's matrices to half
 * and multiplies them with the shared GEMMs. Everything that is not a product of a stored matrix (attention, indexer, router,
 * norms, graphs) stays the qwen4 silo's (kernels/llm/qwen4/silo).
 *
 * The method is Basalt's (Jesús Gulfo's Basalt and its ROCm fork, dardeaw/basalt-rocm; both MIT; read, not copied): NVFP4 has a
 * UE4M3 scale every 16 values, which a matrix unit cannot apply in the middle of a sum. A code times its scale has at most
 * 6 significant bits, so it is exact in a wider small float: fold the scale into the weight and let the matrix unit add
 * across the groups. On RDNA4 the wider float is E4M3 (FP8 WMMA); Xe2's XMX has no FP8, so it is half here, with 16-bit
 * activations. A product of half and half is exact in the systolic array's float32 accumulators' input, so the only rounding
 * is the activations' to half and the sums'. The pack's other matrices have one scale a row: int8 and E4M3 codes are exact
 * in half too, so the array runs the whole row and the scale multiplies its sum once.
 *
 * Every matrix is repacked at load, value for value, into tiles of 16 output rows: the codes of 16 rows x 16 inputs lie as
 * the array's packed B operand wants them (input pairs), so a thread streams one contiguous run and widens it in registers -
 * no gathers, no tables, no local memory. A result does not depend on how many rows share a launch: each activation row is
 * one row of a DPAS, its sums taken in the same order at any width (what exact draft verification rests on). */
#ifndef NS_Q4N_H
#define NS_Q4N_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* the forms: int8 rows, E4M3 rows, half rows (a few BF16 rows made half by a power of two a row), NVFP4 blocks, Q2_0 blocks */
#define Q4N_I8 24
#define Q4N_E4M3 1043
#define Q4N_F16 1
#define Q4N_NVFP4 40
#define Q4N_Q2_0 42

/* the rows a few-row launch takes (decode and verify passes) */
#define Q4N_FEW 32

/* 1 when the matrices of `form` with `cols` inputs are taken: whole tiles of 64 inputs */
int ns_q4n_supported(int form, int64_t rows, int64_t cols);
/* the bytes of a repacked matrix (rows rounded up to 16) */
size_t ns_q4n_packed_bytes(int form, int64_t rows, int64_t cols);
/* raw (the file's bytes: codes [rows][cols], or the rows' blocks) -> dst, `count` matrices `raw_stride` / `dst_stride` bytes
 * apart; the same values (NVFP4's -0 becomes +0, a NaN scale 0x7F becomes 0) */
int ns_q4n_pack(ns_gpu* g, int form, const void* raw, int64_t raw_stride, int64_t rows, int64_t cols, void* dst, int64_t dst_stride, int64_t count);
/* a repacked matrix's values as float32 [rows][cols], without its row or matrix scales: the check of the repacking (written
 * apart from the products' decoders) */
int ns_q4n_unpack_f32(ns_gpu* g, int form, const void* w, int64_t rows, int64_t cols, float* out);

/* the same values as float32 [rows][cols] through the products' own decoders (the halves they give the matrix unit, times the
 * power of two their results are multiplied by): bit for bit ns_q4n_unpack_f32's */
int ns_q4n_decode_f32(ns_gpu* g, int form, const void* w, int64_t rows, int64_t cols, float* out);

/* A matrix of a product: codes w (repacked), a float32 scale a row s, results y [t][ys] (rows of them written); post: 0 the
 * product, 1 silu(product / 4), 2 product / 4 (the hyper-connections' mean over 4 streams) */
typedef struct {
    const void* w;
    const float* s;
    float* y;
    int64_t ys;
    int32_t form;
    int32_t rows;
    int32_t post;
    int32_t pad;
} ns_q4n_seg;

/* y_i [t] = W_i . x for up to 4 matrices over the same rows (t <= Q4N_FEW), one launch: up to 8 rows from x [t][xs] (xa null),
 * more from their row tiles xa (ns_q4n_rowtiles; x unused) - the same bits a row */
int ns_q4n_mv(ns_gpu* g, int nseg, const ns_q4n_seg* segs, const float* x, int64_t xs, const void* xa, int64_t cols, int64_t t);
/* the hyper-connections' second half in one launch: mixed [t][N] = mean over the 4 streams of xn [t][4][N] x sigmoid(U . lo), U the
 * up matrix [4 N][R] (E4M3 rows, scales s), lo [t][R] (more than 8 rows: their row tiles la) */
int ns_q4n_hc_upmix(ns_gpu* g, const void* up, const float* s, const float* lo, const void* la, const float* xn, float* mixed, int64_t R, int64_t N, int64_t t);

/* ---- the routed experts: a layer's 256 blobs `stride` bytes apart (gate, up at up_off, down at down_off, each repacked), tails
 * [256][4] float32 {s_gate, s_up, s_down, -} ---- */
/* a few-row pass's distinct experts: uni [1 + K x 10]: the entries, then (expert, slots n <= 8, the slots) each */
int ns_q4n_experts_index(ns_gpu* g, const int32_t* ids, int64_t K, int32_t* uni);
/* h [slot][ff] half = silu(gate . x) (up . x) for K slots: slot k's expert ids[k], its row k / xdiv of x [.][n]; uni: the entries
 * (each expert's weights read once for its slots), null for a one-row pass */
int ns_q4n_experts_gu(ns_gpu* g, int form, const void* base, int64_t stride, int64_t up_off, const float* tails, const int32_t* ids, const int32_t* uni,
                      const float* x, int64_t xdiv, void* h, int64_t n, int64_t ff, int64_t K);
/* ys [slot][n] = down . h [slot] */
int ns_q4n_experts_down(ns_gpu* g, int form, const void* base, int64_t stride, int64_t down_off, const float* tails, const int32_t* ids, const int32_t* uni,
                        const void* h, float* ys, int64_t n, int64_t ff, int64_t K);

/* ---- a prompt pass ----
 * Activations as "row tiles": rows 8 at a time, [rows / 8][cols / 16][8][16] half - a DPAS's A operand is 256 consecutive bytes. */
/* xa = x [t][xs] as row tiles (rows idx[r] when idx is not null, a negative one zeros), rows rounded up to 8 */
int ns_q4n_rowtiles(ns_gpu* g, const float* x, int64_t xs, const int32_t* idx, int64_t t, int64_t cols, void* xa);
/* ns_q4n_mv's products for the t rows of xa */
int ns_q4n_gemm(ns_gpu* g, int nseg, const ns_q4n_seg* segs, const void* xa, int64_t cols, int64_t t);
/* The int8-row products with int8 activations instead (coarser: a scale every 256 inputs of a row; NS_Q4N_A8): xa = x [t][xs] as int8
 * row tiles [rows / 8][cols / 32][8][32], sx [rows / 8][cols / 256][8] their scales (rows rounded up to 8), and the products */
int ns_q4n_rowtiles_i8(ns_gpu* g, const float* x, int64_t xs, int64_t t, int64_t cols, void* xa, float* sx);
int ns_q4n_gemm_i8(ns_gpu* g, int nseg, const ns_q4n_seg* segs, const void* xa, const float* sx, int64_t cols, int64_t t);
/* the hyper-connections of a prompt pass: R [t][S][N] += blk [t][N] x 2 sigmoid(inj [t][S]) (blk null: no update), then (xa not null)
 * xa = the row tiles of its streams' norm (each stream of a row over its RMS, x nw [S][N]): [t rounded up to 8][S N] */
int ns_q4n_phc_norm(ns_gpu* g, float* R, const float* blk, const float* inj, const float* nw, void* xa, int64_t t, int64_t S, int64_t N, float eps);
/* mixed [t][N] = mean over the streams of xn x sigmoid(U . silu(D . xn / 4)), inj [t][S] = I . xn / 4, xn the row tiles above; la: room
 * for t rounded up to 32 rows of R half; the segs' y unused (inject null: the final mixer) */
int ns_q4n_phc_mix(ns_gpu* g, const ns_q4n_seg* down, const ns_q4n_seg* inject, const ns_q4n_seg* up, const void* xa, void* la, float* inj, float* mixed, int64_t t, int64_t S,
                   int64_t N, int64_t R);
/* the rows a tile of the grouped experts takes at most */
int ns_q4n_tile_rows(void);
/* tiles [ntiles][3] = (expert, first row / 8, rows) over xa (each expert's rows from a multiple of 8): ha = the row tiles of
 * silu(gate . x) (up . x) */
int ns_q4n_pexperts_gu(ns_gpu* g, int form, const void* base, int64_t stride, int64_t up_off, const float* tails, const int32_t* tiles, int64_t ntiles,
                       const void* xa, void* ha, int64_t n, int64_t ff);
/* ys [out_rows[r]][n] half = down . ha row r (out_rows negative: a padding row, not written) */
int ns_q4n_pexperts_down(ns_gpu* g, int form, const void* base, int64_t stride, int64_t down_off, const float* tails, const int32_t* tiles, int64_t ntiles,
                         const void* ha, const int32_t* out_rows, void* ys, int64_t n, int64_t ff);
/* out [t][n] = sum over k of w [t][K] ys [t K + k][n] */
int ns_q4n_pcombine(ns_gpu* g, const void* ys, const float* w, float* out, int64_t t, int64_t K, int64_t n);

#ifdef __cplusplus
}
#endif
#endif
