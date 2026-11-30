/* silo.h: the llama engine's silo (dist/silo/libnextsycl-llama.so): decode passes (up to 8 rows) of a llama-architecture
 * model from its Q4_K / Q6_K blocks, and a prompt pass's weights expanded straight to half. Without the file (or NS_SILO=0)
 * the engine runs on the shared kernels (ns_mmvq, ns_dequant). Every call is queued on the GPU's queue and returns 0, or
 * -1 with the reason in ns_last_error(). A copy of the Janus-Pro picture engine's silo (kernels/image/janus/silo), plus
 * dequant_f16. */
#ifndef NS_LLM_LLAMA_SILO_H
#define NS_LLM_LLAMA_SILO_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Whether the products below take a matrix of ggml type `type` (12 Q4_K, 14 Q6_K) n_in wide (a multiple of 256) */
int ns_llm_llama_silo_supported(int type, int64_t n_in);

/* The activations' split Q8_1 layout the products read (qwen35's): a column's quants [ncols][n_in] int8 (16-byte aligned,
 * contiguous), then the 32-blocks' scales [ncols][n_in / 32] half, then each 16 quants' sum [ncols][n_in / 16] int16 */
size_t ns_llm_llama_silo_q8_bytes(int64_t n_in, int64_t ncols);
/* x [ncols, n_in] float32 -> the split layout xs (Q8_1's scale, rounding and finite clamp) */
int ns_llm_llama_silo_quantize(ns_gpu* g, const float* x, void* xs, int64_t n_in, int64_t ncols);
/* xs = the split layout of rms(x) * w for rows x [rows, C] float32 (C a multiple of 256) */
int ns_llm_llama_silo_rms_q8(ns_gpu* g, const float* x, const float* w, void* xs, int64_t rows, int64_t C, float eps);
/* xs = the split layout of silu(gate) * up, rows [rows, nf] at `stride` floats apart (gate and up may be one fused row:
 * up = gate + nf) */
int ns_llm_llama_silo_swiglu_q8(ns_gpu* g, const float* gate, const float* up, int64_t stride, void* xs, int64_t rows, int64_t nf);
/* y [ncols, n_out] (+)= W [n_out, n_in] . x (1..8 columns, the split layout); acc: add to y. W is the file's blocks of
 * `type` repacked at load (nb = n_out x n_in / 256 blocks, in the file's order), each field its own aligned array:
 *   Q4_K: qs [nb][128], then [nb][5] uint32: d | dmin << 16 (halfs), then for p = 0..3 the bytes scale(2p), scale(2p + 1),
 *         min(2p), min(2p + 1) (the 6-bit values unpacked)
 *   Q6_K: ql [nb][128], qh [nb][64], scales [nb][16] int8, d [nb] half */
int ns_llm_llama_silo_mmvq(ns_gpu* g, int type, const void* w, const void* xs, float* y, int64_t n_in, int64_t n_out, int64_t ncols, int acc);

/* A pass's rows by conversation: slot i's n[i] rows start at row r0[i] of the pass, at positions p0[i]..,
 * its key / value cache k[i] / v[i] half
 * [capacity][kv heads x head]. At most 8 slots, their rows contiguous and in order. */
typedef struct ns_llm_llama_slots {
    void* k[8];
    void* v[8];
    int32_t p0[8];
    int32_t n[8];
    int32_t r0[8];
    int32_t count;
} ns_llm_llama_slots;

/* The rotary embedding (llama.cpp's NORM form: adjacent pairs, base theta) on each row's q heads (in place) and k heads,
 * k and v stored as half at the row's position in its slot's cache. Rows of T: q [T, qstride], k [T, kstride], v [T, vstride]
 * float32 (hq / hk heads of d; q, k and v may be column blocks of one fused row) */
int ns_llm_llama_silo_rope_kv(ns_gpu* g, float* q, int64_t qstride, const float* k, int64_t kstride, const float* v, int64_t vstride, int64_t T, int64_t hq,
                                int64_t hk, int64_t d, float theta, const ns_llm_llama_slots* s);
/* Causal attention of 1..8 rows over their slots' caches (a row at position p reads keys 0..p): out [T, hq x d] float32
 * = softmax(q k^T / sqrt d) v, q rows `qstride` floats apart. The keys in chunks of 64 over work-groups (flash-decode),
 * merged through `scratch` (ns_llm_llama_silo_attn_scratch floats for positions below `cap`, the largest p0 + n a
 * replay may reach). d = 128 */
int64_t ns_llm_llama_silo_attn_scratch(int64_t T, int64_t hq, int64_t d, int64_t cap);
int ns_llm_llama_silo_attn(ns_gpu* g, const float* q, int64_t qstride, int64_t T, int64_t hq, int64_t hk, int64_t d, int64_t cap,
                             const ns_llm_llama_slots* s, float* out, float* scratch);

/* A prompt pass's weights to half for its GEMM (the shared path expands to float32, then half): n values (whole 256-blocks)
 * of a repacked Q4_K or Q6_K matrix (mmvq's layout) into dst */
int ns_llm_llama_silo_dequant_f16(ns_gpu* g, int type, const void* src, int64_t n, uint16_t* dst);

/* NS_PROFILE=gpu: each op's device time summed by op since the last report, printed (stderr) and reset */
int ns_llm_llama_silo_profile_report(ns_gpu* g, double* total_ms);

#ifdef __cplusplus
}
#endif
#endif
