/* silo.h: the H3 video engine's silo (dist/silo/libnextsycl-h3.so), bound by video/h3/src/silo.rs:
 *  - the kernels of Open-H3-Regenerate-2K's fast video decoder (crates/h3/src/fastvae.rs) that the shared diffusion
 *    kernels do not have - the shifted-window attention as variable-length sequences (Intel's ARK prefill kernel on
 *    sycl-tla, bfloat16, heads of 64), the per-block global tokens' attention over a whole block (a split-key pass with
 *    running softmax state), and an indexed row copy (the window order in and out); without the silo the regen2k job
 *    decodes with the full H3 decoder;
 *  - MPEG-Diffusion's gather for the two-track steps (crates/h3/src/mpeg.rs), opened when a model card turns the
 *    two-track mode on (H3_MPEG); without it (or with NS_SILO=0) those steps copy one row at a time;
 *  - the MoE MLP's router scores and its experts' rows added back (crates/h3/src/moe.rs, the minimax-h3-moe cards), with
 *    the gather; without them the MoE scores on the shared linear (bfloat16) and moves rows a run at a time.
 * Built apart from the kind's library with sycl-tla's flags (kernels/build.sh: the silo's tla/ sources, all of them -
 * tla/fastvae.cpp, tla/gather.cpp), so it does not use the shared part's ns_gpu: calls take the GPU's SYCL queue
 * (nextsycl-core's Gpu::queue) and say why they failed in ns_video_h3_silo_error(). Every call is queued on that queue
 * and does not wait; 0, or -1 with the reason. */
#ifndef NS_VIDEO_H3_SILO_H
#define NS_VIDEO_H3_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* ns_video_h3_silo_error(void);

/* Whether the silo's kernels run on this queue's GPU (1: compiled ahead for Xe2, the B70 / B65's matrix engines and 2-D
 * block loads) or the engine must decode with the full H3 decoder (0) */
int ns_video_h3_silo_supported(void* queue);

/* Indexed row copy of 16-bit elements: dst row (didx ? didx[i] : i) = src row (sidx ? sidx[i] : i), i < n, `width`
 * elements a row, rows `sstride` / `dstride` elements apart. width a multiple of 8 and both strides too (16-byte moves). */
int ns_video_h3_silo_rows(void* queue, const void* src, int64_t sstride, const int32_t* sidx, void* dst, int64_t dstride,
                          const int32_t* didx, int64_t n, int64_t width);

/* Attention over `seqs` independent sequences of different lengths, bfloat16, heads of 64, no mask:
 * sequence b's queries are rows [cu_q[b], cu_q[b + 1]) of q and out, its keys and values rows [cu_k[b], cu_k[b + 1])
 * of k and v; every row H * 64 values. cu_q, cu_k, cu_zero: device int32 [seqs + 1] (cu_zero all zeros); max_q, max_k:
 * the longest sequence's; total_q, total_k: cu_q[seqs], cu_k[seqs]. softmax(q k^T / 8) v. */
int ns_video_h3_silo_varlen(void* queue, const void* q, const void* k, const void* v, void* out, int64_t seqs, const int32_t* cu_q,
                            const int32_t* cu_k, const int32_t* cu_zero, int64_t max_q, int64_t max_k, int64_t total_q, int64_t total_k,
                            int64_t H);

/* The running state of S query rows' attention over keys given a part at a time: float [H, S, 66] - the scores' max, the
 * sum of their exponentials, the unnormalized output (64). init: max -inf, the rest 0 (count = H * S). */
int ns_video_h3_silo_glob_init(void* queue, float* state, int64_t count);

/* S <= 8 query rows qg (bfloat16, rows `qs` elements apart, H heads of 64 each) over n more keys and values k, v (rows
 * `kvs` elements apart): the state updated as if those keys had been part of one softmax with the ones before.
 * scratch: float, at least H * S * ceil(n / 256) * 66. */
int ns_video_h3_silo_glob(void* queue, const void* qg, int64_t qs, const void* k, const void* v, int64_t kvs, int64_t n, int64_t H,
                          int64_t S, float* state, float* scratch, int64_t scratch_floats);

/* The state's result: out row s (bfloat16, rows `os` elements apart) = acc / sum, H heads of 64 */
int ns_video_h3_silo_glob_out(void* queue, const float* state, int64_t H, int64_t S, void* out, int64_t os);

/* Whether `causal` takes these heads (1): heads of 128, hq a multiple of hkv */
int ns_video_h3_silo_causal_supported(int64_t hq, int64_t hkv, int64_t d);

/* Causal attention with grouped heads for the text encoder (crates/h3/src/te.rs: Qwen3-VL 32B, 64 query / 8 key-value
 * heads of 128), half precision: out row i, head h = softmax(q_i,h k_j,g^T / sqrt(D)) v_j,g over keys j <= i, g = h / (hq /
 * hkv). q rows `qs` elements apart, k and v rows `kvs` apart, out rows `os` apart. ARK's half prefill kernel on sycl-tla,
 * its causal form. */
int ns_video_h3_silo_causal(void* queue, const void* q, const void* k, const void* v, void* out, int64_t L, int64_t Hq, int64_t Hkv,
                            int64_t D, int64_t qs, int64_t kvs, int64_t os);

/* The video encoder's padding (crates/h3/src/venc.rs), half precision, x [T, H, W, C] channels last, C a multiple of 8:
 * out [T + front, H + top + bottom, W + left + right, C] with zeros in front along T and the spatial border reflected
 * (PyTorch's "reflect"). With weight (float32 [C]) and bias: x first through GroupNorm (G groups, statistics per frame
 * over its H W voxels and the group's channels) and SiLU, as nsd_group_norm_silu; scratch: float, at least
 * norm_pad_scratch(T, C, G). weight NULL: the padding alone. */
int64_t ns_video_h3_silo_norm_pad_scratch(int64_t T, int64_t C, int64_t G);
int ns_video_h3_silo_norm_pad(void* queue, const void* x, int64_t T, int64_t H, int64_t W, int64_t C, int64_t G, const float* weight,
                              const float* bias, float eps, float* scratch, int64_t scratch_floats, int64_t front, int64_t top,
                              int64_t bottom, int64_t left, int64_t right, void* out);

/* A LoRA merged into an int8 ConvRot matrix (crates/h3/src/dit.rs `merge`), in place: w int8 [N, K] with scale float32
 * [N] (W = (w s) H per 256 features) plus delta bfloat16 [N, K] (the LoRAs' B (A H): already in the rotated basis),
 * quantized again a row at a time: s' = max|w s + delta| / 127, w' = round((w s + delta) / s'). */
int ns_video_h3_silo_requant(void* queue, int8_t* w, float* scale, const void* delta, int64_t N, int64_t K);

/* Whether `gather` takes these sizes (1): rows of `width` 16-bit values, width and both strides multiples of 8 (one
 * 16-byte load a work-item), all of them positive */
int ns_video_h3_silo_gather_supported(int64_t width, int64_t src_stride, int64_t dst_stride);

/* Rows of 16-bit values (bfloat16 or half: copied as bits) picked by index:
 *   dst[r * dst_stride + i] = src[idx[r] * src_stride + i]      r < rows, i < width
 * idx int32 [rows] in device memory; a row whose index is outside [0, src_rows) is left as it was (never read past
 * src). src and dst 16-byte aligned. How the two-track attention assembles the full-resolution queries' keys and
 * values from the qkv buffer (rows of 3 H D, k at H D, v at 2 H D) without one copy a row. */
int ns_video_h3_silo_gather(void* queue, void* dst, int64_t dst_stride, const void* src, int64_t src_stride, const int32_t* idx, int64_t rows,
                            int64_t width, int64_t src_rows);

/* The MoE MLP of MiniMax H3's Agnes shared + 8 routed experts conversion (crates/h3/src/moe.rs, tla/moe.cpp; the rows
 * reach the experts through `gather` above). */
enum { ns_video_h3_silo_moe_max_experts = 16 };

/* Whether the MoE kernels take these sizes (1): rows of `width` values, width a multiple of 8, 1 to 16 experts */
int ns_video_h3_silo_moe_supported(int64_t width, int64_t experts);

/* The router's scores in float32: out[r * E + e] = sum_k h[r, k] router[e, k], h bfloat16 [S, C], router float32 [E, C],
 * out float32 [S, E]. (The reference scores normalize(h) @ router^T: a positive factor a row, which never changes the
 * row's highest score - the expert it takes.) */
int ns_video_h3_silo_moe_logits(void* queue, const void* h, int64_t S, int64_t C, const float* router, int64_t E, float* out);

/* The routed experts' rows added back in token order, bfloat16 (the sum in float32, rounded to nearest even):
 *   dst[didx[i] * dst_stride + c] += src[sidx[i] * src_stride + c]      i < n, c < width
 * didx, sidx int32 [n] in device memory, didx without repeats (each token takes one expert); a pair with an index
 * outside [0, dst_rows) or [0, src_rows) is skipped. */
int ns_video_h3_silo_moe_scatter_add(void* queue, void* dst, int64_t dst_stride, const int32_t* didx, const void* src, int64_t src_stride,
                                     const int32_t* sidx, int64_t n, int64_t width, int64_t dst_rows, int64_t src_rows);

#ifdef __cplusplus
}
#endif
#endif
