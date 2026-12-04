/* mgs.h: Ming-3.0-tts's silo (dist/silo/libnextsycl-ming3.so): a latent frame's kernels on the GPU end to end - the language
 * model's decode step (an RMS norm read into the product before it, SwiGLU taken out of the gate / up product, the
 * rotary positions and the cache's store in one kernel, the attention reading its position from device memory), the flow
 * transformer's ten Euler steps (norm into the product, GELU out of it, rotary positions and the group's attention in
 * one kernel, the input rows, the final norm + projection + guided update in one kernel each) and the aggregator -
 * recorded once as SYCL command graphs and replayed, so the host queues a few launches a frame instead of about 1,300
 * kernels. Float32 activations, half weights, float32 caches. 0 or -1 (ns_last_error). */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when this silo's product takes these shapes: M rows 1, 2 or 6, K a multiple of 128 up to 8,192 (a normed input: at
 * most 2,048), N at least 1 */
int ns_mgs_supported(int64_t M, int64_t K, int64_t N);

/* gemv flags */
#define NS_MGS_ACC 1    /* out += x . W^T (a residual) instead of out = */
#define NS_MGS_NORM 2   /* each x row RMS-normed with norm_w (eps) first */
#define NS_MGS_SWIGLU 4 /* W is [gate; up] (N rows: N/2 each): out[m, n] = silu(gate_n . x) * (up_n . x), N/2 wide */
#define NS_MGS_GELU 8   /* out = gelu_tanh(x . W^T + bias) */

/* out[m] = x[m] . W^T + bias, m < M; W [N, K] half; out rows ldo apart */
int ns_mgs_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
                const float* norm_w, float eps);

/* The opt-in matrix-engine (DPAS) product (NS_MG3_XMX, NS_MG3_INT8): 1 when it takes these shapes (M 1..8, K a multiple of 128 up
 * to 8,192 - a normed input at most 2,048 - N a multiple of 8) */
int ns_mgs_xsupported(int64_t M, int64_t K, int64_t N);

/* out[m] (+)= x[m] . W^T + bias like ns_mgs_gemv (no SWIGLU) with the activations rounded to half (a precision change). wscale null: W half
 * [N, K]; else W int8 [N, K] with float scales wscale [N] (per output row). xs: a scratch of K * 32 bytes on the card (the packed half
 * activations; two launches: the activations, then the product) */
int ns_mgs_xgemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, const float* wscale, int64_t N, const float* bias, float* out, int64_t ldo,
                 int flags, const float* norm_w, float eps, void* xs);

/* W half [N, K] as per-row int8: wq [N, K], scales sc [N] (max |w| / 127) */
int ns_mgs_quant8(ns_gpu* g, const void* w, int64_t N, int64_t K, int8_t* wq, float* sc);

/* out[m, n] (+)= sum_k x[m, k] w[n, k] over any number of rows M, float32 inputs and sums, w half [N, K] (K a multiple of 32): the
 * language model's down projections over a prompt (their sums pass half precision's range) */
int ns_mgs_gemm_f32(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, float* out, int acc);

/* x [M, C] RMS-normed with w (eps) into out (not in place) */
int ns_mgs_rms(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* w, float eps, float* out);

/* The language model's attention row: the qkv row [Hq * 64 q, Hkv * 64 k, Hkv * 64 v] at the position *pos (device): q and k
 * rotated (rotate-half, inv_freq [32]), q into qrot, k and v stored at that position of the caches [Hkv, T, 64] */
int ns_mgs_rope_store(ns_gpu* g, const float* qkv, const int32_t* pos, int64_t Hq, int64_t Hkv, const float* inv_freq, float* qrot, float* kc, float* vc,
                      int64_t T);

/* That row's attention over the cache's keys 0..*pos: out [Hq * 64] */
int ns_mgs_attn1(ns_gpu* g, const float* qrot, const float* kc, const float* vc, int64_t T, int64_t Hq, int64_t Hkv, const int32_t* pos, float* out);

/* The flow transformer's attention: qkv [rows, 3 * H * 64] in groups of `group` rows (<= 4) that see each other, q and k rotated
 * at their place in the group (rotate-half, inv_freq [32]): out [rows, H * 64] */
int ns_mgs_dit_attn(ns_gpu* g, const float* qkv, int64_t rows, int64_t group, int64_t H, const float* inv_freq, float* out);

/* The flow's input rows [6, 1024] = [t + c, x_embedder(hist), x_embedder(y), tu, x_embedder(hist), x_embedder(y)]: xw half
 * [1024, 64] with xb float32 [1024], tm / cz / tu float32 [1024] */
int ns_mgs_flow_in(ns_gpu* g, const float* tm, const float* cz, const float* tu, const float* hist, const float* y, const void* xw, const float* xb,
                   float* out);

/* One Euler step: x [6, 1024] the blocks' output; rows 2 and 5 RMS-normed (nw, eps) and projected (fw half [64, 1024], fb [64]) to v and
 * the null branch's v; yout = yin + dt (vn + cfgp (v - vn)) (cfgp = cfg + 1) */
int ns_mgs_flow_out(ns_gpu* g, const float* x, const float* nw, float eps, const void* fw, const float* fb, const float* yin, float* yout, float cfgp,
                    float dt);

/* The aggregator's two rows [2, 1024] = [cls, x_embedder(y)] (xw half [1024, 64]) */
int ns_mgs_agg_in(ns_gpu* g, const float* cls, const float* y, const void* xw, const float* xb, float* out);

/* res[0..64] = y and hist = y */
int ns_mgs_finish(ns_gpu* g, const float* y, float* hist, float* res);

/* A SYCL command graph of the queue's work between begin and end (recorded, not run), replayed by launch */
int ns_mgs_graph_begin(ns_gpu* g, void** graph);
int ns_mgs_graph_end(ns_gpu* g, void* graph, void** exec);
int ns_mgs_graph_launch(ns_gpu* g, void* exec);
void ns_mgs_graph_free(void* exec);

#ifdef __cplusplus
}
#endif
