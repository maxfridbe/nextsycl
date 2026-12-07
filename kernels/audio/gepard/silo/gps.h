/* gps.h: Gepard's silo (dist/silo/libnextsycl-gepard.so): a frame's step on the GPU as one recorded SYCL command graph
 * (the frame embedding's tail, the 14 backbone layers, the heads), the step's kernels fused (an RMS norm read into the
 * product before it, SwiGLU taken out of the gate / up product, q / k norm + rotary positions + the cache's store in one
 * kernel), the position read from device memory so one recording serves every step of every request. Float32
 * activations, half weights, a half cache. 0 or -1 (ns_last_error). */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when this silo's kernels take these shapes: heads of `head` (256), `group` query heads a key head, products whose K is a
 * multiple of 256 */
int ns_gps_supported(int64_t head, int64_t group, int64_t k);

/* gemv flags */
#define NS_GPS_ACC 1    /* out += x . W^T (a residual) instead of out = */
#define NS_GPS_NORM 2   /* each x row RMS-normed with norm_w (eps) first (K <= 2,048) */
#define NS_GPS_SWIGLU 4 /* W is [gate; up] (N rows: N/2 each): out[m, n] = silu(gate_n . x) * (up_n . x), N/2 wide */

/* out[m] = x[m] . W^T (+ bias), m < M <= 8; W [N, K] half; out rows ldo apart (FireRedTTS3's silo product, copied) */
int ns_gps_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo, int flags,
                const float* norm_w, float eps);

/* Floats of scratch ns_gps_attn needs (H query heads, T cached positions) */
int64_t ns_gps_attn_scratch(int64_t H, int64_t T);
/* The backbone's attention for its one row at position *pos (device): the qkv row [H queries | H gates | Hkv keys | Hkv
 * values] x 256; q and k RMS-normed per head (q_norm, k_norm [256]) and rotated (rotate-half, inv_freq [128]) in place, k
 * and v stored (half) at *pos of the cache [Hkv, T, 256], then softmax(q k^T / 16) v over positions 0..*pos, gated by
 * sigmoid(gate): out [H x 256] */
int ns_gps_attn(ns_gpu* g, float* qkv, int64_t H, int64_t Hkv, const float* q_norm, const float* k_norm, float eps, const float* inv_freq,
                const int32_t* pos, void* kc, void* vc, int64_t T, float* part, float* out);

/* *pos += n */
int ns_gps_pos_add(ns_gpu* g, int32_t* pos, int32_t n);

/* A SYCL command graph of the queue's work between begin and end (recorded, not run), replayed by launch */
int ns_gps_graph_begin(ns_gpu* g, void** graph);
int ns_gps_graph_end(ns_gpu* g, void* graph, void** exec);
int ns_gps_graph_launch(ns_gpu* g, void* exec);
void ns_gps_graph_free(void* exec);

#ifdef __cplusplus
}
#endif
