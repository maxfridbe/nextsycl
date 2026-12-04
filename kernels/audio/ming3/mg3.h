/* mg3.h: the Ming-3.0-tts engine's own kernels (audio/ming3). Qwen2-sized decoders (896 wide, 64-wide heads, 14 query heads
 * over 2 key heads) and the flow transformer (1,024 wide) do not fit the other engines' kernels (those take K a multiple
 * of 256 and heads of 128), so the products and the attention are here; RoPE, local attention, norms and GEMMs for wide
 * passes come from the shared kernels. Float32 activations, half weights, float32 key / value caches. Every call is
 * queued on the GPU's queue; 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_AUDIO_MG3_H
#define NS_AUDIO_MG3_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* A few rows through a matrix (the decode's product): out[m, n] (+)= sum_k x[m, k] w[n, k] + bias[n], m < M <= 8; x float32
 * [M, K]; w half [N, K]; bias float32 [N] or NULL; out float32 rows `ldo` apart; acc 1: added to what out holds. Any K
 * (a multiple of 128 reads the matrix in vectors). */
int ns_audio_mg3_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo,
                      int acc);

/* Causal attention (a window of keys, or all): query row s (Hq heads x D at q + s * qs) is at position p0 + s and attends to
 * positions (p0 + s - window, p0 + s] (window 0: [0, p0 + s]); key position j of key head kh is at k + kh * khs + j * kps
 * (v alike), float32: a cache [Hkv, T, D] is khs = T * D, kps = D; the rows' own k / v are khs = D, kps = their row stride.
 * Query head h reads key head h / (Hq / Hkv). out float32 [S, Hq * D]. D <= 128; at most 4,096 keys a query. */
int ns_audio_mg3_attn(ns_gpu* g, const float* q, int64_t qs, const float* k, const float* v, int64_t khs, int64_t kps, int64_t S, int64_t Hq,
                      int64_t Hkv, int64_t D, int64_t p0, int64_t window, float* out);

/* The cache's new rows: k / v float32 (row s at k + s * ks, Hkv heads x D) into kc / vc float32 [Hkv, T, D] at p0 + s */
int ns_audio_mg3_kv_store(ns_gpu* g, const float* k, const float* v, int64_t ks, int64_t S, int64_t Hkv, int64_t D, int64_t T, int64_t p0,
                          float* kc, float* vc);

/* The vocoder head's output y float32 [T, 2 * F] (log magnitudes, then phases, F = bins) as a spectrum x [T, 2 * F]:
 * (min(exp(m), 100) cos p, min(exp(m), 100) sin p) */
int ns_audio_mg3_istft_prep(ns_gpu* g, const float* y, int64_t T, int64_t F, float* x);

/* The flow transformer's input rows for both guidance passes: out float32 [6, d] = [yc, hist, x, yu, hist, x] */
int ns_audio_mg3_dit_rows(ns_gpu* g, const float* yc, const float* yu, const float* hist, const float* x, int64_t d, float* out);

/* The aggregator's input rows: out float32 [2 n, d] = [cls, emb[0], cls, emb[1], ...] (cls [d], emb [n, d]) */
int ns_audio_mg3_agg_rows(ns_gpu* g, const float* cls, const float* emb, int64_t n, int64_t d, float* out);

/* out[i] = a[i] + b[i] over n values */
int ns_audio_mg3_add_row(ns_gpu* g, const float* a, const float* b, int64_t n, float* out);

#ifdef __cplusplus
}
#endif
#endif
