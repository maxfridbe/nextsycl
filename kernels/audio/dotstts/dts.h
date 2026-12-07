/* dts.h: the dots.tts engine's own kernels (audio/dotstts), beside the shared diffusion kernels (nsd.h: products,
 * norms, GELU), the MiniMax Music engine's conversions, products and oneDNN convolutions (mm3.h) and AuK's leaky ReLU,
 * axpy, row add, SiLU and guided Euler step (auk.h), which it calls as they are. Float32 unless a parameter says half; every call is queued on the GPU's queue (the caller syncs) and returns 0,
 * or -1 with the reason in ns_last_error(). */
#ifndef NS_AUDIO_DTS_H
#define NS_AUDIO_DTS_H
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* q and k of a projection's rows, in place: row r (at x + r * xs) holds Hq query heads then Hk key heads of D (D a
 * multiple of 64); each head RMS-normed (eps) by qw / kw [D] (NULL: no norm) and rotated in halves (pairs i, i + D/2)
 * at position p0 + r % S by angle position * inv_freq[i] (inv_freq [D / 2]). A sub-group a head. */
int ns_audio_dts_qk_rope(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t Hq, int64_t Hk, int64_t D, const float* qw, const float* kw,
                         float eps, const float* inv_freq, int64_t p0);
/* Attention against a cache, G groups at once (the LLM: one; the flow head: one a step and guidance branch): q rows
 * r = g * S + s (Hq heads x D at q + r * qs); the cache k / v half [G, Hkv, T, D] (T the capacity) holds the group's
 * positions [0, p0 + S). Query s attends to positions [0, p0 + s] (causal 1) or [0, p0 + S) (causal 0); query head h
 * reads key head h / (Hq / Hkv). out [G * S, Hq * D]. Heads of 64 or 128: a sub-group's share of the keys a running
 * softmax, any length (NS_DTS_ATTN=plain: the scores in local memory, as other widths: D <= 128, p0 + S <= 8192). f32 1:
 * the cache is float32, not half. */
int ns_audio_dts_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv,
                      int64_t D, int64_t T, int64_t p0, int causal, int f32, float* out);
/* The cache's new rows: k / v (row r = g * S + s at k + r * ks, Hkv heads x D) into kc / vc [G, Hkv, T, D] (half, or
 * float32 with f32 1) at positions p0 + s */
int ns_audio_dts_kv_store(ns_gpu* g, const float* k, const float* v, int64_t ks, int64_t G, int64_t S, int64_t Hkv, int64_t D, int64_t T,
                          int64_t p0, int f32, void* kc, void* vc);
/* The adaptive layer norm of rows in groups, after the gated residual when y is given: x[r] += y[r] * gate_g (in place;
 * gate_g at gate + g * gstride), then out[r] = LN(x[r]) * (1 + scale_g) + shift_g, no affine, eps; row r of group
 * g = r / rows_per_group, its shift at mod + g * mstride and its scale at mod + g * mstride + C. x, y, out [M, C] */
int ns_audio_dts_ln_mod(ns_gpu* g, float* x, const float* y, const float* gate, int64_t gstride, int64_t M, int64_t C, int64_t rows_per_group,
                        const float* mod, int64_t mstride, float eps, float* out);
/* BigVGAN's anti-aliased SnakeBeta as the AudioVAE's causal Activation1d makes it: x [C, L] upsampled 2x by a causal
 * transposed convolution with a 12-tap filter (no padding, the last 10 outputs cut, times 2), x + sin^2(x e^a) /
 * (e^b + 1e-9) (log_alpha / log_beta [C]), filtered by 12 taps with 11 replicated samples ahead and decimated 2x.
 * up / down: [C, 12] (fstride 12) or one filter for every channel (fstride 0). out [C, L] */
int ns_audio_dts_aa_snake(ns_gpu* g, const float* x, int64_t C, int64_t L, const float* log_alpha, const float* log_beta, const float* up,
                          const float* down, int64_t fstride, float* out);
/* One LSTM step (PyTorch's gate order i, f, g, o): gates = gx + whh . h_prev (gx [4H] the input's product with both
 * biases, whh [4H, H]); c = f c + i g, h = o tanh(c); c [H] in place, h written to h_out [H]; h_prev NULL: zeros */
int ns_audio_dts_lstm_step(ns_gpu* g, const float* gx, const float* whh, int64_t H, const float* h_prev, float* c, float* h_out);
/* x = clamp(x, lo, hi) over n */
int ns_audio_dts_clamp(ns_gpu* g, float* x, int64_t n, float lo, float hi);

#ifdef __cplusplus
}
#endif
#endif
