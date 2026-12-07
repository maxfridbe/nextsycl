/* gp.h: the Gepard engine's own kernels (audio/gepard). Its language model's products, cache stores and conversions are
 * the MiniMax Music engine's mm3 kernels, its norms and rotary positions FireRedTTS3's fr kernels, GELU / layer norm /
 * SwiGLU the shared diffusion kernels (nsd.h); these are what none of them has: Qwen3.5's gated attention of head 256
 * against a half cache, and the NanoCodec's half-snake, grouped transposed convolution and replicate padding.
 * Float32 on the device unless said; 0, or -1 with the reason in ns_last_error(). */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Floats of scratch ns_audio_gp_attn needs for S query rows of Hq heads against T cached positions */
int64_t ns_audio_gp_attn_scratch(int64_t S, int64_t Hq, int64_t T);
/* Causal attention against a cache, the output gated: q rows of Hq heads x D at q + s * qs (row s at position p0 + s),
 * its gate at gate + s * qs (Hq x D); the cache k / v half [Hkv, T, D] (T the capacity) holding positions [0, p0 + S);
 * query head h reads key head h / (Hq / Hkv); scale 1 / sqrt(D). out [S, Hq x D] = softmax(q k^T) v * sigmoid(gate).
 * D <= 256 (a multiple of 32). part: ns_audio_gp_attn_scratch floats. */
int ns_audio_gp_attn(ns_gpu* g, const float* q, const float* gate, int64_t qs, const void* kc, const void* vc, int64_t S, int64_t Hq,
                     int64_t Hkv, int64_t D, int64_t T, int64_t p0, float* part, float* out);
/* x [C, L] in place: channels c < snake_c x + sin^2(alpha[c] x) / (alpha[c] + 1e-9) (NeMo's snake), the rest leaky
 * ReLU (slope 0.01) - NeMo's HalfSnake with snake_c = C / 2, a leaky ReLU with 0 */
int ns_audio_gp_half_snake(ns_gpu* g, float* x, int64_t C, int64_t L, int64_t snake_c, const float* alpha);
/* A transposed convolution with as many groups as outputs (each output o reads inputs o * R .. o * R + R - 1, R = Ci / Co),
 * kernel K, stride s, trimmed causally to L * s: out[o, j] = bias[o] + sum_r sum_t x[o R + r, t] w[o R + r, j - t s]
 * over 0 <= j - t s < K. x [Ci, L], w [Ci, K], bias [Co] or NULL, out [Co, L s] */
int ns_audio_gp_up(ns_gpu* g, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K, int64_t s, const float* bias,
                   float* out);
/* x [C, L] padded with copies of its edge samples: out [C, pl + L + pr] (PyTorch's padding_mode "replicate") */
int ns_audio_gp_pad_rep(ns_gpu* g, const float* x, int64_t C, int64_t L, int64_t pl, int64_t pr, float* out);

#ifdef __cplusplus
}
#endif
