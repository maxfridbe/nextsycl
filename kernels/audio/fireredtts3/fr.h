/* fr.h: the FireRedTTS3 engine's own kernels (its language model's decode, the product, the cached attention and the
 * oneDNN convolutions are the MiniMax Music engine's mm3 kernels, as VoxCPM2 calls them): Qwen3's per-head norm
 * with rotary positions, causal attention over a sliding window, Mish, the patch and flow heads' small pieces, and
 * RedAE's inverse STFT. Float32 on the device; 0 or -1 (the reason: ns_last_error). */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* In place on rows of H heads x D (xs floats apart): each head's RMS norm by `w` [D] (NULL: none), eps, then the
 * rotate-half rotary positions from `inv_freq` [D / 2] (NULL: none): row r at position p0 + r % S */
int ns_audio_fr_qk_rope(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t H, int64_t D, const float* w, float eps, const float* inv_freq,
                        int64_t p0);
/* Causal attention within B groups of S rows over the last `window` rows (0: all of them), the row itself included: q
 * rows of Hq heads x D qs floats apart, k / v rows of Hkv heads kvs apart; out [B * S, Hq x D]; D <= 128 */
int ns_audio_fr_wattn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t qs,
                      int64_t kvs, int64_t window, float* out);
/* x = x * tanh(softplus(x)) over n */
int ns_audio_fr_mish(ns_gpu* g, float* x, int64_t n);
/* dst[i] = src[first + i * stride] (rows of C floats), i < n */
int ns_audio_fr_rows(ns_gpu* g, const float* src, float* dst, int64_t n, int64_t C, int64_t stride, int64_t first);
/* Groups of rows with a class row: out [P, k + 1, C]: each group's k rows of x [P * k, C], and `cls` [C] first (cls_first) or last */
int ns_audio_fr_group_in(ns_gpu* g, const float* x, const float* cls, int64_t P, int64_t k, int64_t C, int32_t cls_first, float* out);
/* The flow head's input for the guided and the unguided evaluation: out [2, R, C1 + Cb + Cs]: row r of both is xt[r]
 * [C1]; then the guided one's bb[r / rep] [Cb] and spk [Cs] (the unguided one's zeros) */
int ns_audio_fr_dit_in(ns_gpu* g, const float* xt, const float* bb, const float* spk, int64_t R, int64_t C1, int64_t Cb, int64_t Cs, int64_t rep, float* out);
/* out = x [M, C] * (1 + scale[c]) + shift[c] */
int ns_audio_fr_modulate(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* scale, const float* shift, float* out);
/* The Euler step of the guided flow: v [2, R, C] (the guided evaluation, then the unguided): the last `rows` rows of
 * xt [R, C] += dt * ((1 + cfg) * v0 - cfg * v1) */
int ns_audio_fr_euler(ns_gpu* g, float* xt, const float* v, int64_t R, int64_t rows, int64_t C, float dt, float cfg);
/* The head's spectrum: x [T, 2 * K] (K magnitudes' logs, then K phases) to [T, K, 2] (re, im): exp clipped at 100 */
int ns_audio_fr_spec(ns_gpu* g, const float* x, int64_t T, int64_t K, float* reim);
/* The inverse real FFT of N = 2 (K - 1) points of each frame, scaled by 1 / N and the window: frames [T, N] */
int ns_audio_fr_irfft(ns_gpu* g, const float* reim, int64_t T, int64_t N, const float* window, float* frames);
/* Overlap-add of the frames (hop `hop`), the first `pad` samples cut, divided by the windows' squared envelope: out
 * [T * hop] */
int ns_audio_fr_ola(ns_gpu* g, const float* frames, int64_t T, int64_t N, int64_t hop, int64_t pad, const float* window, float* out);

#ifdef __cplusplus
}
#endif
