/* cv.h: the CosyVoice3 voice-conversion engine's own kernels (audio/cosyvoice). The speech tokenizer (a 12-layer Whisper-style
 * encoder with FSMN memory), the flow-matching transformer (1,024 wide, 64-wide heads, adaLN) and the HiFT vocoder (causal
 * convolutions, Snake, an inverse STFT) share the other engines' products, convolutions and attention (oneDNN, called by
 * name); what is here is what none of them has: the adaLN norm, the interleaved rotary, the grouped causal convolution of the
 * position embedding, the FSMN depthwise memory and the vocoder's small steps. Float32 activations unless a parameter says
 * half. Every call is queued on the GPU's queue; 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_AUDIO_CV_H
#define NS_AUDIO_CV_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* out half [M, C] = LN(x) (no affine, eps) * (1 + scale[c]) + shift[c]: x float32 [M, C] */
int ns_audio_cv_ln_mod(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* shift, const float* scale, float eps, void* out);

/* Interleaved-pair rotary on half rows: row r at position r % S, head width D, pair (2i, 2i + 1) turned by position * inv_freq[i];
 * x half, rows `xs` elements apart, H heads of D from the row's start, in place */
int ns_audio_cv_rope_il(ns_gpu* g, void* x, int64_t xs, int64_t rows, int64_t S, int64_t H, int64_t D, const float* inv_freq);

/* The flow transformer's input rows for both guidance passes: out half [2 L, 4 * 80] = [x, cond, mu, spk] (pass 0) and [x, 0, 0, 0]
 * (pass 1); x, cond, mu float32 [L, 80], spk float32 [80] */
int ns_audio_cv_dit_in(ns_gpu* g, const float* x, const float* cond, const float* mu, const float* spk, int64_t L, void* out);

/* A causal grouped convolution then Mish, over B sequences of L rows (channels last): out[b, t, co] = mish(bias[co] + sum_{j < K, ci < C/G}
 * x[b, t - (K - 1) + j, g * C/G + ci] * w[co, j, ci]) (rows before the start read zero; g = co / (C / G)), + res[b, t, co] when res is
 * not NULL. w float32 [C, K, C/G] (the checkpoint's [C, C/G, K] reordered at load) */
int ns_audio_cv_gconv_mish(ns_gpu* g, const float* x, int64_t B, int64_t L, int64_t C, int64_t G, int64_t K, const float* w, const float* bias,
                           const float* res, float* out);

/* The FSMN memory: out[t, c] = v[t, c] + sum_{j < K} w[c, j] v[t - K / 2 + j, c] (zero outside), v float32 rows vs apart, out [L, C], w [C, K] */
int ns_audio_cv_fsmn(ns_gpu* g, const float* v, int64_t vs, int64_t L, int64_t C, int64_t K, const float* w, float* out);

/* out[c, t * u + j] = lrelu(x[c, t], slope) for j < u (a leaky ReLU, then a nearest upsample): x [C, L] */
int ns_audio_cv_lrelu_up(ns_gpu* g, const float* x, int64_t C, int64_t L, int64_t u, float slope, float* out);
/* x = leaky ReLU(x, slope), in place (n values) */
int ns_audio_cv_lrelu(ns_gpu* g, float* x, int64_t n, float slope);
/* x = ELU(x), in place */
int ns_audio_cv_elu(ns_gpu* g, float* x, int64_t n);
/* out[i] = (a[i] + b[i] + c[i]) / 3 */
int ns_audio_cv_avg3(ns_gpu* g, const float* a, const float* b, const float* c, int64_t n, float* out);
/* out [C, L + 1] = x [C, L] reflected one sample at the front: out[c, 0] = x[c, 1], out[c, t + 1] = x[c, t] (L >= 2) */
int ns_audio_cv_reflect_front(ns_gpu* g, const float* x, int64_t C, int64_t L, float* out);
/* out[t] = | bias + sum_c x[c, t] w[c] | for t < T: the F0 predictor's classifier over x [C, T] */
int ns_audio_cv_f0_head(ns_gpu* g, const float* x, int64_t C, int64_t T, const float* w, float bias, float* out);
/* out [2 L, C] = each row of x [L, C] twice (the token rate to the mel rate) */
int ns_audio_cv_repeat2(ns_gpu* g, const float* x, int64_t L, int64_t C, float* out);

/* The vocoder's last step. x [2 * (n_fft / 2 + 1), F] (channels first: log magnitudes, then phases), n_fft = 16, hop 4, a periodic Hann
 * window: spectrum m = min(exp(x), 100), (m cos sin(p), m sin sin(p)), the inverse real FFT of each frame (the DC and Nyquist
 * imaginary parts ignored), windowed, overlapped, divided by the squared window's sum, the first and last n_fft / 2 samples cut,
 * clamped to +-limit: out [4 (F - 1)] */
int ns_audio_cv_istft16(ns_gpu* g, const float* x, int64_t F, float limit, float* out);

#ifdef __cplusplus
}
#endif
#endif
