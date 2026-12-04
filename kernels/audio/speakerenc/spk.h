/* spk.h: the speaker encoders' kernels, shared by the speech engines whose encoder runs on the card (the foundation crate
 * `nextsycl-speakerenc`): CAM++ (FireRedTTS3, Ming-3.0-tts) and ECAPA-TDNN (Qwen3-TTS, Sophon). Float32 throughout: the
 * batch norms are folded into the convolutions' weights and biases at load, weights stored [ci][tap][co]. Every call is
 * queued on the GPU's queue; 0, or -1 with the reason in ns_last_error(). Part of the audio kernel library (no engine's
 * silo: the encoders are not any one model's tuning). */
#ifndef NS_AUDIO_SPK_H
#define NS_AUDIO_SPK_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* 1 when `co` output channels are served (a multiple of 4) */
int ns_audio_spk_supported(int64_t co);

/* out [co, lo] = a convolution of x [ci, l] (w [ci][k][co]): stride, dilation, zero padding `pad` both ends (`reflect`:
 * torch's reflect padding instead, l > pad); `pre` (null, or [scale ci; shift ci]): the input is relu(x * scale + shift)
 * first; bias [co] or null; `gate` (null, or [co, lo]): out = gate / (1 + exp(-acc)); `act` after: 0 none, 1 ReLU, 2 tanh, 3 ReLU then tanh */
int ns_audio_spk_conv1d(ns_gpu* g, const float* x, int64_t ci, int64_t l, const float* w, int64_t co, int64_t k, int64_t stride, int64_t dil, int64_t pad,
                        const float* pre, const float* bias, const float* gate, int act, int reflect, float* out);
/* out [co, fo, t] = a (kf x kt) convolution of x [ci, f, t] (w [ci][kf][kt][co]), padding (kf - 1) / 2, the stride over
 * the frequency; bias [co] or null; `res` (null, or [co, fo, t]) added before the optional ReLU */
int ns_audio_spk_conv2d(ns_gpu* g, const float* x, int64_t ci, int64_t f, int64_t t, const float* w, int64_t co, int64_t kf, int64_t kt, int64_t stride,
                        const float* bias, const float* res, int relu, float* out);
/* CAM++: out [c, l]: each channel's mean over time plus the mean of each `seg`-frame segment of m [c, l], repeated over the segment */
int ns_audio_spk_ctx(ns_gpu* g, const float* m, int64_t c, int64_t l, int64_t seg, float* out);
/* CAM++: out [2 c]: each channel of relu(x [c, l] * scale + shift) (pre = [scale c; shift c]): its mean, then its unbiased standard deviation */
int ns_audio_spk_stats(ns_gpu* g, const float* x, int64_t c, int64_t l, const float* pre, float* out);

/* out[i] = a[i] + b[i], n floats (b NULL: a copied) */
int ns_audio_spk_add(ns_gpu* g, const float* a, const float* b, int64_t n, float* out);
/* ECAPA's squeeze-excitation: out [c, l] = h * sigmoid(s[channel]) + x */
int ns_audio_spk_se_res(ns_gpu* g, const float* h, const float* s, const float* x, int64_t c, int64_t l, float* out);
/* out [c] = each row's mean of x [c, l] */
int ns_audio_spk_tmean(ns_gpu* g, const float* x, int64_t c, int64_t l, float* out);
/* x [c, l] in place: each row's softmax */
int ns_audio_spk_softmax(ns_gpu* g, float* x, int64_t c, int64_t l);
/* ECAPA's pooling: out [2 c]: each row's weighted mean (weights a [c, l], or 1 / l when null) of x [c, l], then the weighted
 * standard deviation about it, sqrt(max(variance, 1e-12)) */
int ns_audio_spk_wstats(ns_gpu* g, const float* x, const float* a, int64_t c, int64_t l, float* out);

#ifdef __cplusplus
}
#endif
#endif
