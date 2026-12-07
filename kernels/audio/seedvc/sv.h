/* sv.h: the Seed-VC singing voice-conversion engine's own kernels (audio/seedvc). The Whisper encoder, the F0-conditioned diffusion
 * transformer and BigVGAN share the other engines' products, convolutions and attention (oneDNN and the shared diffusion
 * kernels, called by name from the Rust side); what is here is what none of them has: the DiT's RMS-norm with a time-modulated
 * scale and shift, SwiGLU, the row concatenations, the length regulator's group norm over a whole signal, the pitch network's
 * pooling and transposed convolution, and BigVGAN's anti-aliased SnakeBeta. Float32 unless a parameter says half. Every call is
 * queued on the GPU's queue; 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_AUDIO_SV_H
#define NS_AUDIO_SV_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* out half [M, C] = x * rsqrt(mean(x^2) + eps) * nw[c] * mod[c] + mod[C + c]: AdaptiveLayerNorm over an RMSNorm (nw its weight, mod the
 * time embedding's projection: the scale then the shift). x float32 [M, C] */
int ns_audio_sv_rms_ada(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* nw, const float* mod, float eps, void* out);

/* out half [M, F] = silu(x[r, :F]) * x[r, F:]: x half [M, 2 F] */
int ns_audio_sv_swiglu(ns_gpu* g, const void* x, int64_t M, int64_t F, void* out);

/* out [M, ca + cb] = [a, b] row by row (a float32 [M, ca], b float32 [M, cb]); out float32 (out_dt 0) or half (1) */
int ns_audio_sv_cat2(ns_gpu* g, const float* a, int64_t ca, const float* b, int64_t cb, int64_t M, void* out, int out_dt);

/* out float32 [M, ca + cb + cc] = [a, b, c]; c is one row of cc floats repeated for every row */
int ns_audio_sv_cat3_row(ns_gpu* g, const float* a, int64_t ca, const float* b, int64_t cb, const float* c, int64_t cc, int64_t M, float* out);

/* The DiT's input rows for both guidance passes: out [2 L, N] float32, row t = xp[t] + cc[t] (conditioned), row L + t = xp[t] + cn
 * (unconditioned: cn one row of N floats) */
int ns_audio_sv_step_in(ns_gpu* g, const float* xp, const float* cc, const float* cn, int64_t L, int64_t N, float* out);

/* GroupNorm(1, C) over x [C, T] (all of it one group) with eps, per-channel gamma and beta, then Mish, in place. scratch: at least 520 floats */
int ns_audio_sv_gn_mish(ns_gpu* g, float* x, int64_t C, int64_t T, const float* gamma, const float* beta, float eps, float* scratch);

/* AvgPool2d(2, 2) of x [H, W, C] (channels last) -> out [H / 2, W / 2, C] */
int ns_audio_sv_avgpool2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t C, float* out);

/* ConvTranspose2d(3 x 3, stride 2, padding 1, output padding 1) of x [H, W, Ci] (channels last), w [Ci, Co, 3, 3] as torch keeps it,
 * bias [Co] or NULL -> out [2 H, 2 W, Co] */
int ns_audio_sv_convt2(ns_gpu* g, const float* x, int64_t H, int64_t W, int64_t Ci, const float* w, int64_t Co, const float* bias, float* out);

/* BigVGAN's anti-aliased SnakeBeta (the released non-causal flavour): the signal upsampled 2x by a 12-tap filter (replicate padding),
 * x + sin^2(e^a x) / (e^b + 1e-9), then filtered and decimated 2x by a 12-tap filter (replicate padding). x, out float32 [B, C, L];
 * log_alpha, log_beta [C]; up, down [12] */
int ns_audio_sv_aa_snake(ns_gpu* g, const float* x, int64_t B, int64_t C, int64_t L, const float* log_alpha, const float* log_beta, const float* up,
                         const float* down, float* out);

#ifdef __cplusplus
}
#endif
#endif
