/* auk.h: the AuK engine's own kernels (audio/auk), beside the shared diffusion kernels (nsd.h: products, norms, rotary
 * positions, attention) and the MiniMax Music engine's convolutions and conversions (mm3.h), which it calls as they
 * are. Float32 unless a parameter says half; every call is queued on the GPU's queue (the caller syncs) and returns
 * 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_AUDIO_AUK_H
#define NS_AUDIO_AUK_H
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The flow transformer's adaptive layer norm: out[r] = LN(x[r]) * (1 + scale) + shift (no affine, eps given), x float32
 * [M, C], shift / scale float32 [C] (one row of the time embedding for every row); out float32 (out_dt 0) or half (1) */
int ns_audio_auk_adaln(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* shift, const float* scale, float eps, void* out,
                       int out_dt);

/* A grouped 1-D convolution along the rows of x [N, C] (channels last: the sequence is N rows), zero padded K / 2 each
 * side, weight [C, C / groups, K], bias [C]; Mish afterwards when mish is 1. out [N, C] */
int ns_audio_auk_gconv(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t groups, int64_t K, const float* w, const float* bias, int mish,
                       float* out);

/* acc [M, C] = (first ? 0 : acc) + wgt * LN(h[r]) (no affine, eps given); h float32 (dt 0) or half (dt 1) */
int ns_audio_auk_ln_acc(ns_gpu* g, const void* h, int dt, int64_t M, int64_t C, float wgt, float eps, float* acc, int first);

/* AvgPool1d(2, 2) along the rows: out [N / 2, C] = the mean of rows 2r and 2r + 1 of x [N, C] */
int ns_audio_auk_pool2(ns_gpu* g, const float* x, int64_t N, int64_t C, float* out);

/* BigVGAN's anti-aliased SnakeBeta, the released decoder's causal flavour: the signal upsampled 2x by a 12-tap filter
 * (replicate padding, symmetric), x + sin^2(e^a x) / (e^b + 1e-9), then filtered and decimated 2x by a 12-tap filter
 * padded only ahead (replicate). x, out float32 [B, C, L]; log_alpha, log_beta [C]; up, down [12] */
int ns_audio_auk_aa_snake(ns_gpu* g, const float* x, int64_t B, int64_t C, int64_t L, const float* log_alpha, const float* log_beta,
                          const float* up, const float* down, float* out);

/* x = x > 0 ? x : slope * x over n values, in place */
int ns_audio_auk_leaky(ns_gpu* g, float* x, int64_t n, float slope);

/* acc += x * s over n values */
int ns_audio_auk_axpy(ns_gpu* g, float* acc, const float* x, int64_t n, float s);

/* x [rows, C] += y [C] for every row */
int ns_audio_auk_add_row(ns_gpu* g, float* x, const float* y, int64_t rows, int64_t C);

/* The sampler's Euler update with guidance: x += dt * (vc + cfg * (vc - vu)) over n values */
int ns_audio_auk_euler(ns_gpu* g, float* x, const float* vc, const float* vu, int64_t n, float cfg, float dt);

/* out (half) = silu(x) over n float32 values */
int ns_audio_auk_silu_half(ns_gpu* g, const float* x, int64_t n, void* out);

/* out = silu(x) over n float32 values (out may be x) */
int ns_audio_auk_silu_f32(ns_gpu* g, const float* x, int64_t n, float* out);

#ifdef __cplusplus
}
#endif
#endif
