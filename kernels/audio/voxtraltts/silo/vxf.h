/* vxf.h: Voxtral TTS's enrolment kernels (its silo, dist/silo/libnextsycl-voxtraltts.so) - a saved voice's codes fitted
 * through the codec's frozen decoder on the card: the decoder's forward pass with what the backward pass needs kept,
 * the backward pass to the activations (no weight gradients: the weights stay frozen, only the codes move), and the
 * losses against the recording (L1 on the waveform, a multi-resolution STFT's spectral convergence and log magnitude,
 * log-mel L1) with their gradients. Everything float32, row-major, time-major (a row a frame or sample step). The
 * products are oneMKL's (float32, its standard compute mode unless `mode` names another). 0 or -1 (ns_last_error).
 * The host side: audio/voxtraltts/src/enrol.rs. */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when these kernels take the shapes: heads of `head` floats (a multiple of 16, at most 256), attention windows of
 * at most `window` keys back (<= 64) */
int ns_audio_vxt_fit_supported(int64_t head, int64_t window);

/* C = alpha op(A) op(B) + beta C, row-major; op(X) = X or X^T (ta / tb); mode 0 float32 (standard), 1 bf16x3, 2 bf16x2,
 * 3 tf32 (oneMKL's compute modes) */
int ns_audio_vxt_fit_gemm(ns_gpu* g, int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha, const float* a, int64_t lda, const float* b,
                          int64_t ldb, float beta, float* c, int64_t ldc, int mode);

/* y = x / rms(x) * w over rows of n (x rows ldx apart, y ldy apart); rstd[r] = 1 / rms (kept for the backward) */
int ns_audio_vxt_fit_rms(ns_gpu* g, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w, float eps, float* y, int64_t ldy, float* rstd);
/* dx (+)= the RMS norm's backward: dy rows of n (ldy apart), x as given to the forward (ldx), its rstd; acc: added */
int ns_audio_vxt_fit_rms_bwd(ns_gpu* g, const float* dy, int64_t ldy, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w,
                             const float* rstd, float* dx, int64_t ldd, int acc);

/* The codec's causal ALiBi attention over a window (as ns_audio_vxt_alibi_attn): query i sees keys j in [i - W, i],
 * score q.k / sqrt(D) + slope_h (j - i), slope_h = 2^(-8 h / H). q / k / v rows of H heads x D, qs / ks / vs floats
 * apart; out [L, H x D]; p [L, H, W + 1] the softmax kept (key j at i - W + slot; slots before the first key 0) */
int ns_audio_vxt_fit_attn(ns_gpu* g, const float* q, int64_t qs, const float* k, int64_t ks, const float* v, int64_t vs, int64_t L, int64_t H,
                          int64_t D, int64_t W, float* p, float* out);
/* Its backward: dout [L, H x D] -> dq / dk / dv (written; rows dqs / dks / dvs apart); ds [L, H, W + 1] scratch */
int ns_audio_vxt_fit_attn_bwd(ns_gpu* g, const float* dout, const float* q, int64_t qs, const float* k, int64_t ks, const float* v, int64_t vs,
                              const float* p, int64_t L, int64_t H, int64_t D, int64_t W, float* ds, float* dq, int64_t dqs, float* dk, int64_t dks,
                              float* dv, int64_t dvs);

/* act [rows, n] = silu(gu[:, :n]) * gu[:, n:] (gu [rows, 2n]); and its backward, dgu [rows, 2n] written */
int ns_audio_vxt_fit_swiglu(ns_gpu* g, const float* gu, int64_t rows, int64_t n, float* act);
int ns_audio_vxt_fit_swiglu_bwd(ns_gpu* g, const float* dact, const float* gu, int64_t rows, int64_t n, float* dgu);

/* out [rows, c] = x + s[c] * y (a layer-scaled residual; out may be x); out = s[c] * y (its backward to y) */
int ns_audio_vxt_fit_scale_add(ns_gpu* g, const float* x, const float* y, const float* s, int64_t rows, int64_t c, float* out);
int ns_audio_vxt_fit_scale(ns_gpu* g, const float* y, const float* s, int64_t rows, int64_t c, float* out);

/* A causal convolution's columns: x [L, C] with P rows ahead (mode 0 the first row repeated, 1 mirrored without the
 * edge: x[P], ..., x[1]; P < L) -> out [L + P - K + 1, C x K], out[t, c K + k] = padded x[t + k, c]. And its adjoint,
 * fold: d [L + P - K + 1, C x K] -> dx [L, C] (written) */
int ns_audio_vxt_fit_unfold(ns_gpu* g, const float* x, int64_t L, int64_t C, int64_t K, int64_t P, int mode, float* out);
int ns_audio_vxt_fit_fold(ns_gpu* g, const float* d, int64_t L, int64_t C, int64_t K, int64_t P, int mode, float* dx);

/* A transposed convolution's overlap-add (stride s, K - s trimmed from the end): y [l, C x K] (x . W, W [ci, C, K]) ->
 * out [s l, C], out[t s + k, c] += y[t, c K + k]. And its adjoint: dout [s l, C] -> dy [l, C x K] (written) */
int ns_audio_vxt_fit_up_fold(ns_gpu* g, const float* y, int64_t l, int64_t C, int64_t K, int64_t s, float* out);
int ns_audio_vxt_fit_up_unfold(ns_gpu* g, const float* dout, int64_t l, int64_t C, int64_t K, int64_t s, float* dy);

/* torch.stft's frames (center, reflect padding of N / 2): x [n] -> out [nf, N], out[f, j] = win[j] x[reflect(f hop + j - N / 2)].
 * And its adjoint: d [nf, N] -> dx [n] (acc: added) */
int ns_audio_vxt_fit_frames(ns_gpu* g, const float* x, int64_t n, int64_t N, int64_t hop, const float* win, int64_t nf, float* out);
int ns_audio_vxt_fit_frames_bwd(ns_gpu* g, const float* d, int64_t n, int64_t N, int64_t hop, const float* win, int64_t nf, float* dx, int acc);

/* out = max(|re + i im|, floor) over count values; and its backward (zero where floored): dre, dim written */
int ns_audio_vxt_fit_mag(ns_gpu* g, const float* re, const float* im, int64_t count, float floor_, float* out);
int ns_audio_vxt_fit_mag_bwd(ns_gpu* g, const float* re, const float* im, const float* dmag, int64_t count, float floor_, float* dre, float* dim);

/* out[0] = sum over n of: mode 0 |a - b|, 1 (a - b)^2, 2 |log(a + eps) - b| (one work-group: the same order every run) */
int ns_audio_vxt_fit_sum(ns_gpu* g, int mode, const float* a, const float* b, int64_t n, float eps, float* out);
/* d (+)= scale x the derivative of that term's summand by a: mode 0 sign(a - b), 1 (a - b), 2 sign(log(a + eps) - b) / (a + eps) */
int ns_audio_vxt_fit_grad(ns_gpu* g, int mode, const float* a, const float* b, int64_t n, float eps, float scale, float* d, int acc);
/* out = log(a + eps) over n */
int ns_audio_vxt_fit_log(ns_gpu* g, const float* a, int64_t n, float eps, float* out);

/* idx[r] = argmin_j (cbn[j] - 2 d[r, j]) over rows of n (d rows ld apart): the nearest codeword from z . cb^T and the
 * codewords' squared norms; the first of equals */
int ns_audio_vxt_fit_argmin(ns_gpu* g, const float* d, int64_t ld, int64_t rows, int64_t n, const float* cbn, int32_t* idx);

#ifdef __cplusplus
}
#endif
