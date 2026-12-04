/* lts.h: Libra-TTS's enrolment kernels (in Qwen3-TTS's silo, dist/silo/libnextsycl-qwen3tts.so: Libra is an arch of
 * that engine) - a saved voice's row fitted through the frozen model: the talker's and the code predictor's forward
 * pass with what the backward pass needs kept, and the backward pass to the activations (no weight gradients: the
 * weights are frozen, only the voice row moves). Everything float32, row-major; heads of 128. Rows are B sequences of
 * L positions each (row r is position r % L of sequence r / L), attention causal within a sequence, rotary positions
 * r % L. The products are oneMKL's (float32, its standard compute mode unless `mode` names another). 0 or -1
 * (ns_last_error). The host side: audio/qwen3tts/src/libra/enrol.rs. */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when these kernels take the shapes: heads of `head` (128), `group` query heads a key head (H % KV == 0), sequences
 * of at most `len` positions (<= 4096) */
int ns_lts_supported(int64_t head, int64_t group, int64_t len);

/* C = alpha op(A) op(B) + beta C, row-major; op(X) = X or X^T (ta / tb); mode 0 float32 (standard), 1 bf16x3, 2 bf16x2,
 * 3 tf32 (oneMKL's compute modes) */
int ns_lts_gemm(ns_gpu* g, int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha, const float* a, int64_t lda, const float* b, int64_t ldb,
                float beta, float* c, int64_t ldc, int mode);

/* y = x / rms(x) * w over rows of n (x rows ldx apart, y ldy apart); rstd[r] = 1 / rms (kept for the backward) */
int ns_lts_rms(ns_gpu* g, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w, float eps, float* y, int64_t ldy, float* rstd);
/* dx (+)= the RMS norm's backward: dy rows of n (ldy apart), x as given to ns_lts_rms (ldx), its rstd; acc: added */
int ns_lts_rms_bwd(ns_gpu* g, const float* dy, int64_t ldy, const float* x, int64_t ldx, int64_t rows, int64_t n, const float* w, const float* rstd,
                   float* dx, int64_t ldd, int acc);

/* Each head of 128 (rows x heads, contiguous) RMS-normed with w [128], then rotated (rotate-half, position r % L,
 * angles pos * inv_freq[64]): x -> y; rstd [rows x heads] */
int ns_lts_qk(ns_gpu* g, const float* x, int64_t rows, int64_t heads, const float* w, float eps, int64_t L, const float* inv_freq, float* y,
              float* rstd);
/* Its backward: dy -> dx (written) */
int ns_lts_qk_bwd(ns_gpu* g, const float* dy, const float* x, int64_t rows, int64_t heads, const float* w, const float* rstd, int64_t L,
                  const float* inv_freq, float* dx);

/* Causal attention of B sequences of L: q [B L, H 128], k / v [B L, KV 128] (H / KV query heads a key head), scale;
 * p [B, H, L, L] the softmax kept (zero above the diagonal); out [B L, H 128] */
int ns_lts_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t B, int64_t L, int64_t H, int64_t KV, float scale, float* p,
                float* out);
/* Its backward: dout -> dq [B L, H 128], dk / dv [B L, KV 128] (written); ds [B, H, L, L] scratch */
int ns_lts_attn_bwd(ns_gpu* g, const float* dout, const float* q, const float* k, const float* v, const float* p, int64_t B, int64_t L, int64_t H,
                    int64_t KV, float scale, float* ds, float* dq, float* dk, float* dv);

/* act = silu(gate) * up over n values; and its backward (dgate, dup written) */
int ns_lts_swiglu(ns_gpu* g, const float* gate, const float* up, int64_t n, float* act);
int ns_lts_swiglu_bwd(ns_gpu* g, const float* dact, const float* gate, const float* up, int64_t n, float* dgate, float* dup);

/* Cross-entropy of rows of logits [rows, V] (ld apart) against targets[rows]: loss[r] = logsumexp - logit[target];
 * the logits replaced by weight * (softmax - onehot), the loss's gradient */
int ns_lts_xent(ns_gpu* g, float* logits, int64_t ld, int64_t rows, int64_t V, const int32_t* targets, float weight, float* loss);

/* dst[idx[i]] (+)= src[i] for i < n rows of `width` (rows ldd / lds apart; acc: added) - and its gather
 * dst[i] = src[idx[i]] */
int ns_lts_scatter(ns_gpu* g, float* dst, int64_t ldd, const float* src, int64_t lds, const int32_t* idx, int64_t n, int64_t width, int acc);
int ns_lts_gather(ns_gpu* g, float* dst, int64_t ldd, const float* src, int64_t lds, const int32_t* idx, int64_t n, int64_t width);

/* y[r] += a * x over rows of n (y ldy apart, x one row [n]: a bias) */
int ns_lts_add_row(ns_gpu* g, float* y, int64_t ldy, int64_t rows, int64_t n, const float* x, float a);
/* dst = src over rows of n (ldd / lds apart); x = v over n */
int ns_lts_copy(ns_gpu* g, float* dst, int64_t ldd, const float* src, int64_t lds, int64_t rows, int64_t n);
int ns_lts_fill(ns_gpu* g, float* x, int64_t n, float v);
/* y += a * x over n values; x = silu(x) over n */
int ns_lts_axpy(ns_gpu* g, float* y, const float* x, int64_t n, float a);
int ns_lts_silu(ns_gpu* g, float* x, int64_t n);

#ifdef __cplusplus
}
#endif
