/* jv.h: the Jeveration engine's own kernels (kernels/image/jeveration), beside the shared diffusion kernels (nsd.h).
 * Bound by its crate by name (image/jeveration/src/ffi.rs). Activations are float32 unless said; bf16 is bfloat16 (the
 * upper half of a float32, rounded to nearest even). Every call is queued on the GPU's queue (the caller syncs) and
 * returns 0, or -1 with the reason in ns_last_error(). The Qwen3.5 kernels (gated DeltaNet, gated full attention) are
 * copies of the qwen35 / glm5next engines' (llm kernels, which this kind's library does not carry), kept apart so that
 * tuning either leaves the other as it was checked. */
#ifndef NS_IMAGE_JV_H
#define NS_IMAGE_JV_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* CLIP's QuickGELU in place over n float32 values: x * sigmoid(1.702 x) (OpenAI's CLIP weights were trained with it) */
int ns_image_jv_quick_gelu(ns_gpu* g, float* x, int64_t n);
/* TA-TiTok's pixel end: the patches' linear output lin [G * G, P * P * 3] (row hy * G + wx, column (p1 * P + p2) * 3 + c:
 * einops 'b (p1 p2 c) h w -> b c (h p1) (w p2)') as a picture of G P x G P, then its 3 x 3 convolution (zero padding 1;
 * w [3, 3, 3, 3] as [co, ci, ky, kx], b [3]), then clamp(0, 1) * 255 rounded (half to even): out RGB [G P, G P, 3] bytes.
 * rgbf (nullable): the picture before the clamp, float32 [G P, G P, 3], for the check */
int ns_image_jv_unpatch_conv(ns_gpu* g, const float* lin, int64_t G, int64_t P, const float* w, const float* b, uint8_t* out, float* rgbf);

/* n float32 values to bfloat16 (round to nearest even) */
int ns_image_jv_to_bf16(ns_gpu* g, const float* x, void* out, int64_t n);
/* x [n] += y [n] (float32) */
int ns_image_jv_add(ns_gpu* g, float* x, const float* y, int64_t n);
/* the MLP's gated product: a [n] = silu(gate) * up (float32), ab [n] = a as bfloat16 */
int ns_image_jv_swiglu(ns_gpu* g, const float* gate, const float* up, float* a, void* ab, int64_t n);

/* Per (row t, head h): x = src[t * ss + h * hs .. + D] RMS-normed (weight w [D], eps), then rotate-half rotary positions
 * on its first n_rot features (pairs i, i + n_rot/2; angle (p0 + t) * theta^(-2i / n_rot)); into dst [t * ds + h * D] */
int ns_image_jv_qk_norm_rope(ns_gpu* g, const float* src, int64_t ss, int64_t hs, float* dst, int64_t ds, int64_t T, int64_t H, int64_t D,
                             const float* w, float eps, int64_t n_rot, float theta, int64_t p0);
/* Attention of T rows (q [T, Hq x D] qs apart; k, v [T, Hkv x D] kvs apart; head h reads key head h / (Hq / Hkv)): rows
 * before `prompt` see the keys up to themselves (causal), rows from `prompt` on see every row (the decision rows attend
 * both ways); out [T, Hq x D]. T at most 1024, D at most 256 */
int ns_image_jv_attn(ns_gpu* g, const float* q, int64_t qs, const float* k, const float* v, int64_t kvs, int64_t T, int64_t prompt, int64_t Hq,
                     int64_t Hkv, int64_t D, float* out);
/* The attention's output gate: out [T, H x D] *= sigmoid(gate), the gate at q_full[t * gs + h * 2D + D + d] */
int ns_image_jv_gate_mul(ns_gpu* g, float* out, const float* q_full, int64_t gs, int64_t T, int64_t H, int64_t D);
/* DeltaNet's per-head gates: eg [T, H, d] = exp(softplus(alpha + dt) * a) (each head's d copies), beta = sigmoid(beta) in
 * place; alpha / beta [T, H] */
int ns_image_jv_gdn_gates(ns_gpu* g, const float* alpha, float* beta, const float* dt, const float* a, float* eg, int64_t T, int64_t H, int64_t d);
/* q / k heads to the value heads: dst [T, Hv, d] = src[t * ss + (h % Hk) * d ..] */
int ns_image_jv_expand(ns_gpu* g, const float* src, int64_t ss, float* dst, int64_t T, int64_t Hk, int64_t Hv, int64_t d);
/* DeltaNet's output: y [T, H, d] = rms_norm(o) * w * silu(z), per head; z rows zs floats apart */
int ns_image_jv_gdn_out(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps);
/* The causal depthwise convolution of x [T, D] (kernel k taps w [D, k], zero before the first row), then SiLU */
int ns_image_jv_conv_silu(ns_gpu* g, const float* x, const float* w, float* out, int64_t T, int64_t D, int k);
/* x / sqrt(sum x^2 + eps) per row of n, in place */
int ns_image_jv_l2_norm(ns_gpu* g, float* x, int64_t rows, int64_t n, float eps);
/* The delta-rule recurrence over T rows in order: q, k, v [T, H, 128], eg [T, H, 128] the decay, beta [T, H], S
 * [H, 128 key, 128 value] (zeros for a new sequence; updated), o [T, H, 128] (scaled by 1 / sqrt(128)) */
int ns_image_jv_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* eg, const float* beta, float* S, float* o, int64_t T, int64_t H);

#ifdef __cplusplus
}
#endif
#endif
