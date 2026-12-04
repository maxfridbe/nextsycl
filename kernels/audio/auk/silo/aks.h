/* aks.h: AuK's silo (dist/silo/libnextsycl-auk.so): the kernels tuned for this model alone, beside the shared ones
 * (auk.h, nsd.h, mm3.h) the engine falls back on - without the library, or with NS_SILO=0, it runs on those. Every
 * call is queued on the GPU's queue and returns 0, or -1 with the reason in ns_last_error(). Each op has a
 * `_supported` check: the engine calls the shared kernel when the silo does not take its shape. */
#ifndef NS_AUK_SILO_H
#define NS_AUK_SILO_H
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when ns_aks_gconv takes this convolution: 96 channels a group (AuK's), an odd kernel up to 63 */
int ns_aks_gconv_supported(int64_t C, int64_t groups, int64_t K);

/* ns_audio_auk_gconv (auk.h) - the flow's positional convolution: a grouped 1-D convolution along the rows of x [N, C]
 * (channels last), zero padded K / 2 each side, bias [C], Mish afterwards when mish is 1 - with the weights laid out
 * for it: wt [groups, K, C / groups (in), C / groups (out)] (the engine lays them out from the checkpoint's
 * [C, C / groups, K]). The sums run in the shared kernel's order (taps, then input channels). */
int ns_aks_gconv(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t groups, int64_t K, const float* wt, const float* bias, int mish,
                 float* out);

/* 1 when ns_aks_attn_short takes this attention: heads of 64, at most 128 rows a sequence */
int ns_aks_attn_short_supported(int64_t S, int64_t D);

/* Attention over B short sequences of S rows (the audio tower's 100-row chunks): out = softmax(q k^T / sqrt(D)) v per
 * head, the scores and the sum in float32. q, k, v half, rows `stride` halves apart (the three at offsets of one qkv
 * row), sequence b at row b * S; out half [B * S, H * D]. A kernel of its own rather than the diffusion kernels'
 * attention, which makes a oneDNN graph for each shape (0.74 s of a first request's tower). */
int ns_aks_attn_short(ns_gpu* g, const void* q, const void* k, const void* v, int64_t B, int64_t S, int64_t H, int64_t D, int64_t stride, void* out);

/* 1 when ns_aks_gate_adaln takes rows of C features: a multiple of 512, up to 4096 */
int ns_aks_gate_adaln_supported(int64_t C);

/* x [M, C] float32 += other [M, C] * gate [C] (a gated residual add, in place; other float32, or half when other_half is 1:
 * a product's half result as the matrix multiply left it, without the pass that widens it), then the adaptive layer norm of
 * the new x: out [M, C] half = LN(x) * (1 + scale) + shift (eps in the variance) - the kernels the shared flow runs one after
 * another (nsd_linear's conversion, nsd_gate_add, ns_audio_auk_adaln) in a single pass over x. shift NULL: only the add. */
int ns_aks_gate_adaln(ns_gpu* g, float* x, const void* other, int other_half, const float* gate, int64_t M, int64_t C, const float* shift,
                      const float* scale, float eps, void* out);

/* 1 when ns_aks_qk_rope takes these heads: 64 features, a multiple of 4 of them */
int ns_aks_qk_rope_supported(int64_t H, int64_t D);

/* RMS norm (weight, eps) and rotary rotation (pairs i, 32 + i by cs [position, 32, (cos, sin)]) of q and k in place in a
 * half qkv matrix [M1 + M2, stride] (q at column 0, k at H * 64): the shared diffusion kernels' nsd_rms_rope for q and for k,
 * both and two streams in one launch. Rows [0, M1) are stream 1 (row r at position r % period1, norm weights qw1 / kw1,
 * float32 [64]), rows [M1, M1 + M2) stream 2 (position r - M1, weights qw2 / kw2; M2 may be 0). */
int ns_aks_qk_rope(ns_gpu* g, void* qkv, int64_t M1, int64_t period1, int64_t M2, int64_t H, int64_t stride, const float* qw1, const float* kw1,
                   const float* qw2, const float* kw2, float eps, const float* cs);

/* w [N, K] float32 -> q [N, K] int8 with scale [N] (max |row| / 127, at least 1e-30): per-row symmetric quantization of a matrix
 * (the engine rotates it by the Hadamard matrix first: ConvRot). */
int ns_aks_quant_rows(ns_gpu* g, const float* w, int64_t N, int64_t K, int8_t* q, float* scale);

#ifdef __cplusplus
}
#endif
#endif
