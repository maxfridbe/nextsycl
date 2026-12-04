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

#ifdef __cplusplus
}
#endif
#endif
