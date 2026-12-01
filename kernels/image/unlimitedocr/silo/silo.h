/* silo.h: the Unlimited-OCR / Unlimited-SVG engine's silo (dist/silo/libnextsycl-unlimitedocr.so): the decoder's
 * writing step and SAM's big attention as this model needs them. The engine (image/unlimitedocr/src/ffi.rs) calls an op
 * when the library is there and its `_supported` check says yes, and its own kernels (uocr.cpp, the shared diffusion
 * kernels, the host's routing) otherwise. Every call is queued on the GPU's queue and returns 0, or -1 with the
 * reason in ns_last_error(). */
#ifndef NS_IMAGE_UNLIMITEDOCR_SILO_H
#define NS_IMAGE_UNLIMITEDOCR_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Whether this silo runs a decoder of these sizes: C (the width) 1280 or another multiple of 128 up to 4096, E experts up
 * to 256, K used up to 16, F (an expert's width) a multiple of 16 up to 8192, D (a head) 128 */
int ns_image_unlimitedocr_silo_decode_supported(ns_gpu* g, int64_t C, int64_t E, int64_t K, int64_t F, int64_t D);

/* The router of one written token: scores f32 [E] (the gate's logits) -> softmax, the K largest (torch.topk: largest
 * first, a tie to the lower index), not renormalized: ids int32 [K], w f32 [K]. One work-group. (The shared path reads
 * the scores back and routes on the host: a wait a layer.) */
int ns_image_unlimitedocr_silo_route(ns_gpu* g, const float* scores, int64_t E, int64_t K, int32_t* ids, float* w);

/* The experts' gate | up products for one token: x half [C]; weights half [E][2F][C] (each expert's gate rows then up
 * rows); for slot s < n, expert ids[s] (ids null: expert s) -> out f32 [n][2F]. A sub-group a row, the row's 16 lanes
 * reading 8 halves at a time. */
int ns_image_unlimitedocr_silo_moe_gate_up(ns_gpu* g, const void* x, const void* w, int64_t C, int64_t F, const int32_t* ids, int64_t n, float* out);

/* The experts' down products, weighted into the residual: gu f32 [n][2F] (gate_up's), down half [E][C][F]; for each row
 * r of x f32 [C]: x[r] += sum_s ws[s] * down[ids[s]][r] . (silu(gate_s) * up_s) (ids null: expert s; ws null: 1). */
int ns_image_unlimitedocr_silo_moe_down(ns_gpu* g, const float* gu, const void* down, int64_t C, int64_t F, const int32_t* ids, const float* ws, int64_t n, float* x);

/* Decode attention of one query over a cache: q f32 [H][D], k / v f32 [N][H D] (row stride C = H D);
 * out f32 [H][D] = softmax(q.k / sqrt(D)) v. Flash-decoding: the keys in chunks of 256 across work-groups (a sub-group a
 * key), a combine pass. The shared kernel (nsd_attention_qk) walks every key in one work-group a head. N up to 65536. */
int ns_image_unlimitedocr_silo_decode_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t N, int64_t H, int64_t D, float* out);

#ifdef __cplusplus
}
#endif
#endif
