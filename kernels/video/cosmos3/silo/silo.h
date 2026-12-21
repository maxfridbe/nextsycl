/* silo.h: Cosmos3-Nano's silo (dist/silo/libnextsycl-cosmos3.so, CONTRIBUTING rule 6): the products and convolutions
 * tuned for this model, on oneDNN over the GPU's own queue; the engine (video/cosmos3/src/ffi.rs) opens it at load
 * and falls back to the shared kernels without it (or with NS_SILO=0). The product's oneDNN scheme started as a copy
 * of HunyuanVideo-1.5's silo (kernels/video/hunyuanvideo15/silo/mm.cpp). */
#ifndef NS_VIDEO_C3_SILO_H
#define NS_VIDEO_C3_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* 1 when this GPU takes the silo's ops (oneDNN on its queue) */
int ns_video_c3_silo_supported(ns_gpu* g);

/* Weight-only int8 product: out [M, N] (out_dt 0 float32, 1 half) = x [M, K] half . (w [N, K] int8 x scale[n])^T,
 * the matrix widened to half inside oneDNN's product (weight decompression), accumulated in float32: no half copy of
 * the matrix on the card. */
int ns_video_c3_silo_linear_w8(ns_gpu* g, const void* x, int64_t M, int64_t K, const int8_t* w, const float* scale, int64_t N, void* out,
                               int out_dt);

/* The sound decoder's convolutions, float32, one signal [C, L] (channels first), on oneDNN's direct convolution:
 * conv1d: w [Co, Ci, K], zero padding `pad` both sides, stride, dilation dil; out [Co, Lo], Lo = (L + 2 pad - dil (K - 1)
 *   - 1) / stride + 1.
 * deconv1d (ConvTranspose1d): w [Ci, Co, K] (PyTorch's layout), padding pad, output padding opad; out [Co, Lo],
 *   Lo = (L - 1) stride - 2 pad + K + opad.
 * bias float32 [Co] or NULL. */
int ns_video_c3_silo_conv1d(ns_gpu* g, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K, const float* bias,
                            int64_t stride, int64_t dil, int64_t pad, float* out);
int ns_video_c3_silo_deconv1d(ns_gpu* g, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K, const float* bias,
                              int64_t stride, int64_t pad, int64_t opad, float* out);

#ifdef __cplusplus
}
#endif
#endif
