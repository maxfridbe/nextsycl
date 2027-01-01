#pragma once
#include "ns.h"
extern "C" {
// Dense row-major FP32 matrices. The caller owns the buffers on g's queue.
int ns_video_sam31_linear(ns_gpu *, const float *, const float *, const float *, float *, int, int, int);
int ns_video_sam31_norm(ns_gpu *, const float *, const float *, const float *, float *, int, int, float);
int ns_video_sam31_add(ns_gpu *, const float *, const float *, float *, int, int, int);
// Layout transforms for the interactive pyramid. 0 = im2col, 1 = pixel shuffle.
int ns_video_sam31_spatial(ns_gpu *, const float *, float *, int, int, int);
// side = 24 or 72 for packed ViT QKV, zero for decoder attention.
// Scratch contains Q, K, V, attended Q and the score matrices.
int ns_video_sam31_attention(ns_gpu *, const float *, const float *, const float *, float *, float *, int, int, int,
                             int);

int ns_video_sam31_attention_ex(ns_gpu *, const float *, const float *, const float *, float *, float *, int, int, int,
                                int, int, const float *);
int ns_video_sam31_fpn(ns_gpu *, const float *, const float *, float *, int);
int ns_video_sam31_group(ns_gpu *, const float *, const float *, const float *, float *, int);
}
extern "C" {
int ns_video_sam31_down(ns_gpu *, const float *, float *, int, int, int);
int ns_video_sam31_depth(ns_gpu *, const float *, const float *, const float *, float *);
int ns_video_sam31_sample(ns_gpu *, const float *, const float *, float *, int, int);
int ns_video_sam31_pack(ns_gpu *, const float *, float *, int, int);
int ns_video_sam31_mux(ns_gpu *, const float *, float *, int, int);
int ns_video_sam31_rope(ns_gpu *, float *, int);
int ns_video_sam31_scale(ns_gpu *, float *, const float *);
}
