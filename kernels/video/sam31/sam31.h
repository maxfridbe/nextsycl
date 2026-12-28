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
}
