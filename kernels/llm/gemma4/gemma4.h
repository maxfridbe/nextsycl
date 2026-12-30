#pragma once
#include <stdint.h>
extern "C" {
struct ns_gpu;
// Q and K use learned RMS weights and split-half rotary positions.
// V uses plain RMS. A null V means the global layer shares the raw K projection.
int ns_llm_gemma4_attention(ns_gpu*, float* q, const float* k, const float* v,
    const float* qn, const float* kn, const float* factors, void* kc, void* vc,
    float* out, int t, int pos, int global);
// mode 0 scales embeddings, 1 multiplies GeGLU, 2 scales the residual, 3 caps logits.
int ns_llm_gemma4_point(ns_gpu*, float* x, const float* other, int n, int mode);
}
