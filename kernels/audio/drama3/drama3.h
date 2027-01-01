#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ns_gpu ns_gpu;
// Single row of the fixed FishOmni 35B-A3B layout. w is a host array of
// device addresses, ordered by the corresponding loader in model.rs.
// x[2048], scratch[65536], recurrent state[3*8192+32*128*128] or
// K,V cache[context,1024]. The in-order queue owns all pending work.
int ns_audio_drama3_backbone(ns_gpu*, const void* const* w, float* x, float* scratch,
                             float* state, int pos, int full);
int ns_audio_drama3_tower(ns_gpu*, const void* const* w, float* x, float* scratch,
                          float* state, int pos, int code, const float* unseen);
int ns_audio_drama3_head(ns_gpu*, const float* norm, const void* weight, float* x,
                         float* out, int rows);
#ifdef __cplusplus
}
#endif
