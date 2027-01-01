#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ns_gpu ns_gpu;
// One validated instruction. The descriptor and name are host data, buffers are on g.
int ns_video_corridorkey_run(ns_gpu *g, const char *op, float *out, const float *a, const float *b, const float *c,
                             const int32_t *sizes, float scale);
#ifdef __cplusplus
}
#endif
