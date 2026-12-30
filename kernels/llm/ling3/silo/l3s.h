/* l3s.h: the ling3 silo (dist/silo/libnextsycl-ling3.so, opened at load; without it, or with NS_SILO=0, the engine runs
 * the shared kernels: glm5next's decode products, three launches an expert). Kernels tuned for this model's shapes alone. */
#ifndef NS_L3S_H
#define NS_L3S_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* The routed experts of a decode pass in ggml's row types (IQ1_M, IQ2_XS, IQ2_S, IQ2_XXS, IQ3_XXS; Q4_K, Q5_K, Q6_K) on float32
 * activations, a launch for all the experts of an entry list. bases [entries]: device addresses of the experts' [gate | up |
 * down] blobs; tok [entries]: the row of x an entry multiplies. gu: h [entries][rows] = swiglu(gate . x, up . x) with the
 * up matrix off_up bytes after the gate's (each of its own type), rows = the expert width, cols = the model width; the
 * SwiGLU as l3.h's (limit > 0: min(silu(g), limit) * clamp(u, -limit, limit)). down: ys[rank[e] * plane + tok[e] * rows + r]
 * = w[e] * (down_e[r] . h_e), the down matrix off_down bytes after the base (rows = the model width, cols = the expert width) */
int ns_l3s_expert_supported(int type, int64_t cols);
/* whether ns_l3s_expert_gu is built for this pair of gate / up types */
int ns_l3s_gu_supported(int gate_type, int up_type, int64_t cols);
int ns_l3s_expert_gu(ns_gpu* g, int gate_type, int up_type, const uint64_t* bases, int64_t off_up, const float* x, const int32_t* tok, float* h, int64_t entries,
                     int64_t rows, int64_t cols, float limit);
int ns_l3s_expert_down(ns_gpu* g, int type, const uint64_t* bases, int64_t off_down, const float* h, const float* w, const int32_t* rank, const int32_t* tok, float* ys,
                       int64_t plane, int64_t entries, int64_t rows, int64_t cols);

#ifdef __cplusplus
}
#endif
#endif
