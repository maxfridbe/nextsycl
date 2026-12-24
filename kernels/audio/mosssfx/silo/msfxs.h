/* msfxs.h: MOSS-SoundEffect's silo (dist/silo/libnextsycl-mosssfx.so): the DAC VAE decoder's 1-D convolutions on
 * oneDNN (copied from ACE-Step's silo, kernels/audio/acestep/silo/acs.h; msfxs.cpp), and the DiT step's kernels (dit.cpp, below).
 * The shared nsd_conv1d / nsd_conv_transpose1d are a plain loop an output sample (a 262 s song: ~3 min to decode,
 * ~2 to encode, 2% of the card's float32 rate); here each is one oneDNN primitive, float32 in and out with float32
 * accumulation (fpmath strict: the same products, summed in another order). Primitives are made once a shape and kept
 * (bounded), each weight reordered once to the primitive's layout (keyed by its pointer: ns_msfxs_release forgets them
 * when the engine's weights go), all of a card's primitives sharing one user scratchpad. 0 or -1 (ns_last_error). */
#pragma once
#include "ns.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when this silo runs on the card (a oneDNN engine on its device and queue); 0 sends the VAE to the shared kernels */
int ns_msfxs_supported(ns_gpu* g);

/* x [Ci, L] float32 (one signal, channels first) through a convolution: transposed 0 - w [Co, Ci, K] (the checkpoint's
 * layout), out[o, n] = bias[o] + sum_i,k w[o, i, k] x[i, n * stride - pad + k * dil] (zeros outside), Lo outputs;
 * transposed 1 - w [Ci, Co, K], out[o, m] = bias[o] + sum over m = n * stride - pad + k of x[i, n] w[i, o, k]
 * (dil must be 1). bias may be NULL. Queued on the card's queue (the caller syncs). */
int ns_msfxs_conv1d(ns_gpu* g, int transposed, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K,
                  const float* bias, int64_t stride, int64_t dil, int64_t pad, float* out, int64_t Lo);

/* The transposed convolution above (dil 1), made as the `stride` phases of its output: each phase r (outputs m with
 * (m + pad) % stride == r) is a plain convolution of x with the taps k = r + stride j, J = ceil(K / stride) of them -
 * all phases one oneDNN convolution (Ci -> stride x Co channels, J taps; oneDNN's own transposed one runs at a
 * fraction of its rate on these shapes) into tmp, then interleaved into out. The same products and sums. tmp: at least
 * stride x Co x (L + J - 1) floats (the card's; free during the call); smaller, the transposed primitive instead. */
int ns_msfxs_conv_transpose1d(ns_gpu* g, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K, const float* bias,
                            int64_t stride, int64_t pad, float* tmp, int64_t tmp_floats, float* out, int64_t Lo);

/* What the silo holds on the card, in bytes: the weights in the primitives' layouts and the phases' (with their bias),
 * and the scratchpad */
int ns_msfxs_held(ns_gpu* g, int64_t* weights, int64_t* scratch);

/* The scratchpad given back (after the queue's work): the end of a pass; the next call makes it again */
int ns_msfxs_trim(ns_gpu* g);

/* Everything kept for the card (the primitives, the reordered and phase-split weights, the scratchpad) freed, after the queue's work:
 * a VAE's weights are going (a later one could be given the same addresses) */
int ns_msfxs_release(ns_gpu* g);

/* ---- the DiT step (dit.cpp). Buffers are device memory of g; dt 0 = float32, 1 = half; queued on g's queue. */

/* The epilogues of ns_msfxs_linear */
enum {
    NS_MSFXS_PLAIN = 0,   /* out (out_dt) = x w^T + bias */
    NS_MSFXS_GELU = 1,    /* out (out_dt) = gelu_tanh(x w^T + bias), before the rounding to out_dt */
    NS_MSFXS_RESID = 2,   /* out (float32) += (x w^T + bias) * gate (float32 [N]; NULL: a plain add) */
};

/* Whether ns_msfxs_linear takes this epilogue and output type */
int ns_msfxs_linear_supported(int epi, int out_dt);
/* x [M, K] half . w [N, K] half ^T + bias (float32 [N] or NULL), accumulated in float32, then the epilogue `epi` into
 * out [M, N] (oneDNN, the whole M a primitive, made once a shape) */
int ns_msfxs_linear(ns_gpu* g, const void* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, void* out, int out_dt, int epi,
                    const float* gate);

/* Whether ns_msfxs_ln takes rows of C (1536) */
int ns_msfxs_ln_supported(int64_t C);
/* out (half [M, C]) = LN(x float32 [M, C]) * weight + bias (float32 [C] each; the modulated norm: weight 1 + scale,
 * bias shift): the mean, then the mean square of the deviations, float32, a sub-group of 32 a row */
int ns_msfxs_ln(ns_gpu* g, const float* x, int64_t M, int64_t C, float eps, const float* weight, const float* bias, void* out);

/* Whether ns_msfxs_rms_rope takes slices of C (1536) */
int ns_msfxs_rms_rope_supported(int64_t C);
/* In place over rows of half (row stride ld): `parts` (1 or 2) slices of C at x + p C, each RMS normed over its C
 * (x rsqrt(mean x^2 + eps) w_p, w float32 [C]), then, when cs is given, each head of 128 rotated - the pairs (j, 64 + j)
 * by the row's (cos, sin) at cs[(row % T) * 128 + 2 j] - in float32 before the one rounding to half. The fused q k v
 * product's q and k (parts 2), or the cross-attention's q (parts 1, no cs) */
int ns_msfxs_rms_rope(ns_gpu* g, void* x, int64_t M, int64_t ld, int64_t C, int parts, const float* w0, const float* w1, float eps, const float* cs,
                      int64_t T);

/* A command graph: recording g's queue begins (*graph); ends, finalized into *exec; launched on g's queue; freed */
int ns_msfxs_graph_begin(ns_gpu* g, void** graph);
int ns_msfxs_graph_end(ns_gpu* g, void* graph, void** exec);
int ns_msfxs_graph_launch(ns_gpu* g, void* exec);
void ns_msfxs_graph_free(void* exec);

#ifdef __cplusplus
}
#endif
