/* silo.h: the glm5next engine's silo - kernels for the files the shared ones (glm.h) do not cover, in their own
 * library (dist/silo/libnextsycl-glm5next.so, opened by the engine at load; without it the engine runs on the shared
 * kernels alone, which read the IQ2 files). The REAP-50 GGUFs (IQ3_M, Q3_K_M, IQ4_XS, Q4_K_S, Q4_K_M) store their
 * matrices in IQ3_S / IQ4_XS / IQ4_NL / Q4_0 / Q5_0 and their experts' down in IQ3_S or Q6_K. Each op says what it
 * covers (`_supported`); the engine keeps the shared kernel for everything else. */
#ifndef NS_LLM_GLM5NEXT_SILO_H
#define NS_LLM_GLM5NEXT_SILO_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* n values of a ggml-typed tensor into float32 (dequant.cpp; the shared one is ns_dequant): ggml's dequantize_row_*
 * arithmetic, a work-item a block. Covers Q4_0 (2), Q5_0 (6), IQ4_NL (20), IQ3_S (21), IQ4_XS (23); n a multiple of
 * the type's block (32, or 256 for IQ3_S / IQ4_XS) */
int ns_llm_glm5next_dequant_supported(int type);
int ns_llm_glm5next_dequant(ns_gpu* g, int type, const void* src, size_t n, float* dst);

/* n values (a multiple of 256) of a Q6_K matrix into half, for a prompt chunk's half GEMMs (the shared
 * ns_dequant_f16 takes Q6_K only in a build with STRATA_Q6K_EXPERTS): each value ggml's, rounded to half */
int ns_llm_glm5next_dequant_f16_supported(int type);
int ns_llm_glm5next_dequant_f16(ns_gpu* g, int type, const void* src, int64_t n, uint16_t* dst);

/* a layer's routed experts at decode widths (moe.cpp) for the type pairs ns_moe_grouped does not take: gate | up
 * IQ3_S or Q4_K with down IQ3_S or Q6_K (the IQ3_M and Q4_K_M files). ns_moe_grouped's contract: the expert blobs
 * [gate | up | down] at grp_ptr, grp_start [groups + 1], n_groups (one int), ent_dst / ent_tok [entries], x_q8_1 the
 * tokens' q8_1 rows, out [., n_embd] unweighted rows; limit > 0 clamps the SwiGLU as GLM's; phase 0 both halves, 1
 * gate | up and the activation (into the scratch), 2 down. A row's sums are in an order fixed by the kernel alone (16
 * lanes), so rows do not depend on how many entries a launch has */
int ns_llm_glm5next_moe_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
size_t ns_llm_glm5next_moe_scratch_bytes(int64_t entries, int64_t n_ff);
int ns_llm_glm5next_moe(ns_gpu* g, int gu_type, int d_type, int64_t n_embd, int64_t n_ff, const uint64_t* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t groups, int64_t entries, const void* x_q8_1,
                        void* scratch, float* out, float limit, int phase);
/* down alone from q8_1 activations already in place (hq: [entries][n_ff / 32] blocks) - after the shared kernels'
 * phase 1, whose gate | up is faster than moe.cpp's */
int ns_llm_glm5next_moe_down(ns_gpu* g, int gu_type, int d_type, int64_t n_embd, int64_t n_ff, const uint64_t* grp_ptr, const int32_t* grp_start,
                             const int32_t* n_groups, const int32_t* ent_dst, int64_t groups, int64_t entries, const void* hq, float* out);

/* y [ncols, n_out] = W [n_out, n_in] . x [ncols, n_in] float32, ncols 1..8, n_in a multiple of 256 (mmv.cpp): the
 * dense IQ3_S matrices at decode widths (the shared iq_mmvq reads its grid from global memory). A column's sum is in an
 * order fixed by the kernel alone, so rows do not depend on ncols */
int ns_llm_glm5next_mmv_supported(int type);
int ns_llm_glm5next_mmv(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
/* the IQ3_S float-activation products' (mmv, kda_inproj) weight decode: 0 the byte grid times the sign (iq3s_group), 1
 * the grid as floats in local memory with the sign put on by a sign-bit flip (iq3s_group_f), 2 the byte grid with the
 * flip (iq3s_group_s) - the same weights bit for bit. on 0..2 sets it for the process, -1 only reads it (at first use
 * NS_GLM_IQ3S_FGRID, default 0); returns the setting */
int ns_llm_glm5next_iq3s_fgrid(int on);


/* KDA decode fusions (kda.cpp), each bit-for-bit the products it replaces (the kernels harness proves it):
 *
 * kda_fbgb: ssm_f_b and ssm_g_b (IQ4_NL [n_out, 128]) on their own inputs x_f / x_g [ncols, 128] float32 in ONE launch,
 * the activations quantized to q8_1 inside (the same arithmetic as ns_quantize_q8_1) and the rows read as the shared
 * mmvq reads them (4 lanes a row for a 128-value row), so y_f / y_g [ncols, n_out] equal quantize + ns_mmvq for each.
 * Supported: IQ4_NL (20), n_in 128, n_out a multiple of 8, ncols 1..8. */
int ns_llm_glm5next_kda_fbgb_supported(int type, int64_t n_in, int64_t n_out, int64_t ncols);
int ns_llm_glm5next_kda_fbgb(ns_gpu* g, const void* w_f, const void* w_g, const float* x_f, const float* x_g, float* y_f, float* y_g, int64_t n_in,
                             int64_t n_out, int64_t ncols);

/* kda_inproj: up to 8 matrices on the same input in ONE launch, each as its own product runs: IQ3_S (21) as mmv.cpp's
 * (float activations x [ncols, n_in]), Q4_K (12) as the shared mmvq's (q8_1 activations x_q8_1, the quantization of
 * the same x by ns_quantize_q8_1). y [ncols, rows] each. n_in a multiple of 256, rows a multiple of 4, ncols 1..8 */
typedef struct {
    int type;
    const void* w;
    float* y;
    int64_t rows;
} ns_llm_glm5next_mat;
int ns_llm_glm5next_kda_inproj_supported(const int* types, const int64_t* rows, int n, int64_t n_in, int64_t ncols);
int ns_llm_glm5next_kda_inproj(ns_gpu* g, const ns_llm_glm5next_mat* mats, int n, const float* x, const void* x_q8_1, int64_t n_in, int64_t ncols);

/* gate | up of a layer's routed experts at decode widths with the SwiGLU and its q8_1 quantization in the same launch
 * (the shared ns_moe_grouped phase 1 is gate | up, then a quantize launch): the same table / contract as ns_moe_grouped
 * and the same scratch (gate, up, h float32 [entries][n_ff] 256-byte aligned, then h as q8_1), bit for bit what phase 1
 * leaves in h and its q8_1 rows. Supported: IQ3_S (21) or Q4_K (12) gate | up, n_embd a multiple of 256, n_ff a multiple
 * of 32, at most 8 entries a group (a decode pass) */
int ns_llm_glm5next_moe_guq_supported(int gu_type, int64_t n_embd, int64_t n_ff);
int ns_llm_glm5next_moe_guq(ns_gpu* g, int gu_type, int64_t n_embd, int64_t n_ff, const uint64_t* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* ent_tok, int64_t groups, int64_t entries, const void* x_q8_1, void* scratch, float limit);

#ifdef __cplusplus
}
#endif
#endif
