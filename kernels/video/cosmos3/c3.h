/* c3.h: the Cosmos3 engine's own kernels (video/cosmos3), beside the shared diffusion kernels (nsd.h). Bound by its
 * crate by name (video/cosmos3/src/ffi.rs). Half is IEEE binary16; every call is queued on the GPU's queue (the caller
 * syncs) and returns 0, or -1 with the reason in ns_last_error(). */
#ifndef NS_VIDEO_C3_H
#define NS_VIDEO_C3_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* ---- the transformer's ------------------------------------------------------------------------------------------ */
/* out [rows, cols] half = q [rows, cols] int8 x s[row] (float32), rounded to bfloat16 first (what the reference's
 * int8 weights are), then to half */
int ns_video_c3_i8_rows_half(ns_gpu* g, const int8_t* q, const float* s, int64_t rows, int64_t cols, void* out);
/* GQA keys / values to every query head: dst [rows, hkv * rep * D] half (rows dst_rs halves apart) = src's heads
 * (rows src_rs apart), head h of dst reading src head h / rep */
int ns_video_c3_kv_expand(ns_gpu* g, const void* src, int64_t src_rs, int64_t rows, int64_t hkv, int64_t rep, int64_t D, void* dst, int64_t dst_rs);
/* x [M, C] float32 += v [C] float32 on every row */
int ns_video_c3_add_row(ns_gpu* g, float* x, int64_t M, int64_t C, const float* v);
/* float32 <-> half, n values */
int ns_video_c3_to_half(ns_gpu* g, const float* x, void* out, int64_t n);
int ns_video_c3_to_float(ns_gpu* g, const void* x, float* out, int64_t n);
/* causal attention of the text pathway (L rows, query row i over keys 0..i), GQA: q rows qs halves apart (Hq heads of
 * 128), k and v rows kvs apart (Hkv heads), out [L, Hq 128] half rows o_rs apart; float32 softmax. A sub-group of 16 a
 * (head, row), 8 features a lane: the prompt's few thousand rows, once a prompt */
int ns_video_c3_attn_causal(ns_gpu* g, const void* q, int64_t qs, const void* k, const void* v, int64_t kvs, int64_t L, int64_t Hq, int64_t Hkv,
                            void* out, int64_t o_rs);
/* x [n] float32 += y [n] float32 */
int ns_video_c3_add_f32(ns_gpu* g, float* x, const float* y, int64_t n);

/* ---- the video VAE's (Wan2.2's decoder): channels-last volumes [T, H, W, C] of half ------------------------------ */
/* out [T + 2, H + 2 sp, W + 2 sp, C] = the two frames before (prev [2, H, W, C], or zeros when NULL), then x, each
 * frame with a border of sp zero pixels: the input of a causal 3-D convolution of the stream (sp 1: 3x3x3; 0: 3x1x1) */
int ns_video_c3_pad_stream(ns_gpu* g, const void* prev, const void* x, int64_t T, int64_t H, int64_t W, int64_t C, int sp, void* out);
/* out [N, C] = x / max(|x|, 1e-12) * sqrt(C) * gamma (F.normalize over the channels, WanRMS_norm), then SiLU when silu;
 * C at most 1024 */
int ns_video_c3_rms_channels(ns_gpu* g, const void* x, int64_t N, int64_t C, const float* gamma, int silu, void* out);
/* out [N, 2H, 2W, C] = x [N, H, W, C] repeated 2 x 2 (nearest-exact at scale 2) */
int ns_video_c3_up2(ns_gpu* g, const void* x, int64_t N, int64_t H, int64_t W, int64_t C, void* out);
/* DupUp3D added: out [To, H fs, W fs, Co] += x [T, H, W, Ci] with output channel o, frame offset it, row offset ih and
 * column offset iw reading input channel (((o ft + it) fs + ih) fs + iw) / (Co ft fs fs / Ci); output frame
 * t ft + it - skip (the first chunk drops ft - 1 frames) */
int ns_video_c3_dupup_add(ns_gpu* g, void* out, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, int64_t Co, int64_t ft, int64_t fs,
                          int64_t skip);
/* out [2T, P, C] = x [T, P, 2C] with frame 2t + j taking channels j C .. (j + 1) C of frame t (the time upsample) */
int ns_video_c3_time_interleave(ns_gpu* g, const void* x, int64_t T, int64_t P, int64_t C, void* out);
/* the decoder's last step: x [F, h, w, 12] half (patch 2 unpatchified: pixel (2y + b, 2x + a) of colour c is channel
 * c 4 + a 2 + b) -> out float32 PLANAR [3, F, 2h, 2w] = clamp(x, -1, 1) / 2 + 1/2 */
int ns_video_c3_unpatch_out(ns_gpu* g, const void* x, int64_t F, int64_t h, int64_t w, float* out);

/* ---- the video VAE's encoder (Wan2.2's, for image / video conditioning) ------------------------------------------- */
/* the encoder's input: frames float32 PLANAR [3, F, H, W] in [-1, 1] -> out half [F, H/2, W/2, 12], channel
 * c 4 + a 2 + b holding colour c at pixel (2y + b, 2x + a) (patchify, patch 2) */
int ns_video_c3_patch_in(ns_gpu* g, const float* x, int64_t F, int64_t H, int64_t W, void* out);
/* out [N, H + 1, W + 1, C] = x [N, H, W, C] with a zero row below and a zero column right (ZeroPad2d((0, 1, 0, 1))) */
int ns_video_c3_pad_rb(ns_gpu* g, const void* x, int64_t N, int64_t H, int64_t W, int64_t C, void* out);
/* AvgDown3D added: out [To, H / fs, W / fs, Co] += the mean of x [T, H, W, Ci] over each output channel's group of
 * g = Ci ft fs fs / Co merged channels, merged channel ((c ft + it) fs + ih) fs + iw reading x's channel c at frame
 * t' ft + it - pad (zero before the first: pad = (ft - T % ft) % ft), row h' fs + ih, column w' fs + iw;
 * To = (T + pad) / ft */
int ns_video_c3_avgdown_add(ns_gpu* g, void* out, const void* x, int64_t T, int64_t H, int64_t W, int64_t Ci, int64_t Co, int64_t ft, int64_t fs);

/* ---- the sound decoder's (Oobleck), float32 [C, L] -------------------------------------------------------------- */
/* out = x + inv_beta[c] sin^2(alpha[c] x) (SnakeBeta, alpha and inv_beta = 1 / (beta + 1e-9) given per channel) */
int ns_video_c3_snake_beta(ns_gpu* g, const float* x, int64_t C, int64_t L, const float* alpha, const float* inv_beta, float* out);

#ifdef __cplusplus
}
#endif
#endif
