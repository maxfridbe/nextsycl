/* vi.h: the voice isolator engine's own kernels (audio/voiceisolator; Inworld's band-split dual-path network over the
 * 48 kHz STFT), bound by its crate by name (audio/voiceisolator/src/ffi.rs). Every value is float32; every call is
 * queued on the GPU's own queue and returns 0, or -1 with the reason in ns_last_error().
 *
 * Tokens are rows of `width` floats. A chunk's tokens are laid out band-major: row (c * bands + b) * F + f is chunk
 * c's band b at frame f, so a band's frames are a run of rows (the time sequences) and a frame's bands are rows F
 * apart (the band sequences). The kernels that walk a sequence take its geometry as
 *   seqs = na * nc sequences of `len` tokens: sequence q = (a, c) = (q / nc, q % nc) starts at row a * sa + c * sc,
 *   its token t at that row + t * st
 * (time: na = chunks * bands, sa = F, nc = 1, st = 1; band: na = chunks, sa = bands * F, nc = F, sc = 1, st = F). */
#ifndef NS_AUDIO_VI_H
#define NS_AUDIO_VI_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* c_i (+)= a_i . op(b_i) for i < batch, row-major float32 (oneMKL): a_i [M, K] (rows lda apart) at a + i * sa;
 * op(b) = b^T with b_i [N, K] (rows ldb apart) when trans_b, else b_i [K, N]; c_i [M, N] (rows ldc apart) at c + i * sc;
 * beta 0 overwrites, 1 accumulates (a bias filled first) */
int ns_audio_vi_gemm(ns_gpu* g, int trans_b, int64_t M, int64_t N, int64_t K, const float* a, int64_t lda, int64_t sa,
                     const float* b, int64_t ldb, int64_t sb, float* c, int64_t ldc, int64_t sc, float beta, int64_t batch);

/* out[i][r][j] = bias[i * sbias + j] for i < batch, r < rows, j < n; out_i at out + i * sout, rows ldo apart */
int ns_audio_vi_fill_bias(ns_gpu* g, float* out, int64_t batch, int64_t rows, int64_t n, int64_t ldo, int64_t sout, const float* bias,
                          int64_t sbias);

/* Layer norm of rows [rows, C] (rows ldx / ldo apart; in place when out == x): y = (x' - mean) / sqrt(var + eps) * w + b
 * with x' = x * (1 + pre_scale) + pre_shift when pre_scale is given (the decoder's modulation; C floats each). Row r takes
 * the weights of group r / group_rows (w, b at + group * C): one set for the whole tensor, or one a band */
int ns_audio_vi_layer_norm(ns_gpu* g, const float* x, int64_t ldx, int64_t rows, int64_t C, const float* w, const float* b, int64_t group_rows,
                           float eps, const float* pre_scale, const float* pre_shift, float* out, int64_t ldo);

/* The band encoders' inputs: spec [frames, bins, 2] (each frame's complex bins, as view_as_real gives them) cut at
 * edges [bands + 1]; band b's 2 w values of a frame (w = its bins) layer-normed with its own weights (lnw, lnb [bands,
 * kmax], eps) into out [bands, frames, kmax], zeros past 2 w (kmax >= 2 * the widest band) */
int ns_audio_vi_band_in(ns_gpu* g, const float* spec, int64_t frames, int64_t bins, int64_t bands, const int32_t* edges, const float* lnw,
                        const float* lnb, int64_t kmax, float eps, float* out);

/* Rotary positions on the query and key heads of qkv rows [rows, ld] (query at column 0, key at column `width`):
 * token t of each time sequence (rows `len` a sequence) rotated by position t, halves (i, D / 2 + i) of each head of
 * D, with cs [len, D / 2, 2] (cos, sin) */
int ns_audio_vi_rope(ns_gpu* g, float* qkv, int64_t ld, int64_t rows, int64_t len, int64_t heads, int64_t D, int64_t width, const float* cs);

/* Row softmax of scores [rows, n] (rows ld apart), in place, of s * scale; causal: row r (its position r % len, len
 * = n) sees columns 0 ..= r % n only (the rest 0) */
int ns_audio_vi_softmax(ns_gpu* g, float* s, int64_t ld, int64_t rows, int64_t n, float scale, int causal);

/* Exclusive self attention: o -= (o . v / max(v . v, 1e-6)) v for each token's head of D (o rows ldo apart, v rows
 * ldv apart) */
int ns_audio_vi_exclusive(ns_gpu* g, float* o, int64_t ldo, const float* v, int64_t ldv, int64_t rows, int64_t heads, int64_t D);

/* Full attention over short sequences (len <= 64, D == 64): q, k, v the columns 0, width, 2 width of qkv rows (ld
 * apart), out rows [., heads * D] (ldo apart) at the same rows; the sequences by the header's geometry; exclusive:
 * the exclusive projection after it */
int ns_audio_vi_attention_short(ns_gpu* g, const float* qkv, int64_t ld, int64_t width, float* out, int64_t ldo, int64_t na, int64_t sa,
                                int64_t nc, int64_t sc, int64_t len, int64_t st, int64_t heads, int64_t D, float scale, int exclusive);

/* GELU (erf) in place over n floats */
int ns_audio_vi_gelu(ns_gpu* g, float* x, int64_t n);

/* dst[r][j] += src[r][j] for r < rows, j < n (rows ldd / lds apart) */
int ns_audio_vi_add(ns_gpu* g, float* dst, int64_t ldd, const float* src, int64_t lds, int64_t rows, int64_t n);

/* Mamba's depthwise causal convolution (kernel 4) and SiLU along each sequence: x rows (ldx apart) hold u in their
 * first `inner` columns; out [rows, inner] (ldo apart) = silu(bias + sum_k w[c][k] u[t - 3 + k]) forward, or with u[t + 3
 * - k] when reverse (the scan of the flipped sequence, flipped back); u outside the sequence is 0, or (forward, t < 3)
 * the carried tail [seqs, 3, inner] when tail is given */
int ns_audio_vi_conv_silu(ns_gpu* g, const float* x, int64_t ldx, int64_t inner, const float* w, const float* bias, int64_t na, int64_t sa,
                          int64_t nc, int64_t sc, int64_t len, int64_t st, int reverse, const float* tail, float* out, int64_t ldo);

/* The tail Mamba carries to a stream's next lane: u's three values before token `at` + 1 of each time sequence ([seqs,
 * 3, inner]; zeros before the sequence) */
int ns_audio_vi_conv_tail(ns_gpu* g, const float* x, int64_t ldx, int64_t inner, int64_t na, int64_t sa, int64_t nc, int64_t sc, int64_t st,
                          int64_t at, float* tail);

/* The selective scan along each sequence (reverse: from its end): with delta = softplus(dt[t][c]) (dt rows lddt apart),
 * B, C the columns [r, r + n) and [r + n, r + 2 n) of xp rows (ldxp apart), h = exp(delta a[c][.]) h + delta u B,
 * y = (C . h + d[c] u) * silu(z) (u rows ldu apart, z rows ldz apart), y rows ldy apart; n <= 16. h starts from h_in
 * [seqs, inner, n] (or 0); h_out, when given, takes h after token `at` */
int ns_audio_vi_scan(ns_gpu* g, const float* u, int64_t ldu, const float* dt, int64_t lddt, const float* xp, int64_t ldxp, int64_t r,
                     const float* z, int64_t ldz, const float* a, const float* d, int64_t inner, int64_t n, int64_t na, int64_t sa, int64_t nc,
                     int64_t sc, int64_t len, int64_t st, int reverse, const float* h_in, float* h_out, int64_t at, float* y, int64_t ldy);

/* The decoder's outputs into raw [frames, bins, 4]: y [bands, frames, ld] (band b's 4 w outputs of a frame, bin-major
 * (bin, 4) as the head's reshape reads them), edges [bands + 1] */
int ns_audio_vi_gather_raw(ns_gpu* g, const float* y, int64_t ld, int64_t frames, int64_t bins, int64_t bands, const int32_t* edges, float* raw);

#ifdef __cplusplus
}
#endif
#endif
