/* nc.h: the nemochonk engine's own kernels (NemoChonk / Mistral 5 Nano: hyper-connection streams, gated delta-product
 * layers, MQA attention with a DSA indexer, latent MoE), its C ABI, bound by its crate by name
 * (llm/nemochonk/src/ffi.rs). The products from the stored blocks, the norms and the MoE combine are the glm5next
 * engine's generic ones (glm.h). Float32 activations, row-major, all queued on the GPU's queue; 0 or -1 (the reason:
 * ns_last_error). After llama.cpp's src/models/nemochonk.cpp (PR 35028) and its ggml ops. */
#ifndef NS_NC_H
#define NS_NC_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* The hyper-connection streams X [T][C][3] (llama.cpp's layout: a channel's three streams together). init: every stream
 * = x [T][C]. read: y [T][C] = rms_norm(sum_s w[s] X[.][.][s]) * nw. write: X[i] = sum_j mix[3 i + j] X[j] + w[i] u */
int ns_nc_hc_init(ns_gpu* g, const float* x, float* X, int64_t T, int64_t C);
int ns_nc_hc_read(ns_gpu* g, const float* X, const float* w, const float* nw, float* y, int64_t T, int64_t C, float eps);
int ns_nc_hc_write(ns_gpu* g, float* X, const float* mix, const float* w, const float* u, int64_t T, int64_t C);

/* The delta-product layer's causal conv over q | k | v (q [T][Dq], k [T][Dk], v [T][Dv]: D = Dq + Dk + Dv channels)
 * after the k-1 inputs before them (state [k-1][D], oldest first; updated to the last k-1): out [T][D] =
 * silu(sum_j in[t - k + 1 + j][c] w[c][j]). snap (nullable): the state after each row but the last, [T-1][k-1][D] */
int ns_nc_gdp_conv(ns_gpu* g, const float* q, const float* k, const float* v, int64_t Dq, int64_t Dk, int64_t Dv, float* state, const float* w, float* out,
                   int64_t T, int kc, float* snap);
/* Each of `rows` 128-value rows a token (row r of token t at x + t * stride + 128 r) divided by max(|row|, eps) (ggml's
 * l2_norm) */
int ns_nc_l2_rows(ns_gpu* g, float* x, int64_t T, int64_t stride, int64_t rows, float eps);
/* The gates: eg [T][H] = exp(softplus(alpha + dt_bias) * a) (the decay); beta [T][n_beta] = sigmoid(beta), in place */
int ns_nc_gdp_gates(ns_gpu* g, const float* alpha, const float* dt_bias, const float* a, float* eg, float* beta, int64_t T, int64_t H, int64_t n_beta);
/* The gated delta-product scan (state S [H][128][Dv] float32, key 128): per row t and head h the state decayed by eg[t][h],
 * then R delta-rule updates (k_j, v_j, beta_j: S += k_j (beta_j (v_j - S^T k_j))^T), then o [T][H][Dv] = S^T q / sqrt(128).
 * The row's q at x + t xs + 128 h, k_j at + Dq + 128 (j H + h), v_j at + Dq + R H 128 + Dv (j H + h); beta [T][R][H].
 * Dv 64. snap (nullable): S after each row but the last, [T-1][H][128][Dv] */
int ns_nc_gdp_scan(ns_gpu* g, const float* x, int64_t xs, const float* eg, const float* beta, float* S, float* o, int64_t T, int64_t H, int64_t R,
                   int64_t Dv, float* snap);
/* The layer's output: y [T][H d] = rms_norm(o * silu(z)) * w, the norm over each head's d values */
int ns_nc_gdp_out(ns_gpu* g, const float* o, const float* z, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps);

/* relu^2 behind a soft cap (llama.cpp's relu clamp): x = relu(limit tanh(x / limit))^2 (limit <= 0: relu(x)^2); the _f16
 * form writes the half result to y */
int ns_nc_relu2c(ns_gpu* g, float* x, int64_t n, float limit);
int ns_nc_relu2c_f16(ns_gpu* g, const float* x, uint16_t* y, int64_t n, float limit);

/* The routing: per row of logits [T][E], p = sigmoid(logit); the K experts of the largest p + bias (the lower index on a
 * tie), in that order, into ids [T][K]; their p (renormalized to sum 1 when norm) times scale into w [T][K] */
int ns_nc_route(ns_gpu* g, const float* logits, const float* bias, int64_t T, int64_t E, int64_t K, int norm, float scale, int32_t* ids, float* w);

/* The caches (half, [cap][D] a layer): rows k, v [T][D] and the indexer's keys ik [T][DI] (nullable) at positions p0.. */
int ns_nc_kv_store(ns_gpu* g, const float* k, const float* v, const float* ik, void* kc, void* vc, void* ikc, int64_t T, int64_t D, int64_t DI, int64_t p0);
/* The DSA indexer's scores for rows t0 .. t0 + R of a pass (positions p0 + t): score [R][ld], key s < n:
 * wscale sum_h w[t][h] relu(q[t][h] . ik[s]) for s <= p0 + t, -inf after (q [T][Hi][128], w [T][Hi], ik the half cache) */
int ns_nc_idx_score(ns_gpu* g, const float* q, const float* w, const void* ikc, float* score, int64_t t0, int64_t R, int64_t Hi, int64_t n, int64_t ld,
                    int64_t p0, float wscale);
/* Attention of rows q [T][Hq][256] at positions p0.. against the half caches [cap][256] (one key head, no positions,
 * scale 1/16): row t's keys every position <= p0 + t, or (sel not null and more than K of them) the K at sel [T][K].
 * The keys cut in runs of `split` (scratch: ns_nc_attn_scratch floats), merged into out [T][Hq][256] */
int64_t ns_nc_attn_scratch(int64_t T, int64_t Hq, int64_t keys, int64_t split);
int ns_nc_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, const int32_t* sel, int64_t K, int64_t T, int64_t Hq, int64_t p0, int64_t split,
               float* out, float* scratch);

/* The same attention over a cache in two tiers: positions below D from kc / vc (VRAM), positions D.. from kx / vx at
 * pos - D (pinned host memory read in place, or a prompt pass's stage of the picked ones with sel renumbered there) */
int ns_nc_attn_tiered(ns_gpu* g, const float* q, const void* kc, const void* vc, const void* kx, const void* vx, int64_t D, const int32_t* sel, int64_t K,
                      int64_t T, int64_t Hq, int64_t p0, int64_t split, float* out, float* scratch);
/* ns_nc_kv_store with the keys and values at rows pk.. of kc / vc and the indexer's keys at rows pi.. of ikc (a pass's rows
 * into a scratch laid out as a tier, the indexer's keys into their cache) */
int ns_nc_kv_store2(ns_gpu* g, const float* k, const float* v, const float* ik, void* kc, void* vc, void* ikc, int64_t T, int64_t D, int64_t DI, int64_t pk,
                    int64_t pi);
/* A prompt pass's picks in the host tier, for its stage: flags[p - D] = 1 for every sel [T][K] entry p >= D of a row with
 * more than K causal keys (rows at positions p0..; flags zero before) */
int ns_nc_kv_mark(ns_gpu* g, const int32_t* sel, int64_t K, int64_t T, int64_t p0, int64_t D, int32_t* flags);
/* The marked positions numbered (one work-group): flags[i] = its stage slot (in position order) or -1, list[slot] = D + i
 * (the first cap), count[0] = how many */
int ns_nc_kv_scan(ns_gpu* g, int32_t* flags, int64_t n, int64_t D, int32_t* list, int64_t cap, int32_t* count);
/* The n listed positions' key and value rows (half, 256) from the host tier kx / vx (at pos - D) into the stage ks / vs */
int ns_nc_kv_gather(ns_gpu* g, const void* kx, const void* vx, int64_t D, const int32_t* list, int64_t n, void* ks, void* vs);
/* sel renumbered into the stage: every entry p >= D of the marked rows -> D + slots[p - D] */
int ns_nc_kv_remap(ns_gpu* g, int32_t* sel, int64_t K, int64_t T, int64_t p0, int64_t D, const int32_t* slots);

#ifdef __cplusplus
}
#endif
#endif
