# NemoChonk-Nano-95B-A7B (Mistral 5 Nano Preview): port notes

Engine: `llm/nemochonk` (arch `nemochonk`), its kernels `kernels/llm/nemochonk/nc.cpp` (in the llm library) and its silo
`kernels/llm/nemochonk/silo/` (`dist/silo/libnextsycl-nemochonk.so`). Two files of the same model on hardac1:

| file | where | size | what |
|---|---|---|---|
| `aimlapi/NemoChonk-Nano-95B-A7B-Uncensored-GGUF`, `...-Uncensored-Q4_K_M-0000{1,2}-of-00002.gguf` (revision 3586e682) | `/var/mnt/2TBSSD/nextsycl-models/nemochonk-nano-95b-a7b-uncensored-q4km` | 59.05 GB (54.98 GiB of tensors) | an "uncensored" edit of the Preview, Q4_K_M with an imatrix: Q4_K / Q6_K matrices (routed ups Q4_K, downs Q4_K / Q6_K), F16 hyper-connection mixes; no MTP block |
| `foobarbif/Mistral-5-Nano-NemoChonk-95B-A7B-B70-GGUF`, `...-MXFP4_MOE-0000{1,2}-of-00002.gguf` (revision 512f6da9) | `/var/mnt/4TBSSD/nextsycl-models/nemochonk-nano-95b-a7b-mxfp4` | 55.18 GB (51.4 GiB) | the stock Preview: routed experts in Mistral's own MXFP4, everything else Q8_0, the MTP block (blk.40) |

sha256s checked against the repositories' LFS ids at download. Base model `mistralai/NemoChonk-Nano-95B-A7B-Preview`
(Hugging Face createdAt 2026-12-16). **Licence:** Mistral 5 Ecosystem Open-Weight License (both repos carry it): MIT-like
use, change and redistribution; a business that offers the model as a service to third parties (Model-as-a-Service), or
one above $1B revenue, needs a commercial licence from Mistral. Running it on the user's own box is fine.

## The model (from the files' metadata and tensors, and llama.cpp's src/models/nemochonk.cpp)

- 40 layers of width 3,072 over **three hyper-connection streams** (`hyper_connection.count` 3, llama.cpp's layout
  `[tokens][3072][3]`): the embedding copied to all three; a layer *reads* them as `rms_norm(sum_s w_s X_s) * norm`
  (`hc_*_read` 3 weights) and *writes* back `X_i = sum_j mix[i][j] X_j + w_i * out` (`hc_*_mix` 3 x 3, `hc_*_write` 3);
  the head reads with `hc_head_read` and `output_norm`. Vocabulary 262,144 (Tekken v15, pre-tokenizer `tekken-num3`).
- **32 gated delta-product layers** (`ssm_*`; llama.cpp's build_gdp, "GDP"): q (24 heads x 128), three keys (3 x 24 x 128)
  and three values (3 x 24 x 64) from one causal conv of 4 + SiLU over the 16,896 channels, q and k L2-normed (eps 1e-6),
  beta = sigmoid(W_b x) (72 = 3 a head), the decay exp(softplus(W_a x + dt_bias) * A) applied once a token, then **three
  delta-rule updates** of the state [128][64] a head (llama.cpp runs the gated-delta-net op over 3 x the tokens with q
  zero on the first two and the decay zero on the last two), read with q after the last, scaled 1/sqrt(128) (the padded
  value width); the output `rms_norm(o * silu(W_g x)) * w` per head of 64, then W_o.
- **8 attention layers** (3, 7, 12, 17, 22, 27, 32, 36): 16 query heads of 256 on **one** key head, no positions, scale
  1/16, and a **DSA lightning indexer** (4 heads of 128, top_k 2,048): its keys `LayerNorm(W_k x)` (with bias, eps 1e-6)
  cached beside the keys, its queries `W_qb LayerNorm(x)`, its head weights `W_p x / sqrt(512)`; a key's score
  `sum_h w_h relu(q_h . k)`; once a pass's keys pass 2,048 each row attends to the top 2,048 of its causal keys (every
  causal key while it has no more - dense attention equals DSA up to 2,048 tokens).
- **Feed-forwards**: layers 0, 1, 38, 39 a dense relu^2 FFN of 12,288; layers 2, 6, 11, 16, 21, 26, 31, 35 none; the
  other 28 a **latent MoE**: 10 of 512 experts (sigmoid router in float32, `exp_probs_b` added for the choice only,
  weights renormalized x 3.16), the token projected to a latent of 768, each expert relu^2(up 4,096) then down, the sum
  RMS-normed (`ffn_routed_norm`) and projected back, plus a relu^2 shared expert of 4,096 on the full width. The router
  and the latent read the streams **before the layer's mixer** (`hc_moe_read`, `ffn_pre_exp_norm`); the shared expert
  the read after it. relu^2 everywhere behind llama.cpp's soft cap, `relu(16 tanh(x / 16))^2`.
- **MTP** (the MXFP4_MOE file's blk.40, `nextn_predict_layers` 1, llama.cpp's build_mtp): `eh_proj(enorm(embed(t)) |
  hnorm(h))` with h the trunk's normed output of the position before, then one attention layer (with its indexer) and one
  latent-MoE layer on a single stream, `shared_head_norm`, the output head. Drafts chain on its own normed output.
- Chat template (`nextsycl_tok::nemochonk_chat`, after PR 35028's mistralai-NemoChonk.jinja; the aimlapi file embeds a
  text-only cut of it): `<s>`, `[SYSTEM_PROMPT]...`, before the first user turn `[AVAILABLE_TOOLS][...]` and
  `[MODEL_SETTINGS]{"reasoning_effort": "low|high|max"}`, `[INST]...[/INST]` turns (the user-turn marker in `USER_TURNS`:
  prompt caching), `[THINK]...[/THINK]` thinking, `[TOOL_CALLS]name[ARGS]{json}` calls, `[TOOL_RESULTS]`. The request's
  effort: low -> low, medium / high -> high, max -> max. The model thinks briefly even at low.

## The engine

nemotronh's engine shape (its load plan, chunked prompt passes pipelined over the GPUs, per-GPU arenas, the draft
block), with: the streams `[t][3072][3]` as the hop between GPUs; the gated delta product (nc.cpp: its conv over the three
projections' outputs, the L2 norms, the gates, the scan - a sub-group of 16 lanes two value columns of a head, each lane 8
of the 128 key rows, the glm5next KDA scan's layout - with per-row snapshots for a verify pass's rollback); MQA attention
over every causal key or the indexer's picks (nc.cpp: a work-group a row and a run of 512 keys - 128 for decode rows - 16
sub-groups one head each over 16-key tiles in local memory, the runs merged); the indexer's scores in blocks of rows
(64 MiB at a time) and the glm5next engine's top-K; the routing on the GPU (a work-group a row).

The silo (rule 6): the shared decode products have no Q3_K or MXFP4, so `mmvq.cpp` is the ricursive silo's copied (Q3_K -
Q6_K, the IQ types) with the deepseek41 silo's MXFP4 reader and a Q8_0 one added, plus the routed experts' form
(`ns_ncs_mmvq_ids`: an entry an expert id and an activation column); `dequant.cpp` the ricursive silo's expansion to half
with MXFP4 added; `moe.cpp` the nemotronh silo's prompt-pass experts on XMX (a launch a projection, the experts' blocks
decoded into local memory) with decoders for Q3_K / Q4_K / Q5_K / Q6_K / Q8_0 / MXFP4 and the relu clamp on the up's half
output. Without the silo the engine refuses these files (no product for their types).

**Host tier** (one GPU without the room, the Q3_K_M on the B70): the MoE layers' routed experts from the last layer back
go to pinned host memory, as few as let the smallest prompt chunk fit (NS_NC_HOST forces a count), sized at load: the
pinned bytes plus 8 GiB must stay under MemAvailable, else the load is refused (no OOM). Decode reads the chosen experts
in place over PCIe (the wide decode products stream them at the link's rate); prompt passes copy each group of 64 in-use
experts into VRAM slots with one DMA copy an expert, then run the XMX products there - read in place, a block a lane, the
XMX kernel ran at a few GB/s (8K prompt pp 46.5 -> 556 tok/s with the slots, the same greedy text).

Memory: weights 54.6 GiB (aimlapi Q4_K_M) / 48.9 GiB (MXFP4_MOE trunk; 50.6 with the MTP block) over the two cards; the
IQ2_XXS 26.1 GiB on the B70 (4.4 GiB free after the load, before any session); the Q3_K_M 44.0 GiB of which 14.9 GiB (10
MoE layers' experts) in pinned host memory, 29.1 GiB on the B70 (1.8 GiB free after the load at prompt chunks of 1,024). A token of
context costs **10 KiB** (8 attention layers x (256 + 256 keys and values + 128 indexer keys) x 2 bytes; + 1.25 KiB with the
MTP block's caches); the delta-product state is fixed, 31.6 MB a session (32 x (3 x 16,896 conv inputs + 24 x 128 x 64
state) x 4 bytes). So 128K of context is 1.25 GiB, 256K 2.5 GiB.

## Reference and parity method

llama.cpp at PR 35025's head c6d7b7c (PR 35028's nemochonk arch plus the GDP "recurrent replay"), in
`/var/mnt/4TBSSD/nemochonk-work/llama.cpp-nc`, built CPU-only for the dumps (`reference/nemochonk/nc-dump.sh`: the tool is
`reference/inkling2/ink-dump.cpp`, in a container capped at 24 GiB, `--no-repack` so the weights stay memory-mapped) and
with Vulkan for its speed and perplexity on the same cards (`build-vk`). PR 35025's loader takes a file with an MTP block
only as a draft model; `reference/nemochonk/llama-trunk-only.patch` (reference only, nothing of llama.cpp is in nextsycl)
loads such a file as the trunk with blk.40 skipped.

Three prompts in the model's template at effort low: `short` "What is the capital of France? Answer in one sentence."
(27 tokens), `code` "Write a Python function that checks whether a number is prime, with a short docstring and one example."
(36), `doc3k` the first 11 KB of docs/architecture.md and "Summarize the document above in three sentences." (2,808
tokens: past 2,048, so the indexer picks the keys in both).

## Parity (2026-12-19, hardac1)

`nextsycl llm check` (every layer's streams against the dump), `llm generate --ids` (the reference's prompt ids, greedy)
against the reference's greedy tokens, `llm spec-check`. Q4 / MXFP4 on B65 (layers 0-19 / 0-18) + B70; IQ2_XXS and Q3_K_M
on the B70 alone (Q3_K_M with 10 MoE layers' experts in pinned host memory).

| check | Q4_K_M (aimlapi) | MXFP4_MOE (foobarbif) | IQ2_XXS | Q3_K_M (host tier) |
|---|---|---|---|---|
| free-running, short: logits cosine / next token | 0.9973 (result_norm worst) / same | 0.9978 / same | 0.9936 / same | 0.9978 / same |
| free-running, code: logits cosine | 0.9903 | 0.9937 | - | - |
| **teacher-forced** (`NS_NC_FORCE`: each layer fed the reference's input), code | every l_out >= 0.99987 (mean 0.99997), logits 0.99971 | every l_out >= 0.99997 (mean 0.99999), logits 0.99990 | - | - |
| doc3k (2,808 tokens: DSA picking keys in both), last chunk | l_out-39 0.981, same next token | - | - | - |
| greedy, short (48 / 32 tokens) | same 30, then a reference near tie (gap 0.013) | same 11, then a tie (0.097) | same 44, then a tie (0.025) | **same 43 (to its end)** |
| greedy, code (48) | **same 48** | same 23, then a tie (0.063) | **same 48** | **same 48** |
| greedy, doc3k (48) | same 38 (gap 0.127 at the split); XMX experts: same 25 (tie 0.072) | **same 48** (both expert paths) | - | - |
| decode rows = one-token passes (`spec-check`, 2-row passes) | 0 difference (row 1) | **0 difference in 46 of 46 rows** | - | - |
| MTP drafts: greedy text with 2 / 3 / 4 drafts | - | **the same 256 tokens as without** | - | - |

Every divergence is at one of the reference's own near ties (its top-1 / top-2 gap in brackets); before each one the
smallest gap the run passed was larger. The free-running drift (cosine 0.99-0.998 by the last layer) is quantization
noise, not a bug: fed the reference's own inputs every layer matches to 0.9999+. The CPU reference quantizes the
activations to Q8_K / Q8_0 for its products, this engine to Q8_1 (decode) or half (prompt passes).

## Gotchas

- The aimlapi file writes every tensor 4-D (ggml's ne padded with ones: `(3072, 9216, 1, 1)`): the engine drops the
  outer ones (`dims`), or every matrix reads as one row.
- A copy of the aimlapi repo's Q3_K_M header, not the Q4_K_M part 1, came with the port's brief: the real part 1 is a
  normal split shard (577 tensors, `split.count` 2) - read a file's own header, not a copy of it.
- oneMKL picks its float32 GEMM kernel by the row count: the router (and the MXFP4 file's indexer head weights) of a
  verify pass's rows differed from one-token passes until decode rows went one at a time.
- The model thinks (`[THINK]...[/THINK]`) even at effort low; the server returns it as `reasoning_content`.
