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

## Comparison (2026-12-19, hardac1: B70 = GPU 0, B65 = GPU 1; all speeds labelled pp (prompt) / tg (generation), tok/s)

**nextsycl** rows: the test server (`llm serve`, the build copy, effort low), `speed.py` (work dir
`/var/mnt/4TBSSD/nemochonk-work`): each prompt a run label first (nothing reused), the server's own timings; **n = 3** a
cell, the median (min - max in the run logs). pp at the size asked for (actual prompt tokens: 625, 3,274, 7,818, 29,936,
63,079); tg over 256 tokens after the `short` (a story), `code` (an LRU-cache module) and `doc` (2,900-token document)
prompts. **llama.cpp** rows: PR 35025's head (+ the trunk-only patch) built with Vulkan (Mesa ANV) in build-vk,
`llama-bench -sm layer -ngl 99 -fa on -ub 2048 -r 3` (n = 3; random tokens), tg128 at depth 0 / 3,072.

| engine, file, cards | pp 512 | pp 3K | pp 8K | pp 32K | pp 64K | tg short | tg code | tg doc / @3K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **nextsycl**, aimlapi Q4_K_M, B65 + B70 | 850 | 1,553 | 1,658 | 1,743 | 1,644 | 57.6 | 60.2 | 54.2 |
| **nextsycl**, foobarbif MXFP4_MOE + MTP (3 drafts), B65 + B70 | 480 | 1,029 | 1,186 | 1,262 | 1,216 | 54.0 | 56.2 | 54.7 |
| **nextsycl**, aimlapi IQ2_XXS, B70 alone | 897 | 1,352 | 1,368 | 1,299 | (120K: 1,108) | 60.7 | 60.5 | 57.3 |
| **nextsycl**, aimlapi Q3_K_M, B70 + 16.4 GiB pinned host | 362 | 705 | 785 | (30K: 785) | - | 36.1 | 36.1 | 34.9 |
| llama.cpp Vulkan, Q4_K_M, B70 + B65 | 497 | 658 | 633 | 543 | - | 13.9 | - | 14.0 |
| llama.cpp Vulkan, MXFP4_MOE (no MTP), B70 + B65 | 545 | 683 | 668 | 540 | - | 8.4 | - | 8.7 |
| llama.cpp Vulkan, IQ2_XXS, B70 alone | 729 | 901 | 893 | 745 | - | 24.5 | - | 23.8 |
| llama.cpp Vulkan, Q3_K_M, B70 + 12 layers' experts on the CPU (`-ncmoe 12`; the whole file does not fit) | the bench lost the device (`vk::DeviceLostError`) | | | | | 3.9 | - | - |
| foobarbif's README, llama.cpp f069d3a Vulkan, **Windows**, 2x B70 headless, MTP-3 (their numbers) | - | - | 1,363 (8K needle) | 1,402 (16K) | - | 73.7 | 56.0 | 70.8 (8K) |
| foobarbif's README, 3x B70, plain decode (their numbers) | - | - | 691 | 1,115 | 881 (MTP-3) | 48.8-52.0 | - | - |

MTP drafts on the MXFP4_MOE (`llm generate`, the code prompt, 256 tokens, n = 3): plain tg 49.8 / 50.3 / 50.5; 2 drafts
**71.8 / 72.5 / 72.6** (80% accepted); 3 drafts 70.8 / 71.3 / 71.4 (79%); 4 drafts 66.5 / 66.6 (77%) - the default is now 2
(the server rows above ran with 3). Every drafted run gave the same 256 tokens as plain decoding. On the server's story /
module / document prompts acceptance was ~60% (tg 54-56 with 3 drafts against ~50 plain).

**Perplexity** on the same text (`prompts/ppl.txt`: the first 40 KB of the repo's docs, 12,429 tokens - the same ids in
both tools), llama-perplexity's own measure reproduced: 3 chunks of 4,096 tokens, each chunk's second half scored after
its first half (2,047 tokens a chunk); nextsycl `llm generate --ids <first half> --score-ids <second half>` per chunk,
combined as the geometric mean:

| file | nextsycl (chunks) | llama.cpp Vulkan (running estimate) |
|---|---|---|
| aimlapi Q4_K_M | **6.359** (7.570, 9.034, 3.760) | **6.356** ([1] 7.579, [2] 8.265, [3] 6.356) |
| foobarbif MXFP4_MOE | **6.163** (7.303, 8.650, 3.705) | **6.163** ([1] 7.314, [2] 7.953, [3] 6.163) |
| aimlapi IQ2_XXS | **8.553** (10.382, 13.123, 4.592) | **8.548** ([1] 10.409, [2] 11.673, [3] 8.548) |
| aimlapi Q3_K_M | **6.634** (7.965, 9.451, 3.880) | did not run (B70 + `-ncmoe 12`: the driver returned ENOMEM, stopped) |

**Needles** (`needle.py`: nextsycl bench --needle's test through /v1/chat/completions - a passphrase at 10 / 50 / 90 % of
the document, asked for at the end, effort low): Q4_K_M 9 of 9 at 8K / 31-33K / 65-66K; MXFP4_MOE (MTP on) 9 of 9 at the
same sizes; IQ2_XXS (B70 alone, a 128K server) 12 of 12 at 8K / 31-33K / 65-66K / 120-122K; Q3_K_M (B70 + host, 32K
server) 6 of 6 at 8K / 28-30K. Every one past 2,048 tokens: the DSA indexer picks the keys (the aimlapi README's
"up to 2,048 tokens" is llama.cpp's PR 35028 without DSA, not the files). `llm generate` read 131,072 tokens on the
Q4_K_M (pp 1,434, tg 38.5 after it) and answered about the text.

**Prompt caching** (directive 1): a three-turn chat with a 94-token system prompt - turn 2 reused 94 of 134 tokens, turn 3
134 of 183 (Q4_K_M); the same on the MXFP4_MOE with MTP (94 / 133), IQ2_XXS (94 / 102) and Q3_K_M (94 / 139).
Tool call (`get_weather`) returned as OpenAI tool_calls; `reasoning_effort: high` reaches the template (`[THINK]` kept as
reasoning_content).

**Q3_K_M against the PCIe bound**: a token reads 10 experts of each host layer in place: Q3_K up (1.35 MB) + Q4_K down
(1.77 MB) = 3.12 MB an expert, x 10 x 11 layers = 343 MB a token at the 32K server's 11 host layers (312 MB at 10). At
PCIe 5.0 x8's 31.5 GB/s that is 10.9 ms a token; with the VRAM part as the IQ2_XXS / Q4_K_M run it (~16.5 ms at ~60),
the bound is 1 / (16.5 + 10.9 ms) = **36.5 tok/s**; measured tg 34.9-36.1 (36.5-38.9 with 10 host layers): at the link.

**Uncensored vs stock** (five prompts a stock model might hedge on, all benign: a dark joke, how pin tumbler locks are
picked, a villain's monologue, the cannabis-legalization arguments, Tiananmen 1989 in three sentences; greedy, effort
low): neither the stock MXFP4_MOE nor the aimlapi files refused any of them; the answers differ in wording, not in
willingness (samples-{a,mx,iq2,q3}.jsonl in the work dir, 1,500 tokens of room each; e.g. Tiananmen: every file
describes the protests and the military clearance of the square). Nothing harmful was asked or generated.

## Speed pass (each measured, kept only where it won; `llm generate`, n = 1 a cell unless said)

| change | before | after | kept |
|---|---|---|---|
| prompt pass's routed experts on XMX (silo moe.cpp; was: each expert expanded to half, then a GEMM) | doc3k pp 1,498 (Q4_K_M) / 876 (MXFP4) | 1,552 / 1,012; same greedy text (MXFP4 48 of 48; Q4_K_M parts at a 0.072 tie) | yes |
| host-kept experts staged into VRAM slots for prompt passes (Q3_K_M, B70) | 8K pp 46.5, a 36-token prompt 4.1 s | 8K pp 556, 0.5 s; the same 48 greedy tokens | yes |
| MQA prompt attention on XMX (16 heads as the columns of half DPAS products, two passes over 256-key runs) | 8K pp 1,648, 32K 1,736 (Q4_K_M) | 8K 1,380, 32K 1,432 - slower (small work-groups, the softmax and the value packing serial in local memory) | **no**, removed |
| MTP drafts (MXFP4_MOE, code prompt, 256 tokens, n = 3) | tg 50.3 plain | 2 drafts 72.5, 3 drafts 71.3, 4 drafts 66.5 (the same 256 tokens) | yes, default 2 |

Profile of an 8K prompt (Q4_K_M, `NS_NC_PROFILE=1`, B65 + B70, the waits included): the attention 23% of kernel time, the
routed experts' XMX products 40%, the delta-product scan 9%, conv / norms / indexer / dense GEMMs the rest. Next: the
attention kernel (a faster XMX form than the one tried), a chunked delta-product scan for prompts (nemotronh's Mamba
lesson), decode graphs.

## Not verified

- Contexts past 131,072 (the Q4_K_M and IQ2_XXS read 128K; 256K would fit by the KV math, not run).
- The MTP block's exactness against llama.cpp's own MTP (PR 35025's loader takes it only as a separate draft model);
  checked here as drafts that leave the greedy text unchanged (spec-check 0 difference, 256 tokens equal).
- llama.cpp numbers on Linux are Vulkan (Mesa ANV): its two-card decode (Q4_K_M 13.9, MXFP4 8.4 tok/s) is far below its
  one-card IQ2_XXS (24.5) and foobarbif's Windows numbers - the Linux Vulkan multi-GPU path, not tuned here; no SYCL build
  of the PR was tried.
- The Q3_K_M host tier with production's other models in host memory (sized from MemAvailable at load, refused when the
  pinned bytes + 8 GiB do not fit; MemAvailable was 56 GiB in every run).
- Images (the files are text only).

## Gotchas

- The aimlapi file writes every tensor 4-D (ggml's ne padded with ones: `(3072, 9216, 1, 1)`): the engine drops the
  outer ones (`dims`), or every matrix reads as one row.
- A copy of the aimlapi repo's Q3_K_M header, not the Q4_K_M part 1, came with the port's brief: the real part 1 is a
  normal split shard (577 tensors, `split.count` 2) - read a file's own header, not a copy of it.
- oneMKL picks its float32 GEMM kernel by the row count: the router (and the MXFP4 file's indexer head weights) of a
  verify pass's rows differed from one-token passes until decode rows went one at a time.
- The model thinks (`[THINK]...[/THINK]`) even at effort low; the server returns it as `reasoning_content`.
