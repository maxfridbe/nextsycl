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
(64 MiB at a time; the head count a compile-time constant, see 700K) and the glm5next engine's top-K; the routing on the GPU (a work-group a row).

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

## 700K ("high" cards, 2026-12-19)

Two cards: `nemochonk_nemochonk_95b_q4km_nemochonk-nano-95b-a7b-uncensored-700k` (Q4_K_M, B65 + B70) and
`..._iq2xxs_..._b70-700k` (IQ2_XXS, the B70 alone): ctx `716800,32768` - one session of **716,800 tokens** (700 x 1,024;
the model's own limit is 1,048,576) and one of 32K, never two long ones - and `NS_EFFORT: high` (reasoning effort high
unless the request says). The 128K cards stay as they are.

**Design: two-tier caches (exact).** A token costs 10 KiB of caches, 7.0 GiB at 716,800: it does not fit beside the
weights with the 1.5 GiB a card kept free. `NS_NC_KV=auto` (default) keeps a session that does not fit in two tiers: the
indexer's keys (2 KiB a token over the 8 layers, 1.37 GiB at 700K) all in VRAM, the attention keys and values of the
first positions in VRAM and the rest in pinned host memory. Decode reads its 2,048 picks a layer in place over PCIe
(`ns_nc_attn_tiered`); a prompt pass marks its rows' host picks, copies each once into a 256 MiB VRAM stage
(`NS_NC_KV_STAGE_MIB`, a group that overflows it is cut in halves) and attends there. The same halves in the same order:
greedy ids identical to the one-tier engine (doc3k, 32K with a 4 MiB stage, 32K in a 716,800-token session). A session
whose pinned bytes + 8 GiB pass MemAvailable is refused with a message. Option B (Q8_0 caches in VRAM) was not built: the
exact design reads fast enough (below).

Layout at load (`llm serve --ctx 716800,32768`, the server's log):

| card | GPU | VRAM tier | pinned host | VRAM used after load (front door) |
|---|---|---:|---:|---:|
| Q4_K_M | B65 (layers 0-19) | 166,546 positions | 550,254 positions, 2.10 GiB | 30,752 MB of 32,768 (2.0 GiB free) |
| Q4_K_M | B70 (layers 20-39) | 5,233 | 711,567, 2.71 GiB | 30,749 MB (2.0 GiB free) |
| IQ2_XXS | B70 alone (40 layers) | 96,921 | 619,879, 4.73 GiB | 30,937 MB (2.0 GiB free) |

(2.0 GiB free a card = the 1.5 GiB spare + `NS_NC_KV_RESERVE_GIB` 0.5 for the 32K session.) Host memory: the pinned
tier (Q4_K_M 4.81 GiB, IQ2_XXS 4.73) + the process (~0.8 GiB RSS) + the server's prompt cache in host memory (up to 4 GiB,
`NS_PROMPT_CACHE_MIB`): ~10 GiB, the cards' ram_gib. MemAvailable stayed >= 48 GiB in every run.

**Indexer** (`NS_NC_PROFILE=1`, a 131,072-token prompt in a 716,800-token session, Q4_K_M): the indexer's scores were the
largest kernel (B65 21.5 s, B70 11.7 s of 146 s waited-for kernel time; the top-K 2.3 / 1.4 s) - O(n^2): at 278K the
read was 268 s, at 558K 776 s (pp 1,037 / 719, the build before). The kernel took the head count at run time with room
for 8 and the file has 4: the absent heads' products ran predicated. With the count at compile time (`idx_score<H, 1, 8>`)
it is **4x faster** (B65 5.3 s, B70 3.0 s; 128K pp 1,385 -> 1,680 profiled) with the same sums in the same order (greedy
ids identical at 32K against the build before, and at 128K for one / two / four keys a work-item - two and four were 3x
and 10x slower, the registers). The attention over the picks is now the largest (B65 19.0 s, staged B70 10.1 s).

**Needles** (`k7/needle7.py`: one document with three vaults at 10 / 50 / 90 %, the first question reads it all, the next
two mount the checkpoint and read 20 tokens; effort low; Q4_K_M):

| prompt tokens | found | first read | pp | tg after | the other two (wall, from the disk checkpoint) |
|---:|---|---:|---:|---:|---|
| 138,064 | 3 of 3 | 81.2 s | 1,701 | 37-49 | 2.7 / 3.4 s |
| 277,868 | 3 of 3 | 185.8 s | 1,495 | 32-44 | 6.3 / 5.3 s |
| 557,743 | 3 of 3 | 463.9 s | 1,202 | 27-35 | 8.5 / 9.9 s |
| 696,232 | 3 of 3 | 652.7 s | 1,067 | 27-31 | 11.5 / 9.1 s |

(final build, n = 1 a size; the build before the indexer fix found the same 12 of 12 at 138K / 278K / 558K, reading
them in 99.2 / 268.0 / 775.8 s.) pp per range from these reads: 1,701 over 138K, 1,495 over 278K, 1,202 over 558K, 1,067
over 696K; the 32K reads in the regression check below run at ~1,850.

IQ2_XXS (B70 alone, final build): 277,868 tokens 3 of 3, read in 256.6 s (pp 1,083), tg 29-46 after it, the other two
4.9 / 5.8 s; 696,230 tokens 3 of 3, read in **862.5 s (14.4 min, pp 807)**, tg 35.4-35.7 after it, the other two
10.5 / 7.4 s (a short chat 240 s into that read: first token after 1.0 s). Checkpoints the same size as the Q4_K_M's
(7.16 GB at 696K).

**690K wall time**: 696,232 tokens read in **652.7 s (10.9 min)**, Q4_K_M, B65 + B70, final build (pp 1,067 over the whole
prompt). tg after it 27.3-31.1 (Q4_K_M), against ~57 at a short context.

**Checkpoints at long context** (`--cache-dir`, the prompt cache's disk tier; the start of the last user turn): 10.3 KB a
token - 1.45 GB at 138K, 2.88 GB at 278K, 5.74 GB at 558K, **7.16 GB (6.67 GiB) at 696K**. Each request saves its own
(the needle runs wrote 3-8 files a size): give the cache dir `--cache-disk-gib` >= 2 x 7 GiB per long session and keep
the drive's 30 GB. Mounting one from disk: the follow-up questions took 9-12 s wall at 558-696K (20 tokens read + the
mount 3.6-6.3 s, then ~4 s of answer).

**Time-share**: a short chat (31 prompt tokens, 64 out) sent 240 s into the 696K read: its first token after **2.3 s**,
done in 3.3 s (tg 62) - the server stops a long read at a chunk's end when a request arrives and reads short prompts
at once; the long read lost ~3 s. `NS_SERVE_ADMIT_MS` (layer-level stops) is for engines that yield (deepseek41) and is
not needed here: the cards do not set it.

**Regressions** (paired: `k7/pair.sh`, each round the servers in turn on the same cards, `speed.py` 2 reps a server;
pp at 3,617 and 29,519 prompt tokens, tg over 256 tokens; mean paired difference and its 95% t interval):

| file | servers (order in a round) | n | pp 3.6K | pp 29.5K | tg short | tg code | tg doc |
|---|---|---:|---|---|---|---|---|
| Q4_K_M, B65 + B70 | production's binary (09e11af1), 128K: medians | 4 | 1,498 | 1,742 | 58.8 | 59.6 | 55.5 |
| | this build, 128K vs production (prod first) | 4 | +4.3% [-3.0, +11.7] | **+5.8% [+2.9, +8.7]** | -1.2% [-5.2, +2.8] | -3.2% [-6.9, +0.5] | -2.3% [-9.4, +4.9] |
| | this build, **700K card** vs production (prod first) | 4 | +1.8% [-7.2, +10.8] | **+6.0% [+2.4, +9.6]** | +1.4% [-2.9, +5.6] | -3.2% [-6.7, +0.3] | -1.4% [-6.8, +4.1] |
| | this build, 128K vs production (**this build first**) | 6 | +0.2% [-2.1, +2.4] | **+5.0% [+2.1, +7.9]** | +1.7% [-3.4, +6.7] | +0.6% [-3.1, +4.3] | +2.0% [-0.7, +4.7] |
| IQ2_XXS, B70 alone | production's binary, 128K: medians | 4 | 1,387 | 1,289 | 60.5 | 60.6 | 57.3 |
| | this build, 128K vs production | 4 | +0.9% [-0.5, +2.4] | **+4.2% [+2.5, +5.9]** | +0.0% [-0.3, +0.3] | -0.1% [-0.7, +0.6] | **+1.3% [+0.9, +1.7]** |
| | this build, **700K card** vs production | 4 | +0.4% [-0.7, +1.4] | **+3.8% [+1.1, +6.6]** | -0.0% [-0.6, +0.6] | +0.1% [-0.4, +0.6] | **+1.3% [+0.6, +2.1]** |

No regression: the 32K prompts are 4-6% faster (the indexer fix), the rest within noise. The Q4_K_M code-prompt tg
-3.2% of the first run followed the order (the server first in a round ran 57.3-60.3, the others 57.2-57.4; the code
prompt never reaches the indexer, 46 + 256 tokens): with this build first it is +0.6% [-3.1, +4.3], and on the IQ2_XXS
-0.1% [-0.7, +0.6]. The 700K cards run short prompts as the 128K ones (the B65's VRAM tier holds 166K positions, the
B70's 5K: a 29.5K prompt on the Q4_K_M reads its B70 layers' picks through the stage at the same speed).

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

## Speed pass 2 (2026-12-20): where decode time goes, drafts for the uncensored files

**Roofline** (bytes a decode token reads: every dense matrix, the output head, 10 of 512 experts in each MoE layer;
B70 608 GB/s): IQ2_XXS 5.05 GB (dense 4.59, experts 0.46) = 8.3 ms, **tg 120 bound**, measured 16.5 ms (tg 60.5): 50%.
Q4_K_M 3.95 GB (dense 2.86, experts 1.09) over both cards, 6.5 ms at 608 GB/s; the B65 reads slower (its Q4_K 9216 x 3072
product 45 us against the B70's 33 us: ~350 GB/s effective) - measured 16.7 ms (tg 60).

**Profile** (`NS_NC_PROFILE=gpu` with `NS_PROFILE=gpu`: device timestamps after each op, nothing waited for; IQ2_XXS,
B70, code prompt, per decode token): the GPU is busy ~16.3 of the 16.5 ms - decode is GPU-bound, not host-bound (so
recording the pass as a graph would win little). ~1,300 kernels a token. The largest (us a token): attn_k Q8_0 9216 x
3072 1,780 (541 GB/s), routed experts up IQ2_XXS 1,690 (**135 GB/s**) and down 1,090 (~190 GB/s), the output head
1,440 (597 GB/s), the shared expert 2 x 1,000 (480 GB/s), attn_v 980, quantize 910 (257 launches), the streams' reads
835 (101 launches of one work-group, 8.2 us each), router (oneMKL F32) 480, attention 460 (8 x 57 us at a short
context), and ~600 small kernels at 1.5-3 us each. Q4_K_M: routed up Q4_K 52 us (B70) / 85 us (B65) a layer for 17.7
MB (340 / 208 GB/s). At 32K the indexer adds idx score 44 us + top-K 45 us a layer.

**Drafts for the files without an MTP block** (`NS_NC_MTP`: the stock MXFP4_MOE file's blk.40, 1.7 GiB on the last
GPU; the aimlapi edit is the same base checkpoint). `llm generate`, 256 tokens, greedy:

| file, cards | prompt | plain tg | 1 draft | 2 drafts | 3 drafts | accepted (2) | ids |
|---|---|---:|---:|---:|---:|---:|---|
| IQ2_XXS, B70 | code | 60.5 | 83.6 | **94.1** | 89.4 | 81% | same 256 |
| IQ2_XXS, B70 | story | 60.1 | - | 75.7 | - | 60% | same 256 |
| Q4_K_M, B65 + B70 | code | 60.0 | 77.7 | **79.2** | 79.8 | 81% | same 256 |
| Q4_K_M, B65 + B70 | story | 60.2 | - | 63-68 | - | 57-63% | same at the same split (below) |

Verify rows against one-token passes (`llm spec-check`, Q4_K_M, rows 2 and 3, 110 positions): 0 difference.

**Gotcha: the layer split changes the output bits.** With the MTP block the Q4_K_M plan puts layer 20 on the B65 instead
of the B70; the story's greedy ids then part from the deployed plain run at token 97 - and a plain run with `NS_SPLIT=21`
parts there the same way (it equals the drafted run), while drafts with `NS_SPLIT=20` equal the plain deployed run. A
layer rounds differently on the two cards (device-dependent kernels; oneMKL's F32 GEMM for the router picks its kernel by
the device). Any change that moves a layer between cards (a bigger arena, a new buffer) changes greedy text at near ties;
compare at the same split.

**Through the server** (paired, `pair.sh` in /var/mnt/4TBSSD/ncspeed-work: each round the servers in turn on the same
cards, `speed.py` 2 reps a server, 2 rounds, n = 4; pp at 3.4-3.6K and 29.5-30.8K prompt tokens, tg over 256 tokens; the
baseline is production's binary and silo copied before the runs; mean paired difference and its 95% t interval):

| file, cards | server (ctx) | pp 3.5K | pp 30K | tg short | tg code | tg doc |
|---|---|---|---|---|---|---|
| IQ2_XXS, B70 | production (131072 x 2 slots): medians | 1,394 | 1,351 | 60.3 | 60.4 | 58.0 |
| | **+ MTP, 65536,4096** (prompt chunks 2,048) | -4.5% [-7.0, -1.9] | -5.6% [-6.8, -4.3] | **+40.2% [+33.8, +46.6]** (85.4) | **+26.5% [+13.9, +39.2]** (76.8) | **+41.1% [+22.4, +59.8]** (83.9) |
| | + MTP, 131072,4096 (chunks 1,024, the long slot two-tier) | -26.5% [-27.1, -25.8] | -23.3% [-23.8, -22.9] | +39.0% [+36.0, +41.9] | +31.9% [+27.4, +36.4] | +37.2% [+22.8, +51.5] |
| Q4_K_M, B65 + B70 | production (131072 x 2): medians | 1,486 | 1,804 | 60.3 | 58.0 | 55.2 |
| | this build, no MTP (131072 x 2) | +3.9% [-3.9, +11.8] | +2.3% [+0.1, +4.4] | -2.5% [-7.5, +2.5] | -0.4% [-7.6, +6.7] | -1.1% [-5.6, +3.4] |
| | + MTP, 65536,4096 (chunks 1,024) | -15.0% [-15.6, -14.4] | -20.3% [-21.2, -19.3] | +0.6% [-5.9, +7.2] | +20.9% [+13.9, +27.8] (71.9) | +15.1% [+4.7, +25.5] |
| | + MTP, 131072,4096 (chunks 512) | -34.5% [-36.1, -32.9] | -41.2% [-43.2, -39.3] | +1.2% [-7.5, +9.9] | +23.3% [+18.1, +28.5] | +13.3% [+2.5, +24.2] |

**VRAM**: the MTP block is 1.7 GiB on the last GPU. IQ2_XXS + MTP leaves 2.3 GiB free at prompt chunks of 2,048 (4.4
without): two 131,072-token slots no longer fit (the server's default two); 65536,4096 keeps chunks of 2,048 and costs
pp ~5%. On the Q4_K_M the plan falls to chunks of 512 at 131072,4096 - pp -35 to -41% for tg +1 to +23%, at 65536,4096 (chunks 1,024) pp -15 / -20% for tg +1 to +21%: a trade, not a win
- the B65 holds the slower half and the drafts run on the B70 alone. An IQ2_XXS card with drafts at 64K:
`model-cards/llm/nemochonk_nemochonk_95b_iq2xxs_nemochonk-nano-95b-a7b-uncensored-b70-mtp.yml` (not registered; 256K since speed pass 3).

**Tried, not kept**: fused decode steps in the silo (relu^2 + quantization, the MoE sum without the fill, the conv and
gates of a decode row in one launch each: ~2% at most, and the Q4_K_M story's ids moved at token 164 - not bit-exact,
removed); the streams' read fused with its quantization (one work-group a row: 17.4 us against 8.2 + 3.2, slower);
2-8 rows a sub-group in the routed-expert decode products (bit-exact, within noise on both files).

## Speed pass 3 (2026-12-20): drafted cards at 256K, the routed experts' decode products

**The plan keeps 2,048-row prompt chunks beside the MTP block at 256K.** Three changes (engine.rs):
- the load takes the largest chunk first and, at each, the caches in VRAM else in two tiers (it tried every chunk in
  VRAM before any two-tier plan: with the block at 256K it fell to chunks of 1,024 in VRAM, a smaller chunk costs every
  prompt, the host tier only the positions past the VRAM tier - tiering cost nothing measurable at 32K: pp 1,233 one tier
  against 1,231 two tiers);
- a two-tier session's reserve for the server's other sessions is what they take (the load is told the sessions' tokens
  in all: a 4K session ~80 MB with its states and 64 MiB over) instead of a flat 0.5 GiB (`NS_NC_KV_RESERVE_GIB` still
  overrides; at most 0.5);
- the MTP block's prompt rows: its buffers handed back to the arena step by step (the arena of a drafted load is now the
  plain one plus one row set: peak 985 MiB of 1,171 MiB at 2,048 rows, no spills). Running the block over sub-chunks to
  save memory costs pp (B70, IQ2_XXS, 32K prompt, no block 1,361: 512-row sub-chunks 1,234, 1,024 1,272, the whole
  chunk 1,286 - each sub-chunk reads the block's experts again), so it takes the chunk at once.
- the speed-share planner hands a GPU's last layers to the next when the cut by speed left it past its room (it failed
  before; a working plan is unchanged).
- `NS_NC_PROFILE=1`'s table ends with each GPU's arena: size, peak, spills.

**Routed experts' decode products** (silo mmvq.cpp, `ns_ncs_mmvq_ids`; bit for bit the old kernel's results on every
type and shape - the bench compares the output bytes, and greedy ids below): the old kernel ran a sub-group a row, its
lanes a quarter of the 256-blocks each, then a 5-step xor tree. Two new layouts with the same additions in the same order:
- **rows of 768 inputs (the experts' up, three 256-blocks)**: an 8-lane group a row (four rows a sub-group) - every lane
  busy (a quarter idled), each lane's three blocks' reads in flight together, the four quarter sums added as the old
  tree's first two steps add them, then 3 shuffles;
- **rows of 4,096 inputs (the down)**: 2 rows a sub-group sharing the activations, the two rows' trees done together
  (at the first step each lane keeps one row and sends the other: a + b of the same two lane sums), at most 32
  work-groups an expert (a lookup table each for the grid types).
4 and 8 rows a sub-group were slower (registers); 8-lane rows were slower for the down (16 blocks a lane). `NS_NCS_IDS`
picks another layout for a check. Bench (a fresh random expert set every call, so the reads come from memory; GB/s,
10 entries = one decode row / 30 = a verify of 3):

| type, shape | B70 old -> new (10 / 30) | B65 old -> new (10 / 30) |
|---|---|---|
| IQ2_XXS up 768 x 4096 | 143 -> **270** / 216 -> 302 | 118 -> 159 / 126 -> 171 |
| IQ2_XXS down 4096 x 768 | 213 -> **295** / 309 -> 329 | 160 -> 181 / 174 -> 192 |
| Q4_K up | 361 -> 452 / 383 -> 496 | 213 -> 347 / 221 -> 401 |
| Q4_K down | 511 -> 535 / 554 -> 564 | 361 -> 436 / 388 -> 465 |
| Q6_K down | 521 -> 488 / 570 -> 540 | 369 -> 412 / 389 -> 448 |
| MXFP4 up (the MTP block) | 224 -> 375 / 326 -> 414 | 184 -> 229 / 193 -> 253 |
| MXFP4 down | 301 -> 391 / 408 -> 423 | 230 -> 252 / 246 -> 262 |

(Q6_K on the B70 loses 6% - Q6_K downs are 12 of the Q4_K_M file's 28, on both cards: net a gain; a per-card choice would
be a variant.) Tried, not kept: the IQ2_XXS signs made in registers instead of the table (no gain), its 8 bytes a lane in
2-byte loads (2x slower: narrow loads).

**Exactness** (`llm generate`, greedy, against production's binary on the same cards - the layer split unchanged):
IQ2_XXS B70, code 256 / story 256 / a 32K and a 131,072-token prompt 64 tokens: this build's plain ids equal
production's, and drafted (MTP, a 262,144-token two-tier session, the 128K prompt read through the stage) equal them
too; Q4_K_M B65 + B70 the same four prompts, plain: equal. `llm generate` tg plain (256 tokens): IQ2_XXS B70 60.0 -> 64.8,
Q4_K_M 60.1 -> 62.4; drafted IQ2_XXS at 256K code 97.4 (81% of drafts taken), story 78.8.

**Through the server** (`pair.sh`, n = 4: 2 rounds x 2 reps, the servers in turn on the same cards; mean paired
difference and its 95% t interval; prompts 3.4-3.6K / 29.5-30.8K tokens, tg over 256 tokens):

| file, cards | server (ctx) | pp 3.5K | pp 30K | tg short | tg code | tg doc |
|---|---|---|---|---|---|---|
| IQ2_XXS, B70 | production (131072 x 2): medians | 1,397 | 1,351 | 60.6 | 60.4 | 58.0 |
| | **+ MTP, 262144,4096** (chunks 2,048, two tiers) | **-4.7% [-6.9, -2.4]** | **-5.4% [-7.6, -3.2]** | **+42.9% [+34.9, +51.0]** (86.9) | **+36.8% [+24.4, +49.1]** (81.1) | **+48.3% [+39.0, +57.6]** (85.2) |
| Q4_K_M, B65 + B70 | production (131072 x 2): medians | 1,541 | 1,804 | 60.4 | 58.8 | 54.9 |
| | this build, no MTP (131072 x 2) | +1.2% [-3.3, +5.7] | +1.3% [-0.3, +2.9] | +2.6% [-1.7, +6.9] | **+5.3% [+0.8, +9.9]** | +2.2% [-1.7, +6.0] |
| | + MTP, 262144,4096 (chunks 1,024: 2,048 does not fit) | -17.0% [-21.4, -12.6] | -19.6% [-21.7, -17.5] | +13.3% [+9.7, +16.8] | +28.2% [+22.7, +33.7] | +24.7% [+10.2, +39.3] |

Long prompts, IQ2_XXS B70 (n = 1): a 131,072-token prompt (`llm generate`) production plain pp 1,260, drafted in the
256K session 1,171 (-7%: the block's rows and the stage); through the server 139,972 tokens pp 1,153 (tg 77.5 after it). At
**249,455 tokens** (the server, the 256K card) pp 1,050, tg 63.7 after it. **Needles** (`needle7.py`, one 252,709-token
document, vaults at 10 / 50 / 90 %, effort low, the 256K card): **3 of 3 found**, each read in 242-244 s (pp 1,035-1,046),
tg 63-67 after (drafts 69-73% taken). (The test server had no disk cache and its 4 GiB host prompt cache does not hold
two 2.6 GB checkpoints, so each question read the document again; the front door's disk cache mounts it.) Prompt
caching on the card: a 20,499-token first turn, the second turn 20,499 reused and 10 fed. Pictures on the card (the tower in
the B70's prompt arena beside the block, the 256K session made): the chart's 627 tokens in 1.1 s, its four values right;
the dog photo described right.

**Q4_K_M + MTP at 256K does not fit at chunks of 2,048**: split 21 (the planner's) leaves the B65 0.4 GiB short, split 20
the B70 (with the 1.7 GiB block and the head) 1.0 GiB short. At chunks of 1,024 it is the trade above - no Q4_K_M -mtp
card. What could make it fit (not built): the block's routed experts re-quantized for drafts only (Q3_K -0.33 GiB, Q2_K
-0.65 GiB; the text stays the trunk's), a 128 MiB stage, a tighter arena margin (peak 985 of 1,171 MiB).

**The card** `model-cards/llm/nemochonk_nemochonk_95b_iq2xxs_nemochonk-nano-95b-a7b-uncensored-b70-mtp.yml` (not
registered) is now `262144,4096`: on the B70 27.8 GiB of weights with the block (2.6 GiB free after load at chunks of
2,048), the 256K session 1.0 GiB of VRAM (every indexer key, the first 16-21K positions' keys and values, the 256 MiB
stage), 1.61-1.65 GiB free after it; pinned host memory 2.07-2.11 GiB for the rest of its keys and values (+ the vision
tower's 3.14 GiB).

**DFlash2** (TensorFold/NemoChonk-Nano-95B-A7B-DFlash2, revision 58774b4a, 2026-12-19): its licence is the model's own
(the Mistral 5 Ecosystem Open-Weight License, the same text) - usable on the box. Files: config.json and one BF16
model.safetensors of 1,843,449,008 bytes (sha256 7c0a4ac7... checked; in
/var/mnt/4TBSSD/nextsycl-models/nemochonk-nano-95b-a7b-dflash2 on hardac1). The tensor set is the DFlash2 the
museglimmer engine runs (5 layers - 4 with a 4,096 window, the last full and without rotation - 24 / 8 heads of 128,
attention / MLP convolutions of 4 over groups of 16, fc over 5 taps x 3,072, the candidate selector of rank 256 and top
32, blocks of 16, mask 999, the target's embedding and head). Its taps are layers 0, 10, 19, 29, 39 in `block_readout`
mode; with NemoChonk's three streams what a layer's 3,072-wide readout is is not written anywhere public (the next
layer's read before its norm, the streams' mean, or the layer's output before its write) - to be chosen by measured
acceptance (drafts never change the text). Its full-attention layer keeps 4 KiB a token (1 GiB at 256K: it needs the
host tier too). Not ported this round.

Left: DFlash2 (above); the Q4_K_M + MTP memory (above); multi-work-group top-K / indexer for long-context decode
(~0.7 ms a token at 32K); IQ2_XXS's routed products are still at half the bandwidth (decode of the 2-bit grid).

## KV quantization (TurboQuant, 2026-12-20)

The user's directive: TurboQuant KV caches, the default where they pass the quality gate (docs/kv-quant.md: the design,
the switch, the gate, the survey of the other engines). **Result for NemoChonk: no width passes the gate on any card -
neither the first gate nor the noise-relative one the user accepted after it - so every card keeps the exact caches
(`NS_KV_QUANT=off`; `DEFAULT_KV_QUANT = None`, no card sets the variable).** The caches are there behind the switch
(`NS_KV_QUANT=tq8` etc., `--opt-kv-quant`), checked against the CPU reference; every number is below.

**What was built** (`llm/nemochonk/src/engine.rs` `attention_tq` / `attend_staged_tq` / `KvRows`, the silo's
`kernels/llm/nemochonk/silo/tq.cpp`, the host side in `crates/kvquant`):
- keys and values (rows of 256) and, when named (`i<L>`), the DSA indexer's keys (rows of 128) as TurboQuant rows at
  2-6 or 8 bits: a randomized Hadamard rotation, each coordinate on its Lloyd-Max codebook, one float32 scale a row;
- the store (one work-group a row: the rotation in local memory, the codes, the least-squares scale), the queries rotated
  once a row by the keys' rotation (the indexer's queries by theirs), the attention and the indexer's scores copies of
  nc.cpp's kernels whose staging decodes a row's codes, the output rotated back by the values' rotation;
- every tier as before: VRAM, the pinned host tier read in place by decode, the prompt pass's stage (rows copied as
  codes; `NS_NC_KV_STAGE_MIB` now counts exact rows, so the same 262,144 rows take 66 MiB at tq4, 130 MiB at tq8), the
  MTP block's caches, checkpoints (`save` / `restore` check each buffer against the rows; the prompt cache's fingerprint
  names the bits: `nemochonk tq8-kv f16-idx ...`), session copies;
- `off`: the old code path untouched - the greedy ids of code (128) and doc3k (64 tokens) identical to main's build on
  the IQ2_XXS B70, the exact runs' logits bit-identical run to run (KL 0.00000 twice) - and the old fingerprint.

**Kernels against the CPU reference** (`crates/kvquant/examples/kvcheck.rs`: a real pass's layer-3 queries, keys and
values tapped, `nextsycl_kvquant::quantize` / `dequantize` and float attention on the CPU, against the GPU's attention
output): relative error GPU vs the CPU TurboQuant reference 1.5-2.5e-4 at tq4 / tq5 / k6v4 / tq8 (the half staging),
against exact float attention 0.0676 (tq4), 0.0342 (tq5), 0.0638 (k6v4), 0.0043 (tq8) - the codebooks' own error; over
two prompt chunks (1,024 + 976 rows) 2.5e-4. The exact path's own error against float: 1.5e-4. Every TurboQuant run is
deterministic (four runs, the same logits).

**TurboQuant_mse, not _prod** (the paper's QJL stage; docs/kv-quant.md has the table): on these keys at the same bits the
1-bit sketch made the attention weights' KL 3.4-5.8x worse.

**Memory** (a position of an attention layer, bytes; 8 layers a token, 9 with the MTP block):

| caches | keys | values | indexer keys | a layer | a token (8 layers) |
|---|---:|---:|---:|---:|---:|
| exact (off) | 512 | 512 | 256 | 1,280 | 10.0 KiB |
| tq8 | 260 | 260 | 256 | 776 | 6.06 KiB |
| tq8i4 | 260 | 260 | 68 | 588 | 4.59 KiB |
| tq6 | 196 | 196 | 256 | 648 | 5.06 KiB |
| tq4i4 | 132 | 132 | 68 | 332 | 2.59 KiB |

### The gate

Against the exact caches on the same card and split; per length: KL mean / top-1 the same / perplexity (the exact run's
in the header) over 256 held-out tokens after 4K, 32K and 128K of context; greedy: the code and story prompts' greedy
text the same for N tokens (the exact run's top-1 / top-2 gap where it parts), and the teacher-forced top-1 agreement over
those 512 positions. Two texts: the repository's **docs** (`corpus.ids`: tables and numbers, perplexity 22-856) and its
**source code** (`code-*.ids`: Rust / SYCL, perplexity 1.4-3.2: the low-entropy text the revised gate added). **noise**
rows: the EXACT caches run another way - rounding alone - against the same exact run (IQ2_XXS on the B65 instead of the
B70; Q4_K_M with layer 20 moved to the B65, `NS_SPLIT=21`). The revised gate (accepted by the user after the first
round): a width passes when at every length of both texts its KL <= 1.25x the noise run's and its top-1 >= the noise
run's - 2 points (and the greedy, needle, tool, picture and caching checks hold).

**IQ2_XXS, the B70, docs** (exact perplexity 118.29 / 224.90 / 22.04; the revised gate's bounds: KL <= 0.068 / 0.412 /
0.343, top-1 >= 91.0 / 80.0 / 85.5%):

| caches | 4K | 32K | 128K | greedy code; story (agreement) |
|---|---|---|---|---|
| **noise: exact on the B65** | 0.055 / 93.0% / 114.9 | 0.330 / 82.0% / 225.6 | 0.274 / 87.5% / 24.26 | 256; 118 (0.030) (99.41%) |
| tq2 | 0.661 / 73.4% / 126.9 | 1.549 / 56.6% / 287.1 | 1.300 / 66.0% / 29.58 | 48 (0.084); 3 (0.302) (93.95%) |
| tq3 | 0.233 / 84.4% / 124.6 | 1.040 / 64.5% / 254.0 | 0.730 / 75.8% / 26.45 | 37 (0.483); 12 (2.380) (95.31%) |
| tq3i4 | 0.263 / 82.0% / 124.7 | 0.928 / 64.5% / 229.3 | 0.676 / 76.2% / 26.11 | 37 (0.483); 12 (2.380) (95.31%) |
| k4v3 | 0.235 / 84.4% / 130.3 | 0.770 / 69.9% / 243.6 | 0.465 / 80.1% / 24.66 | 48 (0.084); 3 (0.302) (95.70%) |
| tq4 | 0.206 / 85.5% / 113.2 | 0.759 / 71.9% / 232.6 | 0.449 / 84.0% / 21.90 | 2 (0.203); 45 (0.071) (97.46%) |
| tq4i4 | 0.179 / 89.5% / 116.2 | 0.661 / 71.5% / 226.4 | 0.417 / 84.8% / 23.56 | 2 (0.203); 45 (0.071) (97.46%) |
| tq4i3 | 0.178 / 89.8% / 116.0 | 0.721 / 68.8% / 219.3 | 0.446 / 84.4% / 23.22 | 2 (0.203); 45 (0.071) (97.46%) |
| k4v6i4 | 0.163 / 88.7% / 126.1 | 0.718 / 72.3% / 252.7 | 0.472 / 82.8% / 28.58 | 181 (0.352); 45 (0.071) (98.83%) |
| tq5i4 | 0.118 / 88.3% / 127.7 | 0.500 / 77.3% / 232.6 | 0.396 / 85.2% / 24.97 | 181 (0.352); 45 (0.071) (98.24%) |
| tq6i4 | 0.088 / 92.6% / 112.5 | 0.350 / 79.7% / 210.8 | 0.353 / 86.7% / 23.20 | 203 (0.017); 137 (0.077) (98.63%) |
| tq6 | 0.069 / 92.2% / 111.9 | 0.367 / 78.9% / 206.1 | 0.271 / 87.9% / 25.24 | 203 (0.017); 137 (0.077) (98.63%) |
| k6v8i4 | 0.059 / 92.2% / 115.1 | 0.345 / 80.1% / 223.4 | 0.315 / 85.5% / 23.17 | 203 (0.017); 58 (0.134) (99.22%) |
| tq8i4 | 0.053 / 91.8% / 116.8 | 0.331 / 80.5% / 220.0 | 0.252 / 85.9% / 23.81 | 203 (0.017); 96 (0.017) (98.83%) |
| tq8 | 0.054 / 93.4% / 112.3 | 0.279 / 84.4% / 215.2 | 0.151 / 90.6% / 23.70 | 203 (0.017); 96 (0.017) (98.83%) |

**IQ2_XXS, the B70, source code** (exact perplexity 2.80 / 1.39 / 3.16; bounds KL <= 0.0016 / 0.00045 / 0.0018, top-1
>= 95.7 / 97.2 / 96.0%):

| caches | 4K | 32K | 128K |
|---|---|---|---|
| **noise: exact on the B65** | 0.00129 / 97.7% / 2.805 | 0.00036 / 99.2% / 1.380 | 0.00147 / 98.0% / 3.173 |
| tq6 | 0.00304 / 94.5% / 2.802 | 0.00075 / 99.2% / 1.386 | 0.00229 / 98.4% / 3.171 |
| k6v8i4 | 0.00171 / 96.9% / 2.806 | 0.0388 (max 9.8) / 98.8% / 1.440 | 0.00264 / 98.0% / 3.192 |
| tq8i4 | 0.00152 / 96.9% / 2.812 | 0.0395 (max 10.0) / 99.6% / 1.435 | 0.00180 / 98.8% / 3.180 |
| tq8 | 0.00204 / 95.7% / 2.806 | 0.0388 (max 9.8) / 98.8% / 1.436 | 0.00136 / 99.2% / 3.151 |
| (tq8 on the B65 against the B70's exact run) | - | 0.00043 / 99.6% / 1.380 | - |

**Q4_K_M, B65 (layers 0-19) + B70 (20-39), docs** (exact perplexity 138.60 / 855.72 / 143.70; every TurboQuant run kept
the same split and prompt chunks of 2,048; bounds KL <= 0.024 / 0.048 / 0.493):

| caches | 4K | 32K | 128K | greedy code; story (agreement) |
|---|---|---|---|---|
| **noise: exact, layer 20 on the B65** | 0.020 / 96.1% / 139.1 | 0.038 / 89.8% / 874.4 | 0.395 / 79.3% / 146.6 (chunks of 1,024) | 33 (0.020); 96 (0.028) (98.83%) |
| tq4i4 | 0.311 / 84.4% / 129.4 | 1.043 / 60.2% / 804.3 | 0.660 / 69.9% / 130.3 | 33 (0.020); 58 (0.067) (98.63%) |
| tq6i4 | 0.227 / 88.3% / 133.4 | 0.559 / 68.4% / 870.7 | 0.406 / 79.7% / 138.4 | 256; 137 (0.048) (99.02%) |
| tq8i4 | 0.113 / 86.7% / 128.6 | 0.660 / 68.4% / 745.1 | 0.439 / 78.1% / 149.4 | 33 (0.020); 78 (0.104) (98.63%) |
| tq8 | 0.192 / 88.3% / 120.8 | 0.506 / 69.5% / 763.3 | 0.393 / 80.9% / 151.7 | 33 (0.020); 78 (0.104) (98.63%) |

**Verdict.** The first gate (KL <= 0.02, top-1 >= 95%, perplexity +1%) failed everywhere, and so did the exact caches
with nothing but the rounding changed (IQ2_XXS on the other card: 0.055 / 0.330 / 0.274): thresholds below the model's own
noise on the docs. Under the accepted noise-relative gate:
- **IQ2_XXS**: on the docs **tq8** passes (0.054 / 0.279 / 0.151 against bounds 0.068 / 0.412 / 0.343; top-1 93.4 / 84.4 /
  90.6%) and so does tq8i4; tq6 fails (4K KL 0.069 just over 0.068, 32K top-1 78.9% < 80.0%). **On the source code nothing
  passes**: at 4K tq8's KL is 0.00204 against a bound of 0.0016 (tq8i4 0.00152 passes there), and at 32K tq8, tq8i4 and
  k6v8i4 all lose one position completely (row 236: the exact run is certain of the next token, p = 1.000; these runs give
  it p ~ 0 from an almost flat distribution, KL ~10, mean 0.039 against a bound of 0.00045). tq6 keeps that position but
  fails 4K (0.00304, top-1 94.5%).
- **Q4_K_M**: nothing passes on the docs (its noise run moves one layer only, a small perturbation: tq8 is 9.8x / 13x its
  KL at 4K / 32K, within it only at 128K), so its source-code run was not needed.
So every card stays exact.

**The lost position is the model, not a kernel** (taps of that pass, `NS_SCORE_TAP_PASS=30`, exact against tq8 on the B70,
row 3 of the pass): the first attention layer's output differs by 0.47% (the codebook's error), the streams by 0.5% after
it; the gap grows through the delta-product layers (2% by layer 11, 5% at layer 12's attention) and then breaks open at
layers 15-16 (two delta-product layers: the streams 19% then 70% apart, the mixer's output 106%) - a bifurcation of the
recurrent state, after which the row is a different, near-flat prediction; the next row is right again. The same row
survives tq6 and tq8 on the B65: which perturbation tips it is chaotic, not monotone in the bits. Every run is
deterministic (four tq8 runs: the same 0.0388).

**The indexer's keys stay exact**: quantized (i4 / i3) they looked free on the docs at 4 bits, but at 8 bits tq8 beats
tq8i4 at every length (0.054 / 0.279 / 0.151 against 0.053 / 0.331 / 0.252; top-1 93.4 / 84.4 / 90.6% against 91.8 / 80.5 /
85.9%): the top-2,048 picks change with them.

### Speed and memory (tq8, the closest to passing; labelled pp = prompt, tg = generation, tok/s)

Paired server runs against production's binary (8b238008, `prod-dist`; `pair.sh` in /var/mnt/4TBSSD/tq-work: each round
the servers in turn on the same cards, `speed.py` 2 reps a server, 2 rounds, n = 4; the mean paired difference and its
95% t interval; tg@N = the 32 tokens after the N-token prompt). This build also carries speed pass 3 (not deployed), so
"off" (this build, exact) is the fair baseline for the caches themselves.

IQ2_XXS, the B70, 131072 x 2 sessions (one tier):

| test | prod median (n) | off vs prod | tq8 vs prod |
|---|---:|---|---|
| pp 128000 | 1266.6 (4) | -0.3% [-0.8, +0.1] (median 1261.4) | -2.0% [-2.2, -1.8] (median 1241.3) |
| pp 32000 | 1351.6 (4) | +0.1% [-1.5, +1.7] (median 1346.4) | -1.4% [-2.4, -0.5] (median 1328.4) |
| pp 4000 | 1312.4 (4) | +0.8% [-2.5, +4.0] (median 1309.3) | -0.2% [-3.1, +2.7] (median 1299.2) |
| tg code | 60.2 (4) | +6.7% [+4.8, +8.6] (median 64.2) | +5.3% [+4.2, +6.4] (median 63.3) |
| tg doc | 58.0 (4) | +6.0% [+5.3, +6.7] (median 61.3) | +4.1% [+3.3, +4.8] (median 60.2) |
| tg short | 60.2 (4) | +7.4% [+6.0, +8.7] (median 64.6) | +5.6% [+4.7, +6.5] (median 63.6) |
| tg@128000 | 52.9 (4) | +4.4% [-0.4, +9.2] (median 54.9) | +4.2% [+1.1, +7.3] (median 55.6) |
| tg@32000 | 58.6 (4) | +6.1% [-1.9, +14.2] (median 62.2) | +6.4% [+1.5, +11.4] (median 61.6) |
| tg@4000 | 59.7 (4) | +6.8% [+5.1, +8.4] (median 63.4) | +4.5% [+3.1, +6.0] (median 62.1) |

Q4_K_M, B65 + B70, 131072 x 2 sessions:

| test | prod median (n) | tq8 vs prod |
|---|---:|---|
| pp 128000 | 1743.2 (4) | -2.5% [-4.0, -1.1] (median 1691.6) |
| pp 32000 | 1806.6 (4) | -0.0% [-3.8, +3.7] (median 1806.3) |
| pp 4000 | 1556.5 (4) | +0.0% [-4.6, +4.7] (median 1538.6) |
| tg code | 60.9 (4) | +0.0% [-4.5, +4.6] (median 59.5) |
| tg doc | 55.6 (4) | +0.5% [-2.7, +3.7] (median 56.5) |
| tg short | 59.4 (4) | +2.7% [+1.9, +3.6] (median 61.1) |
| tg@128000 | 52.1 (4) | +3.4% [+2.3, +4.6] (median 53.8) |
| tg@32000 | 58.1 (4) | +2.6% [+1.6, +3.6] (median 59.5) |
| tg@4000 | 58.9 (4) | -6.3% [-30.7, +18.1] (median 59.9) |

IQ2_XXS, the B70, the 256K card's shape without drafts (262144,4096: two tiers for both):

| test | prod median (n) | tq8 vs prod |
|---|---:|---|
| pp 210000 | 1163.1 (4) | -1.3% [-1.5, -1.2] (median 1148.5) |
| tg code | 60.5 (4) | +5.2% [+4.7, +5.7] (median 63.7) |
| tg doc | 58.0 (4) | +4.7% [+3.5, +5.9] (median 60.6) |
| tg short | 60.5 (4) | +4.9% [+3.7, +6.2] (median 63.5) |
| tg@210000 | 49.2 (4) | +4.0% [-4.7, +12.7] (median 51.6) |

(pp at 233,110 / 220,555 prompt tokens in the two reps; tg@ the 32 tokens after them.)

So at 128K and below, where the caches all fit in VRAM, TurboQuant costs ~1-2.5% of pp at 128K and ~1.5% of tg against
this build's exact caches (the store and the rotations), and buys nothing: decode at these lengths is bound by the
weights and the indexer, not by the cache reads. Its gain is capacity (below).

**VRAM tiers** (the server's session lines; `probe.sh`):

| card shape | caches | positions in VRAM | pinned host memory | free VRAM after the session |
|---|---|---:|---:|---:|
| IQ2_XXS B70, 716800,32768 | exact | 109,430 | 4.63 GiB | 1.90 GiB |
| | tq8 | 279,007 | 1.70 GiB | 1.78 GiB |
| | tq8i4 | 550,004 | 0.65 GiB | 1.78 GiB |
| | tq6i4, tq4i4 | all 716,800 (one tier) | 0 | >= the 1.5 GiB spare |
| Q4_K_M B65 + B70, 716800,32768 | exact | B65 236,402 / B70 75,088 | 1.83 + 2.45 GiB | 1.73 / 1.73 GiB |
| | tq8 | B65 560,783 / B70 243,121 | 0.30 + 0.92 GiB | 1.72 / 1.67 GiB (with the fix below; before it the 32K session was refused) |
| | tq8i4 | B65 all (one tier) / B70 514,121 | 0.39 GiB | - / 1.68 GiB |
| | tq6i4, tq4i4 | all, both cards | 0 | >= the spare |
| IQ2_XXS B70 + MTP, 262144,4096 | exact | 16,362 | 2.11 GiB | 1.65 GiB |
| | tq8 | 64,414 | 0.86 GiB | 1.65 GiB |
| | tq8i4 | 160,673 | 0.44 GiB | 1.69 GiB |

**Q4_K_M + MTP at 256K with prompt chunks of 2,048 still does not fit** with any width: layers 0-20 need 28.8 GiB on the
B65 with 28.7-28.8 left (exact: 29.0 against 28.6). A two-tier plan charges the K / V caches only for a first VRAM tier
(8,192 positions) and the indexer's keys; the rest is the MTP block's 1.7 GiB, the weights and the arena - TurboQuant
saves ~0.2 GiB of it, not the 0.4 needed. At chunks of 1,024 it loads (exact: B65 53,328 positions in VRAM, 0.80 GiB
pinned). No new card.

**Needles with tq8** (`needle7.py`: one document, vaults at 10 / 50 / 90 %, effort low; test servers on the B70):

| card shape | prompt tokens | found | first read | pp | tg after | the other two |
|---|---:|---|---:|---:|---:|---|
| IQ2_XXS + MTP, 262144,4096 | 120,092 | 3 of 3 | 105.4 s | 1,139 | 77-78 | mounted from the host prompt cache: 2.0 / 1.9 s wall |
| IQ2_XXS + MTP, 262144,4096 | 240,838 | 3 of 3 | 234.7 s | 1,026 | 66-80 | mounted: 2.0 / 2.9 s (exact caches at 252,709: each question read the document again - their 2.6 GB checkpoint did not fit the 4 GiB host cache) |
| IQ2_XXS, 716800,32768 | 678,226 | 3 of 3 | 833.7 s | 814 | 34-36 | read again, 833.8 / 833.9 s (a 3.9 GiB checkpoint: still past the test server's host cache, no disk cache) |

(The exact caches on the same card shapes, speed pass 3 / 700K: pp 1,035-1,046 at 252,709, 807 at 696,230 - the same.)

**Functions** (IQ2_XXS on the B65, a test server, `func.py`; tq4i4 and tq8i4): the tool call (`get_weather`, Paris) came
back as OpenAI tool_calls; the chart's four values right (Apples 12, Bananas 7, Cherries 15, Dates 4); prompt caching:
the second turn reused 94 of 103 prompt tokens (9 fed).

**Fixed on the way** (engine.rs `session`): the long session of a server (more than half of the tokens the load was told
of) goes into VRAM whole only when the other sessions' reserve still fits beside it - with tq8 caches the Q4_K_M 700K
card's 716,800-token session just fit on the B65 in one tier and the 32K session was then refused there ("no room for
2048 positions ... 1.50 GiB free"). Equal sessions (131072 x 2) and the short ones are planned as before; the exact
caches' plans on the cards are unchanged (probes after the fix: Q4_K_M 700K exact B65 236,399 / B70 75,086 positions, IQ2_XXS 700K exact 109,430 - as before, to a few positions of free VRAM).

**What next** (the user's call): TurboQuant does not pay on NemoChonk as the gate stands - its recurrent layers turn the
caches' small errors into lost positions on low-entropy text. Ideas not built: key / value mean-centring (an exact
transform for attention; kvsim: the attention weights' KL -35% at 4 bits), the paper's outlier-channel split, a width per
layer (the first attention layers count most), or 8-bit keys with exact values. The switch and kernels stay for that
work and for phase 2's engines.

## Vision (pictures in chat)

The GGUFs above are text only; the Preview's vision tower is in mistralai/NemoChonk-Nano-95B-A7B-Preview
(consolidated-00003: 276 tensors) and in Unsloth's **mmproj-BF16.gguf** (revision 230bd636, 3,375,479,264 bytes, sha256
6bbdcc3e...; `clip.projector_type pixtral`), which is what the cards use: every tensor of it is **bit for bit** the
original's (checked tensor by tensor against a range-fetch of consolidated-00003; q/k in Mistral's own interleaved-rope
layout, the merger's columns in torch's unfold order), so BF16 loses nothing and needs no conversion; ggml-org's Q8_0
(1.8 GB) would. The uncensored edit leaves the tower alone (it is not in the aimlapi files): the original tower with the
uncensored language model is checked below by what it answers.

**The path** (`llm/nemochonk/src/vision.rs`, kernels `kernels/llm/nemochonk/silo/vision.cpp` / `ncv.h` in the silo; the
products are the shared half / batch GEMMs and RMS norm):

- mistral_common's ImageEncoder: longer side at most 1540 (both sides / ratio, Python's round), then a grid of 28-pixel
  units covering the picture (`(w - 1) / 28 + 1` across), resized to it with **OpenCV's** INTER_CUBIC on float RGB
  (transparency on white), CLIP mean / std. The span: each row of units as `IMG_BIT` ids (the picture's key and the
  unit's place: the same picture the same ids, so prompt caching holds), `[IMG_BREAK]` after each row, the last one
  `[IMG_END]`; the server's marker is the template's `[IMG]`. A picture is `lh x (lw + 1)` positions: 546 for 700 x 577,
  3,080 at most (55 x 55 units).
- mistral_inference's VisionTransformer: patch product, ln_pre RMS norm, 30 blocks of 2048 (16 heads of 128; 2-D RoPE on
  interleaved pairs, rows on the first 32 pairs, columns on the rest; SwiGLU 6144), then pre_mm_projector_norm, the 2 x 2
  patch merger (8192 -> 2048) and the adapter w_out(gelu_tanh(w_in)) to 3072 (params.json:
  projector_gelu_tanh_approximate).
- Memory: the matrices (3.14 GiB) pinned in host memory at load (`NS_NC_VISION_PIN`, default on; skipped when it would
  leave less than 8 GiB of MemAvailable: then each picture reads them from the file), copied a block at a time into the
  **first GPU's prompt arena** (1,143 MiB at 2,048-row chunks) - **no VRAM of its own**: the load plan and the free VRAM
  after the load are the text card's (IQ2_XXS on the B70 with the tower: 4.4 GiB free after the load, as without it; the
  B70 reads the chart right, its tower 0.44 s). The largest picture's work is
  1,100 MiB of the arena; a smaller arena (`NS_NC_CHUNK`) caps the side at load so a picture always fits.
- The SwiGLU's half product: the last block's values reach ~1.7e5, past half's range (the whole tower went to inf on a
  924 x 924 cat); each row is scaled by a power of two into range and the down product's row scaled back
  (`ns_ncv_swiglu_f16` / `ns_ncv_add_scaled`; 1 for nearly every row).

**Reference**: `reference/nemochonk/vis-fetch.py` (the tower's tensors from consolidated-00003 by HTTP range, 3.34 GB) and
`vis-ref.py` (mistral_common 1.13.1's ImageEncoder + mistral_inference 1.6.0's VisionTransformer / PatchMerger /
VisionLanguageAdapter on those weights, float32, CPU, memory-capped; xformers replaced by SDPA: one picture attends to
itself whole; both Apache-2.0). `the_tower_on_a_gpu` (`cargo test -p nextsycl-llm-nemochonk`, NS_NC_FILE /
NS_NC_VISION / NS_NC_VISION_PICS / NS_NC_VISION_REF) compares the span, the pixels and the rows. Also llama.cpp's mtmd at
PR 35025's head (`pixtral` projector, CPU, `reference/qwen4/q4-vis-ref.sh` with this card's files): it works now (it
reads the chart right), so it is a second reference for the rows and the greedy text; it puts the mmproj's own
`v.token_embd.img_break` row at each break where Mistral's code (and this engine) embed the `[IMG_BREAK]` token.

**Tower parity** (B65, 2026-12-19; rows = the 3072-wide rows the language model reads; cosine whole, and per unit the
least and the mean):

| picture | units (positions) | from the reference's pixels | from ours (our decode + resize) | pixels vs the reference's |
|---|---|---|---|---|
| chart.png 800 x 560 (a bar chart) | 29 x 20 (600) | 0.99994 (least 0.9919, mean 0.99992) | 0.99991 (0.981, 0.99990) | worst 1.2e-4 |
| receipt.png 620 x 760 (text) | 23 x 28 (672) | 0.99995 (0.983, 0.99991) | 0.99996 (0.978, 0.99990) | worst 1.3e-4 |
| a labrador, JPEG 700 x 577 | 25 x 21 (546) | 0.99987 (0.980, 0.99994) | 0.98897 (0.524, 0.98499) | worst 0.071, mean 0.0043 |
| a cat, JPEG 1600 x 1598 | 55 x 55 (3,080) | 0.99933 (0.545, 0.99929) | 0.99813 (0.568, 0.99816) | worst 0.041 |
| the cat as PNG 924 / 1176 / 1316 | 33 / 42 / 47 a side | 0.99982 / 0.99988 / 0.99936 | 0.99985 / 0.99989 / 0.99934 | worst 6e-5 |

Against llama.cpp's mtmd rows of the chart (its own tower, bf16 accumulation, its own resize; break rows left out):
this engine 0.99710 (mean a unit 0.99683), Mistral's own float32 code 0.99721 (0.99697) - the engine sits with the
reference, both a little apart from llama.cpp.

The few weak units (16 of 2,209 below 0.99 at 1316, the least 0.36) are the tower's high-norm "sink" units, where
precision tells: the reference run in **bfloat16** (the model's own precision, `vis-ref.py --bf16`) is much further from
the float32 one (whole 0.9846, 322 units below 0.99, the least 0.10) than this engine is (0.99938, 16, 0.36). The JPEG
rows differ by the decoder (the `image` crate against PIL's libjpeg-turbo: a few levels on chroma edges), not the
resize: PNGs match to 1e-4.

**End to end** (greedy, effort low; `llm generate --image` on the IQ2_XXS and a test server on the Q4_K_M over both cards
with OpenAI `image_url` data-URL parts, `vsteps.py`):

| prompt | IQ2_XXS (one card) | Q4_K_M (B65 + B70, through /v1/chat/completions) |
|---|---|---|
| chart: "What does this chart show? Give the value of each bar." | Fruit sold on Monday: Apples 12, Bananas 7, Cherries 15, Dates 4 (all right) | the same four values + "Total: 38" (right) |
| receipt: "Transcribe this receipt exactly, line by line." | all 13 lines exact | all 13 lines exact |
| labrador: "Describe this photo in two sentences." | a light tan dog in profile on green grass, floppy ears, curved tail | "A yellow Labrador Retriever stands in profile on a green lawn, looking off to the left..." |
| cat: "What animal is this, and what colour are its eyes?" | an orange/ginger cat, green eyes | an orange (ginger) cat, eyes greenish-yellow |
| two pictures (labrador, cat): "What animal is in each? How do they differ?" | a dog full-body on grass / a cat close-up, ears, whiskers, tail | the same, the Labrador named |
| turn 2 on the chart: "Which fruit sold the most, and how many more than the fewest?" | - | Cherries, 15, 11 more than Dates (4) |

llama.cpp's mtmd (Q4_K_M, CPU) on the chart prompt reads it the same way (`[THINK]... Fruit sold on Monday. Apples 12
Bananas 7 Cherries 15 Dates 4. Could mention total 38`); its greedy text has near ties from the fifth token (gaps 0.15-0.4),
so the texts part there as the text-only checks did.

**Prompt caching** (directive 1): a picture's ids are the same each time, so a turn after a picture reuses it: the
chart's second turn reused 628 of 696 positions (the whole first turn, picture included: 68 fed in 0.5 s). The same
single-turn picture prompt sent twice reuses nothing, as for text (the server always feeds at least the last token, and a
one-turn prompt has no checkpoint before its picture), but its rows are not made again (kept with the picture: 628
positions fed in 0.6 s against 1.5 s the first time).

**Cost per picture** (B65; the tower alone, warm; the prompt pass after it at the model's own pp):

| picture | patches | units / positions | tower |
|---|---|---|---|
| 700 x 577 | 2,100 | 525 / 546 | 0.41 s |
| 800 x 560 | 2,320 | 580 / 600 | 0.45 s |
| 620 x 760 | 2,576 | 644 / 672 | 0.51 s |
| 924 x 924 | 4,356 | 1,089 / 1,122 | 1.00 s |
| 1176 x 1176 | 7,056 | 1,764 / 1,806 | 2.16 s |
| 1316 x 1316 | 8,836 | 2,209 / 2,256 | 3.14 s |
| 1540 x 1540 (the largest) | 12,100 | 3,025 / 3,080 | 5.69 s |

Of each, 0.13-0.14 s is copying the matrices from pinned memory; past ~2,500 patches the float32 attention (scores
materialised a block of rows at a time) dominates - a flash-style XMX attention is the next speed-up. Through the server
(Q4_K_M): the chart's 628-token prompt read in 1.5 s with its picture, the cat's 3,107 in 7.6 s; tg unchanged (~60).

## Copy drafts (2026-12-26)

The qwen4 engine's echo (docs/ports/qwen4-35b-a3b.md round 11; after the museglimmer engine's, itself after Sneo's Muse Glimmer
work, MIT) on this engine: when the answer repeats the conversation - an edited file, a quoted passage - the continuation of the
earlier copy is a draft that costs no drafter pass, and a long one is worth a wide verify pass. Build copy `~/src/nextsycl-g5`
(baseline = main 19aca1dd's `dist/nextsycl-g5base` + `silo-g5base/`), scripts `~/src/g5-{build,locked,run,memwatch}.sh`, work
dir `/var/mnt/4TBSSD/g5-work` (`gen.sh` one `llm generate` of a card as registered, `card.py`, `prize.py` the copy analysis and
the planner's replay, `steps.py` / `byop.py` the step logs and device stamps by part, `nc/s1.sh`..`s4.sh` the checks; `bench/`
the server A/B: `srv.sh` a test server of a card's registered env - `--ctx` as registered, `--parallel 2` - in container
`g5-srv-<its GPUs>` on :18990-18992, `ask2.py`, `ab.sh`, `tab.py`, `tasks-g5.json`; outputs `nc/out/`, `bench/results.jsonl`,
`bench/text-*.txt`). pp =
prompt tokens / s, tg = generated tokens / s; every task greedy at `reasoning_effort` low.

### Step 1: the prize

The IQ2_XXS B70 card as it is (19aca1dd, `llm generate`, greedy, effort low; the -b70-mtp card's MTP drafts on three tasks),
the copy analysis of its texts (`prize.py`: "copy >= K" the share of generated positions whose next K tokens are somewhere in the
context before them, verbatim; "in runs" the tokens inside maximal verbatim runs of at least 8 / 16 / 32). NemoChonk thinks
before it answers even at effort low: the 900-token edit is ~650 tokens of thinking and the file's first ~250, so the whole edit
(the same prompt, 1,800 tokens of room: 1,559 generated) is in the table too.

| task | prompt | generated | copy >= 8 / 16 / 32 | in runs >= 8 / 16 / 32 | tg | -b70-mtp tg (drafts kept) |
|---|---|---|---|---|---|---|
| **whole edit** | 844 | 1,559 | 51.9% / 45.7% / 40.8% | 908 / 832 / 760 | 63.38 | |
| edit (900) | 844 | 900 | 22.1% / 15.2% / 10.7% | 266 / 212 / 158 | 63.59 | 78.20 (482 / 707) |
| code (Python, 256) | 75 | 256 | 12.5% / 8.6% / 2.3% | 46 / 37 / 37 | 63.54 | 87.49 (148 / 193) |
| chat (200) | 102 | 200 | 5.5% / 0 / 0 | 39 / 0 / 0 | 63.11 | 67.37 (91 / 170) |
| prose (256) | 44 | 256 | 8.2% / 5.1% / 0 | 28 / 28 / 0 | 63.50 | |
| long (a 10K-token document question) | 10,349 | 256 | 30.1% / 16.8% / 10.2% | 133 / 73 / 57 | 61.54 (pp 1,326) | |
| doc8k (a 14K-token summary) | 13,903 | 256 | 12.1% / 5.5% / 0 | 52 / 29 / 0 | 61.00 (pp 1,366) | |
| doc32k (a 54K-token summary) | 54,348 | 256 | 4.7% / 0.4% / 0 | 26 / 16 / 0 | 58.55 (pp 1,333) | |

The echo's next-token guess at every position of these texts with the true prefix (the whole edit, code, chat, prose, long,
doc8k, doc32k), by its match's length: 2 tokens 147 of 391 right, 3 91 of 196, 4-5 112 of 180, 6-11 178 of 214 (83%), 12-23 130
of 144 (90%), 24+ 711 of 718 (99%) - below the qwen4 calibration (`echo::chance`) on the shorter matches, which the planner's
record of the echo in the conversation scales down where it shows; the table is kept.

**What a verify pass costs** (the whole edit, this build's `NS_NC_ECHO_FIX=N` - every copy chain of N - 1+ guesses verified at N
rows -, a step's wall time from `NS_NC_STEPLOG`, medians; 9 / 17 / 25 rows from the planner run's steps):

| rows | 1 (plain) | 2 | 4 | 8 | 9 | 16 | 17 | 32 |
|---|---|---|---|---|---|---|---|---|
| ms a step | 15.55 | 19.13 | 23.94 | 33.75 | 45.7 | 60.79 | 73.9 | 117.0 |
| against one row | 1 | 1.23 | 1.54 | 2.17 | 2.94 | 3.91 | 4.75 | 7.52 |
| ms a token if every guess is kept | 15.55 | 9.6 | 6.0 | 4.2 | 5.1 | 3.8 | 4.3 | 3.7 |
| run tg, every chain at these rows (1,559 tokens) | 63.4 | 83.0 | 97.8 | 97.6 | | 77.6 | | 52.9 |

By part (device stamps, `NS_NC_PROFILE=gpu NS_PROFILE=gpu`, the fixed runs less their plain steps' share of a copies-off run, ms a
step; `byop.py`):

| part | 1 row | 8 rows | 16 rows | 32 rows | a row (16 -> 32) |
|---|---|---|---|---|---|
| dense products (Q8_0: attention, delta product, shared expert, latent; 8 columns a launch) | 7.74 | 12.14 | 22.49 | 42.57 | +1.26 |
| routed experts (IQ2_XXS / Q2_K, an entry a row's expert) | 2.16 | 11.42 | 21.42 | 40.97 | +1.22 |
| router (float32, a row at a time: oneMKL picks its kernel by the row count) | 0.46 | 2.60 | 5.01 | 9.79 | +0.30 |
| head (Q8_0 262,144 x 3,072) | 1.43 | 1.60 | 3.20 | 6.42 | +0.20 |
| quantize, attention + indexer, delta product (+ its rollback), streams, the rest | 3.83 | 5.88 | 8.84 | 14.50 | +0.35 |
| **whole step** | **15.62** | **33.63** | **60.96** | **114.24** | **+3.33** |

A row costs ~0.16 of a one-row pass inside a group of 8 and each group of 8 past the first ~0.77 more (its dense products read the
matrices again: the decode products take 8 columns a launch); the routed experts (each row its own 10 of 512 a layer) are a third
of a wide pass, the router a twelfth. 32 rows keep a token for 3.7 ms against a plain step's 15.6. The replay of the logged texts
under the planner (`prize.py` with this shape, plain decode the other path): whole edit 1.60x (oracle 1.91x), edit (900) 1.17x
(1.39x), long 1.17x (1.68x), doc8k 1.09x (1.25x), code 1.08x (1.27x), prose 1.04x (1.16x), chat 1.03x (1.17x), doc32k 1.02x
(1.22x). It pays: built.

### What changed

| change | file | switch | numerics |
|---|---|---|---|
| copy drafts: the decoder indexes its conversation (the server's `set_context`: prompt + committed tokens; `generate` the prompt) - `echo.rs`, the qwen4 engine's index and votes | `echo.rs`, engine `Decoder`, lib `set_context` | `NS_NC_ECHO` (default 1) | none: the verify pass decides every token |
| the planner (deepseek41's / minimaxm3's, `copy.rs`): per step, planned at the end of the step before so the MTP block makes no drafts for a copy step; the echo's chain cut where its expected tokens a millisecond are most - each guess's chance by its match and share scaled by the echo's record in the conversation, a pass's time the measured shape above times the conversation's measured one-row time (its copy steps' own once measured) - against the conversation's measured rate (plain steps, or the MTP block's steps with their draft passes); the guesses past a step's first token scaled by the copy steps' **yield** (tokens committed over expected, from a prior of 8, at most 1); a 1.4 margin until the echo has been right 16 times and as often as it claimed and a copy step has yielded at least 0.8, then 1.15; a first guess at least 0.8 likely, at most 3 guesses + 2 for each guess right since the echo's last wrong one; the chain asked to its full length only when its first guess may pass, a guess at a time while the product of its chances stays at least 0.25; a chain stops before a picture's unit or an id past the vocabulary | `copy.rs`, engine `plan_copy`, `step` | `NS_NC_ECHO_ROWS` (32), `NS_NC_ECHO_FIX`, `NS_NC_STEPLOG` | none |
| wide verify passes: a copy pass of more rows than the MTP snapshots (every copy pass on a card without the MTP block) runs its rows through the decode products - the quantized rows in groups of 8 (each group its own Q8_1 / split layout: the silo's products take 8 columns a launch and the split layout's offsets are a launch's columns), every product 8 columns a launch, the float32 router a row at a time, the routed experts' entries in one launch (an entry is one row's expert), decode attention (runs of 128 keys; the tiered kernel past the VRAM tier) - instead of the prompt path past 8 rows | engine `decode`, `few`, `quantize_rows`, `matmul`, `gdp`, `attention`, `moe` | (with `NS_NC_ECHO`) | **bit for bit** a one-row pass a row |
| a wide pass's rollback: each delta-product layer's state and conv inputs before the pass, the pass's q / k / v projections and its gates (the decay, beta after its sigmoid) made in the arena of its GPU at the pass's start (below everything the pass takes, good until the next pass: no VRAM of its own, the load plan, the arenas and the sessions as before); a rollback to row k puts the state and conv inputs back and runs the conv, the L2 norms and the scan over rows 0..k-1 again with the same kernels - the same state, bit for bit; the MTP block's pending row from the pass's kept rows (`vh`: up to 32 rows) | engine `WideGdp`, `Wide`, `pass_in`, `rollback_in` | - | bit for bit |
| `forward_rows` of 2 ..= `max_verify` rows is a verify pass; `max_verify` is 32 with copy drafts (`nextsycl llm spec-check --rows 2..32`) | engine `forward_rows`, `max_verify` | - | - |

### Speed: the baseline against this build (server, interleaved)

`bench/ab.sh`: a test server a build of the card's registered env (`llm serve FILE --gpu <card's> --ctx <card's> --parallel 2`),
in one process each: the repeated-request sequence first - chat, the whole edit three times, two fresh variants of it (its
first line changed: varA, varB), code - then the 900-token edit, its first 256 (edit), prose, the 10K question (long), the 14K
and 54K summaries (doc8k, doc32k); greedy, `reasoning_effort` low. Round 1 the baseline first, round 2 this build first.

The first planner (no yield, no cap; IQ2_XXS B70 card, `131072` x 2 sessions), tg:

| # | task | baseline | first planner | gain | drafts kept / made |
|---|---|---|---|---|---|
| 0 | chat | 63.54 / 64.13 | 65.26 / 65.82 | +2.7% | 16 / 21 |
| 1 | whole edit | 63.63 / 63.20 | 101.19 / 100.10 | +58.7% | 747 / 770 |
| 2 | whole edit again | 63.63 / 63.35 | 101.45 / 100.74 | +59.2% | 747 / 770 |
| 3 | whole edit again | 63.57 / 63.16 | 101.11 / 100.42 | +59.0% | 747 / 770 |
| 4 | varA | 63.32 / 62.99 | 101.09 / 101.38 | +60.3% | 782 / 810 |
| 5 | varB | 63.86 / 63.63 | 117.43 / 116.72 | +83.7% | 777 / 796 |
| 6 | code | 63.81 / 63.69 | 69.05 / 69.10 | +8.4% | 35 / 38 |
| 7 | edit (900) | 64.04 / 64.08 | 74.99 / 74.54 | +16.7% | 184 / 197 |
| 8 | edit (256) | 64.11 / 64.01 | 63.67 / 63.48 | -0.8% | 1 / 5 |
| 9 | prose | 64.22 / 63.44 | 66.93 / 66.85 | +4.8% | 22 / 25 |
| 10 | long | 61.24 / 61.27 | 72.09 / 71.99 | +17.6% | 58 / 69 |
| 11 | doc8k | 60.70 / 60.92 | 66.33 / 66.23 | +9.0% | 26 / 28 |
| 12 | doc32k | 58.51 / 58.31 | 59.24 / 59.55 | +1.7% | 13 / 16 |

pp unchanged (long 1,315 / 1,325 against 1,337 / 1,318; doc32k 1,327 / 1,327 against 1,326 / 1,324). The texts: 13 of 13 the
baseline's bytes in both rounds. The repeated edits keep their speed (101.1-101.5, 100.1-100.7): the server's two 131,072-token
sessions are both in VRAM (no session took a host tier), and a copy pass takes no memory of its own.

The -b70-mtp card (`262144,4096`, MTP 2 drafts), the first planner, tg:

| # | task | baseline | first planner | gain | drafts kept / made (MTP + copies) |
|---|---|---|---|---|---|
| 0 | chat | 68.66 / 68.65 | 67.72 / 67.67 | **-1.4%** | 95 / 174 |
| 1-3 | whole edit (x 3) | 87.96 / 87.78, 87.94 / 87.80, 87.90 / 87.77 | 106.56 / 105.66, 106.62 / 107.40, 106.65 / 107.29 | +20.8%, +21.8%, +21.8% | 1,114 / 1,348 |
| 4 | varA | 87.83 / 88.35 | 107.98 / 109.05 | +23.2% | 1,148 / 1,374 |
| 5 | varB | 92.37 / 92.42 | 119.91 / 119.63 | +29.6% | 1,004 / 1,153 |
| 6 | code | 87.93 / 88.07 | 85.38 / 86.11 | **-2.6%** | 154 / 202 |
| 7 | edit (900) | 78.86 / 78.80 | 83.13 / 83.09 | +5.4% | 514 / 742 |
| 8 | edit (256) | 74.25 / 74.22 | 74.43 / 74.37 | +0.2% | 130 / 205 |
| 9 | prose | 69.20 / 70.22 | 71.92 / 71.82 | +3.1% | 125 / 220 |
| 10 | long | 83.89 / 84.66 | 86.68 / 86.51 | +2.8% | 153 / 191 |
| 11 | doc8k | 70.99 / 71.31 | 75.15 / 75.04 | +5.5% | 138 / 212 |
| 12 | doc32k | 70.79 / 71.58 | 71.54 / 71.94 | +0.8% | 138 / 208 |

The texts: 13 of 13 the baseline's bytes in both rounds. It lost on code (-2.6%) and chat (-1.4%) in both rounds, against MTP steps that keep ~2.2
tokens for ~31 ms (B65 step log, `nc/s6.sh`): after two fully kept chains the ramp let 16- and 32-row chains through, and in
code and chat the echo's long matches break off after a few tokens (16-row steps keeping 1, 4, 6; 109 ms each against the MTP
block's ~14.5 ms a token). The record of the echo hardly moved (a chain that breaks off at its fifth guess claims five and was
right four times). Two changes followed: the copy steps' **yield** - the tokens they committed over the tokens the
planner expected of them, from a prior of 8 as expected, at most 1 - scales every guess past a step's first token; and after a
copy step that broke off at its g-th guess the next chains have at most 3 + 2 g guesses, two more for each right guess since
(the ramp from where it broke). Then (with inkling2's long-context losses, below) the ramp became the echo's run: a chain has at
most 3 guesses + 2 for each guess right since the echo's last wrong one, on any step - a phrase that only looks like a copy
starts short as well - and the first-copy exception (a proven echo's first copy step at 0.9 of the margin) went: the 1.15 margin
now also needs a copy step in the conversation and a yield of at least 0.8 (a conversation's first copy step clears 1.4).

**The final planner** (rounds 3-4 here, the -b70-mtp card's 3-4 and the Q4_K_M card's 1-2 ran the build before the last
commit, which only asks a chain a guess at a time while its reach stays at least 0.25 - the same cuts in practice; `nc/s10.sh` ran
the last commit), the IQ2_XXS B70 card, rounds 3 (baseline first) and 4 (this build first), tg:

| # | task | baseline | this build | gain | drafts kept / made |
|---|---|---|---|---|---|
| 0 | chat | 63.45 / 63.95 | 68.08 / 68.20 | +7.0% | 16 / 21 |
| 1 | whole edit | 63.35 / 63.48 | 100.24 / 99.86 | **+57.8%** | 736 / 754 |
| 2 | whole edit again | 63.56 / 63.53 | 100.15 / 99.79 | **+57.3%** | 736 / 755 |
| 3 | whole edit again | 63.37 / 63.59 | 100.11 / 99.55 | **+57.3%** | 736 / 755 |
| 4 | varA | 63.39 / 63.47 | 101.72 / 101.33 | **+60.1%** | 782 / 807 |
| 5 | varB | 63.81 / 63.87 | 116.88 / 116.66 | **+82.9%** | 772 / 790 |
| 6 | code | 64.30 / 64.19 | 70.22 / 70.48 | +9.5% | 35 / 38 |
| 7 | edit (900) | 64.36 / 63.86 | 73.35 / 73.79 | +14.8% | 170 / 180 |
| 8 | edit (256) | 64.59 / 64.02 | 63.42 / 63.78 | -1.1% | 1 / 4 |
| 9 | prose | 63.99 / 64.73 | 66.84 / 67.02 | +4.0% | 22 / 24 |
| 10 | long | 61.56 / 61.54 | 70.46 / 70.32 | +14.4% | 51 / 62 |
| 11 | doc8k | 61.35 / 61.49 | 66.42 / 66.22 | +8.0% | 26 / 28 |
| 12 | doc32k | 58.74 / 58.77 | 60.27 / 60.14 | +2.5% | 13 / 16 |

pp unchanged (long 1,354 / 1,331, doc32k 1,306-1,323 both). The texts: 13 of 13 the baseline's bytes in both rounds (and the
first planner's rounds 1-2). The repeated edits keep their speed in one process (100.2 / 100.2 / 100.1; the variants 101.7,
116.9). **Edit (256)** - the edit's thinking - loses 1.1%: three short copy steps on code names the thinking quotes, which break off
at once (`nc/s10.sh`, the step log: 6 / 8 / 6 rows keeping 2 / 1 / 1 tokens, 28-33 ms each against a 15.5 ms one-row step); by
`llm generate` (the last commit) the baseline 64.32 / 64.57, this build 64.21 / 63.93, this build with copies off 64.67 / 64.55 -
the index and the planner cost nothing measurable, the three steps ~0.4-1%.

The -b70-mtp card, the final planner, rounds 3 (baseline first) and 4 (this build first), tg:

| # | task | baseline | this build | gain | drafts kept / made (MTP + copies) |
|---|---|---|---|---|---|
| 0 | chat | 67.48 / 68.86 | 67.62 / 68.38 | -0.2% | 93 / 173 |
| 1 | whole edit | 87.49 / 87.99 | 106.59 / 106.79 | **+21.6%** | 1,109 / 1,343 |
| 2 | whole edit again | 87.92 / 88.06 | 106.71 / 106.69 | **+21.3%** | 1,109 / 1,343 |
| 3 | whole edit again | 87.85 / 88.13 | 106.85 / 106.68 | **+21.3%** | 1,109 / 1,343 |
| 4 | varA | 88.15 / 88.01 | 107.90 / 108.24 | **+22.7%** | 1,148 / 1,374 |
| 5 | varB | 92.17 / 92.72 | 92.18 / 92.14 | -0.3% | 776 / 935 (no copy step) |
| 6 | code | 87.27 / 88.44 | 89.45 / 89.21 | +1.7% | 156 / 201 |
| 7 | edit (900) | 78.92 / 79.08 | 82.33 / 82.26 | +4.2% | 522 / 750 |
| 8 | edit (256) | 74.28 / 74.44 | 74.51 / 74.42 | +0.1% | 130 / 205 |
| 9 | prose | 69.87 / 70.46 | 71.40 / 71.70 | +2.0% | 125 / 220 |
| 10 | long | 84.00 / 84.88 | 84.58 / 84.53 | +0.1% | 151 / 190 |
| 11 | doc8k | 71.00 / 71.49 | 75.14 / 74.90 | +5.3% | 138 / 212 |
| 12 | doc32k | 71.33 / 71.57 | 72.36 / 71.97 | +1.0% | 138 / 206 |

Code and chat no longer lose (the baseline's own chat runs differ by 2%: 67.48 / 68.86); the price is varB, which the first
planner took to +29.6% and the final one does not copy at all (its first copy step must clear 1.4 against MTP steps that keep 2.6
tokens, and the chains the echo's run allows there stay short). The texts: 13 of 13 the baseline's bytes in both rounds.

**The Q4_K_M card over both cards** (`131072` x 2 sessions; B65 layers 0-19, B70 20-39), the final planner, rounds 1 (baseline
first) and 2 (this build first), tg:

| # | task | baseline | this build | gain | drafts kept / made |
|---|---|---|---|---|---|
| 0 | chat | 62.62 / 62.47 | 63.15 / 63.00 | +0.8% | 3 / 4 |
| 1 | whole edit | 61.47 / 62.28 | 109.27 / 109.04 | **+76.4%** | 723 / 736 |
| 2 | whole edit again | 62.29 / 62.24 | 109.17 / 109.19 | **+75.3%** | 723 / 736 |
| 3 | whole edit again | 62.26 / 62.25 | 109.14 / 109.33 | **+75.5%** | 723 / 736 |
| 4 | varA | 60.58 / 61.42 | 111.80 / 109.66 | **+81.5%** | 705 / 715 |
| 5 | varB | 61.39 / 61.38 | 121.57 / 121.53 | **+98.0%** | 709 / 720 |
| 6 | code | 62.45 / 62.52 | 65.33 / 65.34 | +4.6% | 16 / 17 |
| 7 | edit (900) | 62.36 / 62.32 | 99.84 / 99.70 | **+60.0%** | 537 / 548 |
| 8 | edit (256) | 62.57 / 62.38 | 62.40 / 62.51 | 0.0% | 4 / 7 |
| 9 | prose | 62.64 / 62.67 | 59.36 / 59.37 | (-5.3%: see below) | 0 / 0 |
| 10 | long | 59.56 / 59.61 | 65.49 / 65.51 | +9.9% | 50 / 54 |
| 11 | doc8k | 56.51 / 56.64 | 60.49 / 57.36 | +4.2% | 6 / 7 |
| 12 | doc32k | 56.57 / 56.91 | 56.05 / 58.84 | +1.2% | 24 / 25 |

The Q4_K_M file thinks less on the edit (1,134 tokens generated, the whole file), so the edits nearly double. The texts: 13 of 13
the baseline's bytes in both rounds; spec-check over both cards 0 rows differ (below). **Prose** took no copy step at all (0 / 0),
and its request's wall time is the baseline's (4.6 s in all four runs): the server's split of it moved - its 44-token prompt read
in 0.3 s against 0.5, its 256 tokens in 4.3 s against 4.1 - and the short prompts' read times on this two-card server move both
ways (the warm-up's 21 tokens 0.2 / 0.5 s in round 1, code's 75 tokens 0.5 against 0.3 s in round 2). By itself (`nc/s9.sh`, `llm generate` of the prose prompt on the same two cards,
in turn) the baseline 62.39 / 62.38, this build 62.81 / 62.76, this build with copies off 62.56 - no slowdown; the 44-token
prompt read in 0.3 or 1.0 s whatever the build.

**The B65** (GPU 1; the IQ2_XXS card's file, `llm generate`, the first planner): the whole edit 52.87 -> 87.26 (+65%; 851 of 873
guesses kept), code 53.52 -> 55.83 (+4.3%), the chart picture's question 52.63 -> 53.18; every text the baseline's bytes.
**The IQ2_XXS 700K card** (`716800,32768`: the long session two-tier, 69,854 positions of its caches in VRAM and 646,946 in pinned
host memory; run on the B65 with the first planner, rounds 1 / 2): chat 53.87 / 53.85 -> 53.89 / 53.88, the whole edit 53.16 /
53.05 -> 87.96 / 87.94 (+65.6%) and again 53.16 / 53.15 -> 87.43 / 87.96, code 53.76 / 53.76 -> 56.04 / 56.01 (+4.2%), long
51.32 / 51.27 -> 63.09 / 63.00 (+22.9%), doc32k 48.23 / 48.62 -> 49.04 / 48.78 (+1.0%); 6 of 6 texts the baseline's bytes.

### Which cards

On by default (`NS_NC_ECHO=1`, the engine's default; no card sets anything) on every nemochonk card: the IQ2_XXS B70 card, the
Q4_K_M two-card card, the -b70-mtp card (beside the MTP block), and the 700K cards (the IQ2_XXS 700K card measured on the B65;
the Q4_K_M 700K card not measured - the same engine and session layout as its 128K twin, which gains). `NS_NC_ECHO=0` turns them
off. Once deployed, every registered nemochonk card takes copy drafts without a card change.

### What is left

- **A wide pass's routed experts**: a third of a wide pass (+1.2-1.3 ms a row on the IQ2_XXS B70), each row's 10 of 512 read by
  their own entries. A union of the rows' experts (each read once for all its rows, qwen4's `experts_union` in this silo) would
  lower the slope where the rows share experts.
- **The dense products' 8 columns a launch**: each group of 8 rows past the first reads the matrices again (~0.77 of a pass: 10.6
  ms of dense products a group against 7.7 for one row); 16 columns a launch (the per-column sums are the same statements) would
  save most of a group's re-read on 16- and 32-row passes, if the registers hold.
- **Thinking that quotes the file**: the edit's first 256 tokens lose ~1% to short copy chains that break off at once (the echo's
  chance table is the qwen4 bench's; this model's thinking quotes names, not runs). A calibration of its own, or a first copy step
  only past a longer match, would take them out.
- **The router** stays a row at a time (oneMKL picks its float32 kernel by the row count: 0.3 ms a row).
- t1 in the server: a long copy step spends as many of the shared stream's draws as it commits, so a copy step that overshoots
  `max_tokens` moves the next request's draws (qwen4's note); the acceptance rule is unchanged (draw-and-match).
- Not measured: the Q4_K_M 700K card (its IQ2_XXS twin was, on the B65), TurboQuant caches with copies (the caches are read as by
  any decode row; every card keeps them exact), two users paired with copies (the server's two-request rounds take no drafts).

### Exactness

- **`nextsycl llm spec-check --rows R`** (the edit prompt, 48 greedy tokens one at a time as the reference, then every offset's
  R-row verify pass rolled back to its first row, every row's logits compared): the IQ2_XXS file on the B70, R = 2, 4, 8, 9, 16,
  32 - **0 rows with any difference** (worst max|diff| / max|ref| 0.00e0; 94 / 180 / 328 / 360 / 528 / 544 rows); on the B65
  every other width a copy pass may have, R = 3, 5-7, 10-15, 17-31: **0 rows differ** at each (138 to 600 rows a width) - every
  width from 2 to 32 checked; the Q4_K_M file over both cards (B65 + B70), R =
  2, 8, 9, 16, 32: **0 rows differ** (94 / 328 / 360 / 528 / 544 rows); the -b70-mtp card's setup (the MTP block loaded, 2 drafts; B65) R = 2, 3 (the MTP snapshots) and 4, 16, 32 (wide passes
  with the block's rows): **0 rows differ** (94 / 138 / 180 / 528 / 544 rows).
- **Greedy texts**: `llm generate` of the whole edit at fixed 2 / 4 / 8 / 16 / 32-row copy passes and under the planner (B70):
  the baseline's ids (md5 3120b48e) every time, and the build with `NS_NC_ECHO=0` the same; the B65 (IQ2_XXS): the whole edit
  (7f4f8c67), code (124a08ab) and **a chart picture's question** (`--image`, 628 prompt positions; 680896b5; a copy step taken)
  the baseline's ids; the -b70-mtp card's code and chat on the B65 (step log runs) the baseline's ids; the Q4_K_M card over both
  cards: the whole edit at fixed 8 / 16-row passes and under the planner the baseline's ids (e7fd8b9d; tg 61.39 -> 108.60, 57 copy
  steps keeping 723 of 841 guesses). Every server round: every text the baseline's bytes (the IQ2_XXS B70 card 13 of 13 in each of rounds 1-4, the -b70-mtp card 13 of 13 in each of
  rounds 1-4, the Q4_K_M card 13 of 13 in rounds 1-2, the IQ2_XXS 700K card on the B65 6 of 6 in rounds 1-2: the first planner's and
  the final one's).
- At a temperature a copy guess is kept when the sampler's draw for its row is the guess (one draw a committed token), as the MTP
  block's drafts; the t1 rule is unchanged.

## Not verified

- Contexts past 716,800 (the 700K cards; the model's own limit is 1,048,576). The needles at 700K are n = 1 a size (3
  vaults each), effort low; long-context answer quality past retrieval not judged.
- The 700K cards beside production's other models in host memory (sized from MemAvailable at session start, refused when
  the pinned bytes + 8 GiB do not fit; MemAvailable was >= 48 GiB in every run). Not registered, not run under the front door.
- The MXFP4_MOE 700K card (optional; not made). Option B (Q8_0 caches in VRAM) not built.
- The MTP block's exactness against llama.cpp's own MTP (PR 35025's loader takes it only as a separate draft model);
  checked here as drafts that leave the greedy text unchanged (spec-check 0 difference, 256 tokens equal).
- llama.cpp numbers on Linux are Vulkan (Mesa ANV): its two-card decode (Q4_K_M 13.9, MXFP4 8.4 tok/s) is far below its
  one-card IQ2_XXS (24.5) and foobarbif's Windows numbers - the Linux Vulkan multi-GPU path, not tuned here; no SYCL build
  of the PR was tried.
- The Q3_K_M host tier with production's other models in host memory (sized from MemAvailable at load, refused when the
  pinned bytes + 8 GiB do not fit; MemAvailable was 56 GiB in every run).
- Pictures: no LM-side logit comparison with a picture (llama.cpp's mtmd lays out `[IMG_BREAK]` from the mmproj, not the
  token); the JPEG decoder is not libjpeg-turbo; the -700k cards' vision entries.

## Gotchas

- The aimlapi file writes every tensor 4-D (ggml's ne padded with ones: `(3072, 9216, 1, 1)`): the engine drops the
  outer ones (`dims`), or every matrix reads as one row.
- A copy of the aimlapi repo's Q3_K_M header, not the Q4_K_M part 1, came with the port's brief: the real part 1 is a
  normal split shard (577 tensors, `split.count` 2) - read a file's own header, not a copy of it.
- oneMKL picks its float32 GEMM kernel by the row count: the router (and the MXFP4 file's indexer head weights) of a
  verify pass's rows differed from one-token passes until decode rows went one at a time.
- The model thinks (`[THINK]...[/THINK]`) even at effort low; the server returns it as `reasoning_content`.
