# Qwen4-35B-A3B (unsloth GGUF): port notes

Engine: `llm/qwen4` (the file's `general.architecture` is `qwen4exp`, the Qwen3.8-Flash-Next engine's, but the file is
laid out differently - see below), its kernels `kernels/llm/qwen4/`, its silo `kernels/llm/qwen4/silo/`. Files:
`unsloth/Qwen4-35B-A3B-GGUF` (Apache-2.0), `UD-Q4_K_XL/` (2 shards: the trunk 24.72 GB, the engram table 11.52 GB) at
`/var/mnt/4TBSSD/nextsycl-models/qwen4-35b-a3b` on hardac1. Card: `model-cards/llm/qwen4-35b-a3b-q4kxl.yml`.

## The model (from the file's metadata and tensor table)

- 40 trunk layers + 1 MTP block (block 40, `nextn_predict_layers` 1; `block_count` 41), hidden 2048, vocabulary 248,320
  (gpt2 BPE, pre `qwen4`), context 1,048,576 natively. Residual: hyper-connections, 4 streams of 2048, low rank 256.
- 30 layers of **Gated DeltaNet** (all but 3, 7, ..., 39): qkv + z as one 2048 -> 12288 matrix (qkv 8192 = q 16 x 128 |
  k 16 x 128 | v 32 x 128, then z 4096), beta + alpha one 2048 -> 64 matrix, a 4-tap causal conv + SiLU over qkv, q / k
  L2-normed, `gate = softplus(alpha + dt) * ssm_a`, sigmoid beta, the delta-rule recurrence (state 32 x 128 x 128), the
  output `rms_norm(o) * w * sigmoid(z)` (Qwen3.5's is SiLU), `ssm_out` 4096 -> 2048.
- 10 layers (+ the MTP block) of **QSA**: 16 query heads x 256 (`attn_q` rows 8192 = per head [q 256 | gate 256]), 2 KV
  heads, q / k RMS norms, NEOX rotary on 64 dims at 1e7 (text positions: IMRoPE sections 11/11/10 all equal), output gate
  `sigmoid`; an indexer of 4 query heads x 128 over **pooled keys** (blocks of 4 cells: the mean of their raw keys, RMS-
  normed, rotated at the block's first position) scores the complete blocks, the best 512 blocks (2048 cells) and the
  incomplete tail are all a query reads (so up to 2048 cells and a few more attention is dense).
- MoE every layer: 256 experts of 512, top 8 (softmax, renormalized, no scale), one shared expert of 512 behind a sigmoid
  scalar gate. No dense FFN.
- **Engram** (the Flash-Next family's "PLE"): layer 1 only; each token's 2- and 3-gram hashes pick 16 rows of 128 (8 heads
  a gram order) of a 160M-row IQ4_NL table (shard 2, 11.52 GB, never on the card: rows are read from the file), gated by a
  key / query score, convolved (4 taps, dilation 3, 9 rows of history) and added to the residual streams.
- The file fuses what Flash-Next's keeps apart: `attn_qkv_gate` (qkv | z), `ssm_beta_alpha`, `hc_*_down_inject`
  (down 256 rows | inject 4 rows), and has the MTP block inside (`blk.40.nextn.*`). It is not Flash-Next's layout, so the
  `qwen4exp` engine (Strata's kernels, built for 2560 / 48 heads / 512 experts / 10 used) cannot run it: **a new engine**
  with generic kernels. The registry names it `qwen4exp.fused` (`engine_arch`: the fused tensors are what tell).
- Types in UD-Q4_K_XL: attention / GDN / HC / shared experts Q8_0 (the last block Q5_K), routed experts gate / up Q4_K
  (layers 0-23) or Q5_K, down Q6_K (24 layers) or Q5_K, the router and indexer-norms F32, the indexer and engram
  projections BF16, embeddings IQ4_NL, output Q6_K.

## Reference

llama.cpp mainline (`src/models/qwen4exp.cpp`, the checkout of 2026-12-03 at `~/src/llama.cpp-ling`), CPU only, the same
file, through `reference/inkling2/ink-dump.cpp` (named graph tensors as float32, greedy tokens with their gaps), as
`reference/qwen4/q4-dump.sh`. Its graph is the spec above (llama.cpp's names: `hc_mixed-N`, `linear_attn_out-N`,
`attn_output-N`, `ffn_moe_out-N`, `l_last-N`, `result_norm`, `result_output`).

## Memory plan (one card, 32 GB: the B70 reports 31,404 MiB = 30.7 GiB; B65 the same)

Budget: 30.7 GiB less a 1.5 GiB floor (the VRAM-spill guard) less a 0.5 GiB spare = 28.7 GiB to plan.

| part | GiB | note |
|---|---:|---|
| trunk weights, UD-Q4_K_XL (shard 1) | 23.02 | everything but the engram; the 11.52 GB engram stays on the SSD (page cache) |
| compute arena (chunk 2048) | ~1.2 | half-expansions of the largest matrices, activations, scores |
| GDN states + conv histories (30 layers) | 0.07 | fixed |
| indexer pooled keys, half, 64 B a cell a layer | 0.62 at 1M | 10 layers |
| **KV at 1,048,576 cells**, 10 layers x 2 KB (K + V, 2 heads x 256, half) | **20.0** | does not fit beside the weights |
| the same in q8 (int8 + a half scale a vector) | 10.1 | does not fit |
| the same in q4 | 5.1 | 23.02 + 1.2 + 0.07 + 0.62 + 5.1 = 30.0: over the 28.7 budget |

Full context therefore needs the KV out of VRAM or a smaller quant (IQ4_XS 19.1 GiB + q4 KV fits at 26.2 GiB and costs
quality twice). The chosen form: **the trunk in UD-Q4_K_XL in VRAM and the K / V rows in pinned host memory** (half, 20.0
GiB; `NS_Q4_KV=q8` halves it to 10.1 GiB). QSA reads only the selected 2048 cells + the tail a token (~2 MB a layer, ~20 MB
a token over PCIe), so the host-resident KV costs little at decode; the kernels read the rows in place through the host
allocation's device pointer. Device-resident KV (half) is chosen by the plan whenever it fits (up to ~96K cells on a card
with the arena) - the plan is made from what the device reports, never fixed.
Pinned host: 20.0 GiB KV + the shared staging; MemAvailable on hardac1 is ~55 GiB with the box otherwise idle.

Expected speed (bounds, to be replaced by measurements): a token reads ~2.9 GB of weights (attention / GDN Q8_0 1.7 GB,
experts 0.6 GB, shared 0.13, head 0.42): ~190 tg at 550 GB/s; a first plain engine will land at a fraction of it (launch
bound: no graphs yet), phase 2 closes the gap.

## Plan of the port

1. Model description and loader (this crate), `engine_arch` dispatch, chat template (`<|im_start|>`, effort, `<think>`).
2. Kernels (`kernels/llm/qwen4`): hyper-connection mix / combine, GDN pieces (the shared glm5next / qwen35 kernels for
   conv, L2, scan), the sigmoid-gated norm, QSA indexer (pool, score, top-k), the sparse attention over the selected
   cells, router, expert products, the engram block.
3. Sessions, prompt chunks, decode, checkpoints (the prompt cache), the server path.
4. Parity against llama.cpp layer by layer, greedy text, a long-context needle.
5. Phase 2: profile (launch / memory / compute bound), silo fused MoE and GEMV, graphs, MTP drafts.

## Phase 1 results (B70, hardac1, 2026-12-04)

Reference: llama.cpp (CPU, same GGUF), dumps from `reference/qwen4/q4-dump.sh`, compared with `nextsycl llm check`.

| check | result |
|---|---|
| tokenizer / chat template | token ids equal the reference on both prompts (pre-tokenizer `qwen4` uses the qwen35 split) |
| short prompt (35 tokens), per-layer hidden state cosine | 0.9999 (layer 0) .. ~0.994 (layer 38); result_norm 0.958, logits 0.964 |
| short prompt next token | 760 "The" = reference, top-1 logit 32.290 = 32.290 |
| greedy text, 8 tokens | 760 6511 314 9338 369 11751 13 248046 = the reference's whole answer |
| decode path (last token alone after the rest) | logits cosine 0.988 against the whole-prompt pass |
| long prompt (3,638 tokens, indexer over >512 pools) | QSA layers 3, 7: 0.9995, 0.9987; drift to ~0.97 at layer 38; next token "Here" 25.50 vs reference "..." 24.44: the reference's token is our second, a near tie |
| needle at 50,116 tokens | found (`cobalt-heron-4471`) |
| needle at 203,867 tokens, context allocated 1,048,576 | found |

(The first table above is the first worker's; the follow-up below supersedes its open points.)

### Parity, round 2: a float32 reference (2026-12-04)

**Two references.** llama.cpp on the UD-Q4_K_XL file quantizes its activations (Q8_0 / Q8_K blocks for the quantized
matrices, bfloat16 for the BF16 indexer projections), so it is itself a noisy reference. A second one: the same weights
expanded to float32 by `llama-quantize --allow-requantize --token-embedding-type iq4_nl <shard 1> out.gguf F32` (the
embedding and engram tables kept as stored; the indexer projections stay BF16 - llama-quantize leaves them), run the same way
(`NS_Q4_REF_MODEL=<that file> reference/qwen4/q4-dump.sh`). The engine was checked against both, in its default path and
in `NS_Q4_EXACT=1` (every product in float32: the weights expanded to float32, float32 activations). `reference/qwen4/
cmp-dumps.py` compares two dumps; `route-ties.py` compares the router's choices.

| comparison (short prompt, 35 tokens) | layer 0 | layer 20 | layer 38 | logits |
|---|---|---|---|---|
| llama.cpp Q4 against llama.cpp F32 (the reference's own noise) | 0.99991 (hc_mixed rel 1.35e-2) | 0.9926 | 0.9871 | 0.956 |
| engine default against llama.cpp F32 | 1.000000 | 0.9981 | 0.9956 | 0.9906 |
| engine `NS_Q4_EXACT=1` against llama.cpp F32 | 1.000000 | 1.000000 | 1.000000 | 1.000000 (rel 4.7e-5) |

(hc_mixed-N cosines.) The exact path equals the float32 reference at every tap of every layer on the short prompt: the
engine's math is the reference's. The default path's drift is its half-precision prompt products (activations and expanded
weights as half), smaller than the Q4 reference's own (its 8-bit activations); the engine against llama.cpp Q4 therefore
shows the reference's noise (0.96 logits), not the engine's.

**Long prompt (3,638 tokens: a 2,048-row pass, then 1,590 rows compared).** The first difference in the exact path was the
indexer: llama.cpp's BF16 indexer product rounds its input to bfloat16 and its index cache holds the raw keys as half, so
its pool scores differ from float32 ones by ~1e-3 and near-tied pools are picked differently (QSA layer 3 onward). The
engine now rounds the same way (`NS_Q4_IDX_ROUND`, default on: indexer_k_raw-3 rel 1.2e-3 -> 1.2e-4). What remains is
**routing ties**: with exact products the first layer that differs is 6, where ONE row of 1,590 picks a different 8th expert
- the reference's own margin between its 8th and 9th logit there is 4.6e-5 - and the difference spreads (layer 10: 6 rows,
20: 261, 35: 739 rows, each at a reference margin of 1e-6 .. 1e-1; `route-ties.py`).

| long prompt | l_last-10 | l_last-20 | l_last-30 | l_last-38 | logits | next token |
|---|---|---|---|---|---|---|
| llama.cpp Q4 against F32 | | | | | 0.968 | 6458 "•" against F32's 8160 "Here" (F32's margin 2.03) |
| engine exact against F32 | 0.999996 | 0.99917 | 0.99642 | 0.99565 | 0.99855 | 8160 "Here" = F32 |
| engine default against F32 | 0.99985 | 0.99695 | 0.99165 | 0.98989 | 0.9885 | 6458 "•" (25.334 vs "Here" 25.316) |
| engine default against llama.cpp Q4 (one 3,638-row pass) | 0.99883 | 0.99029 | 0.98035 | 0.97808 | 0.9757 | 6458 = Q4 |

**Greedy runs, 32 tokens** (`llm generate --ids <prompt> --max 32 --ignore-eos --gen-out`, against the dump's gen.txt):

| run | against | result |
|---|---|---|
| short, default and exact | both references | the whole answer (8 tokens to `<|im_end|>`) equal |
| long, exact | llama.cpp F32 (ub 2048) | **32 of 32 equal** |
| long, default | llama.cpp Q4 (ub 2048) | 31 of 32 equal: token 6 differs (ours 15787, the reference 15135) where the reference's own top-1 / top-2 gap is 0.34; every token after it equal again |

So the default path follows llama.cpp on this file (its quantized-activation numerics pick the same "•"), and the exact path
follows the float32 model; the two references themselves part at the first token. The ~0.98 cosines of the default path in
the coda are half-precision noise multiplied by routing ties, the same size as the Q4 reference's distance from F32.

**Last-layer taps (proved).** llama.cpp prunes its last layer to the rows it returns logits for (`inp_out_ids`) right after
the attention: its index has `hc_mixed-39#2`, `ffn_moe_out-39`, `ffn_out-39`, `l_last-39` as ONE row ([2048, 1] / [2048, 4,
1]) while `hc_mixed-39` and `attn_output-39` have all 35. The check compared that row with our first: cosine ~0. It now takes
our last row for a reference tensor with fewer rows than the pass (cli `check`): ffn_moe_out-39 0.96 / l_last-39 0.96
against Q4, in line with hc_mixed-39 and the logits.

**attn_output in DeltaNet layers (re-run).** llama.cpp's `attn_output-N` of a DeltaNet layer is the delta rule's raw output
[128, 32 heads, T]; the tap is now that (it was the block output): 0.9998-0.99997 in the early layers against Q4, 1.000000
exact against F32. (llama.cpp's `Kcur` tap is its last write, the raw K projection; ours is too, `Kcur_roped` the rotated one.)

The decode path (one row: Q8_1 activations into the shared mmvq products, as llama.cpp's) against the prompt path: logits
cosine 0.97-0.99 on the short prompt, 1.0000000 with `NS_Q4_EXACT=1` - the same activation-rounding sensitivity.

### Directives (B65, `nextsycl llm serve` on a private port in the build copy, 2026-12-04)

- `/v1/chat/completions` plain and streamed (`reasoning_content` deltas, then `content`), `/internal_api/chat`, `/v1/models`,
  `/health` answer; the control routes on the server's socket.
- Thinking toggle: `reasoning_effort: low` renders `<think></think>` (answer only, empty `reasoning_content`); `high`
  thinks first. The template (`nextsycl_tok::qwen4_chat`) was read against the file's `tokenizer.chat_template`: system turn
  `Reasoning effort is set to <off|low|high|xhigh>.` (+ tools and the call format), turns as they come, assistant turns
  `<think>R</think>C` + calls, tool turns, then `<|im_start|>assistant\n<think>` (closed for effort off); default high.
- Prompt cache (Directive 1, `<|im_start|>user` in USER_TURNS): a conversation's second turn after two other conversations
  reused 624 of 649 tokens from a checkpoint, a new conversation with the same system prompt 604 of 618 (the checkpoint at
  its user-turn marker); a turn right after its first reused 34 of 53 from the live session.
- Run statistics: every request is in the server's request log (`/internal_api/server/requests`: api, model,
  prompt_tokens, reused, generated, read_seconds, generate_seconds, tok_s, finish), which the front door's recorder reads into
  statistics.db (`glue/serve/src/home/stats.rs`, engine-independent). A private front door was not started (it would
  manage the cards), so the db write itself was not exercised for this model.
- `cli/nextsycl/tests/architecture.rs` passes (the qwen4 kind is in its engine list: the template's user-turn markers,
  options, environment).

## Speed (B70, one card, UD-Q4_K_XL, plain engine, no graphs / no silo)

| context | pp | tg | notes |
|---|---|---|---|
| 35-token prompt | 197.6 tok/s (tiny) | 40.9 tg (12 tokens, includes warm-up) | |
| 50,116 | 702 pp | ~21 tg (10 tokens) | KV 0.96 GiB |
| 203,867 (ctx 1,048,576) | 339 pp (600.9 s) | ~15 tg (10 tokens) | KV 20 GiB pinned host |

VRAM at the full 1,048,576 context: 23.96 GiB committed of 31.9 GiB (about 7.9 GiB free); host pinned 20 GiB, MemAvailable
stayed above 17 GiB.

### Phase 1 speed rows at the full context (B65, 2026-12-04)

`llm generate --prompt-file <needle-128k.txt cut to size> --ctx 1048576 --max 128 --ignore-eos --effort low` (speed.sh in the
work dir): every row with a 1,048,576-cell session, so the K / V rows are in pinned host memory even for the short prompts.
pp = prompt tokens/s, tg = generation tokens/s (128 generated).

| prompt | pp | tg | VRAM free after (driver) | MemAvailable |
|---|---|---|---|---|
| 1,949 | 564.2 | 17.59 | 7.38 GiB | 35.8 GiB |
| 7,929 | 396.9 | 17.30 | 7.38 GiB | 35.8 GiB |
| 32,091 | 358.8 | 16.91 | 7.38 GiB | 33.7 GiB |
| 203,867 | 277.0 (736.1 s) | 14.44 | 7.38 GiB | 35.4 GiB |

(Re-run with the box's CPUs otherwise idle, NS_SILO=0 on the phase-2 build = phase 1's kernels and cache: the first run's
1,949-token row, 382.6, overlapped a cargo test run; its other rows agreed within 1%.) The same 1,949-token prompt with a
session of its own size (K / V in VRAM): pp 693, tg 18.2 - the host-resident cache costs the prompt passes 20-40% (their
attention reads every selected cell over PCIe), little at decode. The B70 rows were not
run in this round (GPU 0 had production work; the first worker's B70 rows are the table above).

**Profile (B65, `NS_Q4_PROFILE=1`, 1,949-token prompt + 64 tokens, K / V in VRAM; each part synced, so slower than real):**
a prompt pass 2.8 s, of it QSA 63% (1.77 s: the attention over ~2 K selected cells a row, scalar float32 in the engine's
own kernel), routed experts + router 23%, DeltaNet 10%, hyper-connection mixes 4%. A decode step (the 64 tokens' share):
QSA ~26 ms (the plain kernel runs a work-group a key head: 2 work-groups for a decode row), routed experts ~5 ms, router +
the ids' read-back ~11 ms (40 host syncs a token), DeltaNet ~5 ms, mixes ~3 ms. Unprofiled a decode step is ~55-57 ms:
far above the ~6 ms its ~2.9 GB of weights take at the card's bandwidth, so launch- and latency-bound (about 3,200 launches
and 40 host syncs a token) with one slow kernel (QSA).

### Memory and admission

- VRAM: 24.5 GiB used with a 1M session (7.4 free of 31.9 on the B65); the card's `vram_gib` 25.5 covers the 32K second
  session's K / V in VRAM. The engine plans from what the device reports and keeps `NS_Q4_SPARE_GIB` (1.9) free.
- Host: the 1M session's K / V are 20 GiB of pinned host memory (MemAvailable fell ~20 GiB); card `ram_gib` 22. The card's
  `ctx` is now `1048576,32768`: with a single value every one of the server's `--parallel` 2 sessions was that long, i.e.
  40 GiB pinned.
- What protects host memory: the front door's host-memory rule (`glue/serve/src/home/life.rs` `ram_room` / `wait_ram`): a
  model whose entry or card states `ram_gib` loads only when MemAvailable less the warm caches the loaded models declare
  (`ram_cache_gib`) leaves its `ram_gib` + 4 GiB (RAM_MARGIN_MB); idle holders are evicted for it, else it waits or answers
  no_room. Ling (`ram_gib: 46`) and this model (22) both state theirs, so whichever comes second waits for or evicts the
  other: 44 + 20 GiB of pinned memory cannot be committed together through the door. The engine itself also refuses a
  host-resident session that would leave less than 8 GiB of MemAvailable (`engine.rs` `session`).
- What is missing: the door's margin (4 GiB) is below the box's 8 GiB floor; the rule is checked at load only (the
  sessions are made at the server's start, so in practice at load); models without `ram_gib`, CPU-side jobs and test runs
  outside the door are not counted; MemAvailable includes page cache that the engram table (11.5 GB, declared as
  `ram_cache_gib`) and other models' files re-fill.

## Phase 2: the silo (2026-12-04)

`kernels/llm/qwen4/silo` (`dist/silo/libnextsycl-qwen4.so`, `q4s.h`; each op behind its `_supported` check; NS_SILO=0 runs
the engine's own kernels as in phase 1). Method per docs/strategy.md: profile first (`NS_Q4_PROFILE`, phase 1 above), then
the parts that dominate, one at a time, the default exact.

| change | what | why (the profile) |
|---|---|---|
| split decode attention (`attn.cpp`, `NS_Q4_SATTN_PART`, default 64) | the engine's QSA kernel copied, a row's ~2 K selected cells cut into parts of 64, a work-group a (row, key head, part), the parts' softmax states merged by a second launch | the plain kernel runs a work-group a (row, key head): 2 work-groups for a decode row, ~26 ms of a ~55 ms step |
| decode experts on the card's ids (`moe.cpp`, `NS_Q4_SILO_EXPERTS`) | the shared decode products (generic K-quant rows, wide Q6_K) copied with the expert's matrix found from the router's ids in device memory: 3 launches a layer instead of 24, no read-back of the ids | 40 host syncs a token (one a layer) |
| two-tier K / V (`attn.cpp` `sattn_tiered`, the split kernel too; `NS_Q4_KV_TIERS`, `NS_Q4_KV_RESERVE_GIB`) | a host-resident (1M) session keeps its first cells in VRAM - as many as fit beside the states, the 1.9 GiB spare and a 1 GiB reserve for a second session (B65: 238,436 cells) - and only the rest in pinned host memory; K / V stores, copies and checkpoints go tier by tier | at a 1M context every prompt pass read its selected cells over PCIe: at 7,929 tokens pp 397 against ~490 with the cache in VRAM |

**Exactness.** Greedy ids of the long prompt (3,638 tokens, 32 generated, B65) with the silo, with the two tiers forced
across the prompt (`NS_Q4_KV=host NS_Q4_KV_DEV_CELLS=2048`), without the decode experts, without the split, without the
silo: all five **identical** to phase 1's (and to llama.cpp Q4's but its one 0.34-gap token). The decode experts are bit for
bit the shared products (same lanes, same order); the tiered prompt kernel is the plain kernel's arithmetic; `llm check`
against the F32 reference with the tiers at 2,048 cells gives phase 1's default numbers to the last digit (l_last-38
0.989888, logits 0.988542). The split only reorders the softmax's sums (short-prompt decode-vs-prompt cosine unchanged at
0.9697233).

| B65, long prompt (3,638), 32 generated | tg |
|---|---|
| NS_SILO=0 (phase 1) | 18.78 |
| silo, split off | 19.57 |
| silo, experts off | 31.12 |
| silo (split + experts) | 32.86 |

**Speed at the full context, before / after (B65, 1,048,576-cell session, 128 generated, the box's CPUs otherwise idle;
before = NS_SILO=0 on the same build; pp = prompt tokens/s, tg = generation tokens/s):**

| prompt | pp before | pp after | tg before | tg after |
|---|---|---|---|---|
| 1,949 | 564.2 | 710.2 | 17.59 | 32.32 (1.84x) |
| 7,929 | 396.9 | 489.0 | 17.30 | 32.26 (1.86x) |
| 32,091 | 358.8 | 435.4 | 16.91 | 31.20 (1.85x) |
| 203,867 | 277.0 (736.1 s) | 318.8 (639.5 s) | 14.44 | 25.84 (1.79x) |

After: the session's first 238,436 cells' K / V in VRAM (all four prompts fit in that tier; past ~238K tokens the far cells
are read from the host tier, not measured here), 810,140 in pinned host memory (15.5 GiB). VRAM free at the full context: **2.83 GiB** of 31.9 (was
7.38: the tier takes what is left beside the 1.9 GiB spare and the 1 GiB reserve; the server's 32K second session fits in
the reserve, leaving ~2.1 GiB); MemAvailable 40.3 GiB (was 35.4). The B70 was not measured in this round.

**What was left after phase 2 (all four done in round 3, below):**

- The prompt's QSA attention is still the engine's scalar float32 scheme (a work-group a row and key head, ~60% of a
  prompt pass): an XMX kernel over the selected cells (rows of a chunk share most of their pools) is the next prompt win.
- Command graphs: a decode step still makes ~3,000 launches and reads its embedding row and engram rows on the host; the
  shared rotary / cache-store kernels take the position by value, so a recorded step needs silo copies that read it from
  device memory, and the engram gather a device-side path. Not started.
- The MTP drafter (blk.40.nextn): needs verify passes, i.e. DeltaNet states kept inside a pass for rollback (the engine
  refuses a rollback inside a pass today). Not started.
- Q6_K / grouped prompt MoE with per-expert pointers: the prompt's experts still loop over the 256 experts with a
  dequantize + half GEMM each (18% of a prompt pass); the decode side is done (above).

## Round 3: prompt kernels on XMX, the router, graphs, the MTP drafter (2026-12-04)

Build copy `/var/mnt/4TBSSD/nscopy-q4r3` (round 3's own; the phase-2 copy was busy with the coordinator's B70 run), work
dir `q4moe-work` (`r3test.sh`: greedy ids per switch set; `chk3.sh`: `llm check`; `prof3.sh`: profiles; `speed3.sh` /
`speedall.sh`: the 1M-session rows). Every change is in the silo (`kernels/llm/qwen4/silo`) or the engine, each behind its
switch.

| change | file | switch | what | numerics |
|---|---|---|---|---|
| prompt attention on XMX | `xattn.cpp` | `NS_Q4_XATTN` (`NS_Q4_XATTN_CH` 16/32/64) | the QSA attention of prompt rows (> 8) on joint_matrix: a work-group a (row, key head), its 8 query heads the DPAS rows, the row's selected cells streamed through local memory 32 at a time (K and V packed as XMX's B operand, from either tier), Q and P as hi + lo halves (so the scores and the weighted sum are the float ones to rounding), the online softmax between; after the qwen35 silo's flash attention | changes the sums' order (the attention taps equal F32 to ~1e-4 as before: `Qcur`/`attn_gated`/`attn_output` cosines 1.000000) |
| grouped prompt experts | `pmoe.cpp` | `NS_Q4_GMOE` | a prompt pass's (token, expert) rows sorted by expert into tiles of 64, one launch a projection (gate, up, down) over every tile: a work-group a (tile, 64 output columns) decodes its rows' Q4_K / Q5_K / Q6_K blocks into local memory a step of 128 inputs and multiplies on XMX (the Nemotron silo's `moe_gemm`, its decoders replaced; a weight is exactly `ns_dequant_f16`'s value), the down rows written back to (token, rank) order and summed by `moe_combine` | half activations for every expert (the per-expert path ran experts of <= 8 rows through Q8_1 `mmvq`): more accurate, another sum order |
| the router | `gdec.cpp` `ns_q4s_route` | `NS_Q4_SILO_ROUTE` | the softmax top 8 of 256 a sub-group a row; the engine's kernel ran a row in ONE work-item (8 serial scans of 256 logits: ~0.25 ms a decode layer, ~10 ms of a 31 ms step - found by the profile, not in the plan) | bit for bit the engine's (same picks, ties to the lower index, weights summed in pick order) |
| decode graphs | `gdec.cpp`, `attn.cpp` `_pos` kernels; engine `pass_graphed` | `NS_Q4_GRAPHS` (`--opt-graphs`) | a decode pass past 2,048 tokens recorded once as a SYCL graph a (session, 4,096 positions) and replayed: the cache store (tier chosen on the card), the indexer's pool / ring / scores and the split attention read the position from device memory (silo copies of the by-value kernels), the rotary is qwen35's `_pos` kernel with every section at the row's position (the plain rotary's numbers), the scores cover the pools rounded up to 1,024 (past the row's: -inf, so the top-k - ascending positions - is the same); the embedding and engram rows are gathered on the host and copied into fixed buffers before the replay (no device gather needed) | bit for bit the eager pass |
| the MTP drafter | engine (`mtp_rows`, `mtp_follow`, `mtp_draft`, `mtp_rollback`), `gdec.cpp` `ns_q4s_cat_streams`, `moe.cpp` (a row's experts on its own column) | `NS_Q4_MTP` (`--opt-mtp`; default off) | blk.40 loaded (a QSA layer + MoE with its hyper-connections, `nextn.eh_proj` / `enorm` / `hnorm` / its head mixer; llama.cpp's `graph_mtp`); its cache is an 11th QSA cache of the session, filled after every main pass with rows (token q, the main streams at q - 1); a step past 2,048 tokens drafts one token (greedy), runs [x, draft] as one verify pass with the DeltaNet states and convolution histories snapshotted after the first row (`ns_kda_scan` / `ns_conv_silu`'s snap) and the engram history's shifted-out row kept; the model's own token (sampled as without drafts) keeps the draft's row when equal, else the pass rolls back to its first row | none: a verify row equals a one-row pass bit for bit (Q8_1 `mmvq` columns are independent; the silo's decode experts now take up to 8 rows, each row's experts on its column; the split attention, F32 products a row at a time, the scan's rows); drafting waits for 512 complete pools (2,048 tokens) so a verify row's top-k size is the one-row pass's |
| host uploads | engine | - | the embedding / engram / expert-list uploads inside a pass by `write_async` (the engram write at layer 1 synced mid-pass) | none |

**Correctness (B65, greedy ids, 32 generated, `r3test.sh`).**

| run | long prompt (3,638) | short (35) |
|---|---|---|
| round 3 defaults (XMX attention + grouped experts + silo router + graphs) | **32 of 32 = the exact path's** (`NS_Q4_EXACT=1`, = llama.cpp on the F32-expanded file); its first token is F32's 8160 "Here" where phase 2 (and llama.cpp Q4) took 6458 "•" at a 0.018 logit gap | the answer (8 tokens to `<|im_end|>`) equal; after the end-of-turn the ignored-EOS tail differs (noise) |
| switches off (`NS_Q4_GMOE=0 NS_Q4_XATTN=0 NS_Q4_GRAPHS=0`), silo router on | **identical to phase 2's ids** (the router and the async uploads change nothing) | identical to phase 2 |
| graphs off | identical to the defaults | identical |
| `NS_Q4_MTP=1` | **identical to the defaults** (15 of 16 drafts accepted on this text) | identical (no drafts below 2,048 tokens) |
| one of XMX attention / grouped experts alone | each flips near-tied tokens on its own (XMX alone: phase 2's first 12 tokens; grouped alone: F32's first 3); together they follow F32 | - |

`llm check` (`chk3.sh`): short prompt against F32 - logits cosine 0.9926 (phase-2 paths 0.9906), the decode line
0.9807 (0.9697); the grouped experts alone 0.99931 (the per-expert path's few-row Q8_1 activations were its main error),
XMX attention chunk 64 0.99998, chunk 32 0.9926 - the attention taps equal F32 to 1e-4 in every variant (`chk4.sh`), the
logits' spread is routing ties multiplied (phase 2's analysis). Long prompt against llama.cpp Q4 (one 3,638-row pass):
l_last-38 0.9769 (phase-2 paths 0.9775), logits 0.9701 (0.9697) - unchanged within the reference's own noise. (The long
F32 dump was not on the box any more.) The `old` / `nographs` / `mtp` id equalities are the exactness claims of the router,
the graphs and the drafter.

**Profile (B65, 8K prompt, 128 tokens; `prof3.sh`).** A prompt pass's QSA went 13.6 s -> 3.1 s (synced parts, 4 chunks +
the decode share); its routed experts 1.82 -> 1.44 s for 4 chunks (the XMX tiles: gather 0.56 ms, gate 2.2, up 2.5, down 3.6
ms a layer at 1,590 rows; the tile loop over all the columns in one work-group was 25% slower). Decode: host queueing 10.2 ms
of a 33 ms step before the router fix, 4.4 of 21 ms after - GPU-bound, not launch-bound, which is why the graphs pay only
3-6% (31.8 vs 29.9 tg before the router fix, 49.6 vs 46.9 after). The router's one-work-item rows were the largest decode
cost; replacing oneMKL's one-row F32 GEMM (router, indexer, engram) by a silo GEMV was tried first and gained nothing (33.3
vs 33.4 tg) while changing the router's sums: dropped.

**Speed at the full context, before / after (B65, GPU 1, 1,048,576-cell session, 128 generated, `speed3.sh`; before =
phase 2's table above; pp = prompt tokens/s, tg = generation tokens/s):**

| prompt | pp before | pp after | tg before | tg after | with `NS_Q4_MTP=1`: pp | tg | drafts accepted |
|---|---|---|---|---|---|---|---|
| 1,949 | 710.2 | 1143.4 (1.61x) | 32.32 | 45.46 (1.41x) | 1347.1 | 46.08 | 10 of 15 (drafts start at 2,048) |
| 7,929 | 489.0 | 1310.3 (2.68x) | 32.26 | 47.54 (1.47x) | 1262.6 | 58.70 (1.82x) | 57 of 70 |
| 32,091 | 435.4 | 1150.3 (2.64x) | 31.20 | 48.14 (1.54x) | 1108.2 | 57.59 (1.85x) | 58 of 69 |
| 203,867 | 318.8 (639.5 s) | 601.1 (339.2 s, 1.89x) | 25.84 | 42.28 (1.64x) | 548.7 (371.6 s) | 42.90 | 57 of 70 |

VRAM free after each row 2.82 GiB (the tier absorbs what is left); MemAvailable 38-40 GiB (34-38 with MTP: its cache is a
tenth more K / V, 22 GiB at 1M; the VRAM tier 184,216 cells with MTP's 0.6 GiB of weights, 238,380 without). With MTP the
prompt pays its drafter layer (4% at 8-32K, 9% at 200K: one more QSA layer over the long context) and the 200K row gains
nothing at decode: a verify pass's indexer scores and top-k scale with its rows and with the context, and dominate there.
A first MTP build copied the drafter's input streams a row at a time (2,048 copies a prompt pass: 2K pp 470); two copies now.

**The B70 (GPU 0, 2026-12-05, `b70all.sh` in one lock; before = round 3's switches off - `NS_Q4_GMOE=0 NS_Q4_XATTN=0
NS_Q4_GRAPHS=0 NS_Q4_SILO_ROUTE=0`, the phase-2 paths; same 1M-cell session and prompts):**

| prompt | pp before | pp after | tg before | tg after | with `NS_Q4_MTP=1`: pp | tg | drafts accepted |
|---|---|---|---|---|---|---|---|
| 1,949 | 1078.1 | 2286.1 (2.12x) | 40.70 | 63.50 (1.56x) | 2291.4 | 64.96 | 12 of 14 |
| 7,929 | 834.0 | 2285.9 (2.74x) | 40.43 | 64.61 (1.60x) | 2195.4 | 85.56 (2.12x) | 61 of 67 |
| 32,091 | 759.3 | 2044.2 (2.69x) | 39.54 | 63.30 (1.60x) | 1923.7 | 80.55 (2.04x) | 60 of 68 |
| 203,867 | 568.5 (358.6 s) | 1076.3 (189.4 s, 1.89x) | 34.70 | 60.45 (1.74x) | 959.8 (212.4 s) | 59.34 | 55 of 73 |

B70 greedy ids (long prompt, 32): the defaults and `NS_Q4_MTP=1` give the exact path's 32 tokens, as on the B65; the
switches-off run gives the phase-2 build's own B70 ids (checked against `nscopy-q4moe`'s dist on the B70: 8160 369 264
11782 ... - the B70's phase-2 ids differ from the B65's at a near tie, card-dependent library kernels).

**What is left after round 3 (measured, not done):**

- Decode is GPU-bound at ~21 ms a step (B65, 8K) against ~6 ms of weight reads: by part (synced) QSA ~5.7 ms (10 layers:
  the naive indexer score kernel - a work-item a (row, pool) looping 128 x 4 - and the 1,024-item radix top-k a row grow
  with the context: tg 48 at 32K, 42 at 200K), DeltaNet ~4.7, the routed experts ~3.8, the hyper-connection mixes ~3.2
  (80 a token), the shared expert ~1.6. Fusing the small kernels (mixes, norms, gates) and an XMX / sub-group indexer score
  are the next decode wins; graphs only remove host queueing (3-6%).
- The prompt's indexer scores (`ns_q4_idx_score`, the same naive kernel at 2,048 rows) and top-k are what is left of the
  long-context prompt cost (pp 1,150 at 32K, 601 at 200K against 1,310 at 8K).
- The grouped prompt experts run at ~10 TFLOPS (their per-tile weight decoding and the A tiles read from memory); expanding
  each expert once into a shared half buffer and one grouped half GEMM over it may beat them.
- MTP: verify passes run eager (no graph: a two-row graph would need the snapshot buffers in the recording - they are fixed
  a session, so it is possible), one draft a step; at 200K a verify pass's indexer work cancels the gain.
