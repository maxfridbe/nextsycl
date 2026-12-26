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

## Round 4: the indexer, decode fusion (2026-12-05)

Build copies `/var/mnt/4TBSSD/nscopy-q4r4` (the measured build) and `nscopy-q4moe` (main's references, then the
experiments and the final build), work dir `q4moe-work` (`prof4.sh` profiles, `r4test.sh` greedy ids per switch set,
`chk4.sh` `llm check`, `ab4.sh` 8K decode A/B, `speed4all.sh` / `after64.sh` the 1M-session rows, `rbtest.sh` /
`rbspeed.sh` the row-blocked attention, `selstats.sh` the selection overlap). All of it in the silo
(`kernels/llm/qwen4/silo/idx.cpp`, `fuse.cpp`, `moe.cpp`, `xattn.cpp`) and the engine, each behind its switch.

**Profile first (B70, `NS_Q4_PROFILE=1`, synced parts; the QSA layer now split into its own parts).** A 32K prompt
(1M session): 15.9 s timed, QSA 7.26 s of it, and of that the indexer's pool scores 2.36 s (15% of the pass) against a
top-k of 0.12 s - the score kernel (a work-item a (row, pool), the row's 512 query floats read from global memory for
every product) at a small fraction of the card's float rate, and its work grows with the square of the context (5e12
products a QSA layer at 200K: most of the 200K prompt's 190 s). Decode (8K, 128 tokens, the prompt-only profile
subtracted): QSA 3.8 ms a token (its split attention ~1.8, the indexer scores ~0.7, q / k / v 0.45), DeltaNet 3.0, the
hyper-connection mixes 2.2 (82 a token, ~6 MB of weights in all), the routed experts 2.3, the residual updates 1.5, the
router 0.9, the shared expert 0.9, the head 0.75 - ~2,300 launches a token, most of them small.

| change | file | switch | what | numerics |
|---|---|---|---|---|
| blocked indexer scores (prompt) | `idx.cpp` `ns_q4s_idx_score_tiled` | `NS_Q4_IDX_TILED` | a work-group a tile of 64 rows x 64 pools, the tile's queries and keys staged in local memory 32 inputs at a time, a work-item 4 rows x 4 pools x the 4 heads in registers | **bit for bit** the engine's: each (row, pool, head) sum is still one work-item's, over the inputs in order, the same statement (`NS_Q4_IDX_VERIFY=1` compared every score of the long prompt: 0 differ) |
| indexer scores of a decode / verify pass | `idx.cpp` `ns_q4s_idx_score_dec` | `NS_Q4_IDX_TILED` | a work-item a pool for all (<= 8) rows, the rows' queries in local memory, the key read once; the position by value or from the card (graphs) | bit for bit (verified the same way) |
| top-k | `idx.cpp` `ns_q4s_topk` | `NS_Q4_TOPK` | three digits of 11 / 11 / 10 bits instead of four of 8, each digit's bin found by a work-group scan (one work-item walked 256 bins), the first digit's keys copied to local memory for the last two | the shared `ns_topk`'s selection exactly (the K-th key is the same however found; `NS_Q4_TOPK_VERIFY=1`: 0 ids differ in 1,300 launches) |
| fused decode | `fuse.cpp`, `moe.cpp` | `NS_Q4_FUSE` | passes of <= 8 rows (decode, MTP verify): DeltaNet's qkv / z / beta / alpha, QSA's q / k / v, the shared expert's gate / up each one launch over one quantized input (the shared wide Q8_0 kernel copied, its rows found in one of up to 4 matrices); every activation quantized to Q8_1 in the kernel that makes it (hc_lo, hc_mix, SwiGLU, DeltaNet's gated norm, the QSA output gate); the residual update with the next mixer's stream norm and its blocks; the FFN's tail (moe_combine, shared_add, add) one launch; DeltaNet's q / k expansion and L2 norms one launch; the gate and up experts one launch | **bit for bit**: the same statements, the same work-group shapes for every reduction (the 256-item hc_norm, the 128-item L2, the 32-lane Q8_1 blocks); ~2,300 -> ~1,300 launches a token |
| row-blocked prompt attention | `xattn.cpp` `ns_q4s_sattn_xmx_rb` | `NS_Q4_XATTN_RB` (on since 2026-12-05, the user's call) | a work-group a block of 4 consecutive rows of a key head over the union of their pools (32K: 963 distinct pools for 4 rows' 4 x 512, `NS_Q4_SEL_STATS`), each cell's K / V read once for the 4 rows, a cell a row did not pick masked; the union built in local memory (two rounds of a merge by binary search, equal pools folded into one entry with a bit a row) | the one-row kernel's result to float rounding (the online softmax's chunks are the union's): the long prompt's greedy ids part at token 12 (B65) - off by default |
| split decode attention parts | engine | `NS_Q4_SATTN_PART` | measured per card: the B70 fastest at 64; the B65 ~5% faster at 128 | 128 reorders the parts' merge: the B65's long prompt differs from token 12 (a near tie) - 64 stays the default on both |

**Exactness.** Greedy ids, 32 generated (`r4test.sh`), the final build on each card: the defaults and `NS_Q4_MTP=1` give
main's ids on the long prompt (3,638 tokens: the exact path's 32, on both cards) and on the short one (the answer, then
each card's own ignored-EOS tail: B70 `95826 97561 ...`, B65 `95826 29292 ...`, as main's), with the plain kernels
(`NS_Q4_FUSE=0 NS_Q4_IDX_TILED=0 NS_Q4_TOPK=0`) the same; `NS_Q4_IDX_VERIFY=1 NS_Q4_TOPK_VERIFY=1` compared every blocked
score and every selection of both prompts against the plain kernels (B70 and B65: 0 differ, 1,300 launches each).
`llm check` (`chk4.sh`), round 4 on and off give the same numbers to the last digit: B70 long prompt against llama.cpp
Q4 l_last-38 0.977194, logits 0.973120, the decode line 0.9977887; short against F32 logits 0.999975, decode 0.9869103;
B65 long l_last-38 0.976862, logits 0.970078; short logits 0.992631, decode 0.9807252. (The row-blocked attention,
`NS_Q4_XATTN_RB=1`, B65: long l_last-38 0.977196, logits 0.971983 - as close to the reference - but its greedy ids part
from main's at token 12, 3480 for 87819; `NS_Q4_SATTN_PART=128` parts there too, the same token: a near tie of the B65's
decode at that step.)

**Speed at the full context, B70 (GPU 0, `speed4all.sh` in one lock, 1,048,576-cell session, 128 generated; before =
round 4's switches off - `NS_Q4_FUSE=0 NS_Q4_IDX_TILED=0 NS_Q4_TOPK=0`, i.e. main's paths, on the same build; pp =
prompt tokens/s, tg = generation tokens/s):**

| prompt | pp before | pp after | tg before | tg after | with `NS_Q4_MTP=1`: pp | tg | drafts accepted |
|---|---|---|---|---|---|---|---|
| 1,949 | 2403.7 * | 2424.5 * | 65.11 * | 75.24 * (1.16x) | 2313.0 * | 75.77 * | 12 of 14 |
| 7,929 | 2240.6 | 2383.9 | 64.08 | 71.43 (1.11x) | 2254.3 | 95.46 | 61 of 67 |
| 32,091 | 2028.1 | 2364.0 (1.17x) | 62.62 | 71.27 (1.14x) | 2252.7 | 92.35 | 60 of 68 |
| 203,867 | 1074.2 (189.8 s) | 2099.5 (97.1 s, 1.95x) | 58.37 | 63.14 (1.08x) | 1814.5 (112.4 s) | 69.81 | 55 of 73 |

\* The 2K row is `warm2k.sh`'s (the file warm, two repetitions within 1%): the first run of a lock window reads the 24 GB
file cold and its prompt comes in low (`speed4all.sh`'s 2K rows: before 2033, after 2351).

Round 3's B70 rows were pp 2286 / 2286 / 2044 / 1076, tg 63.5 / 64.6 / 63.3 / 60.5, with MTP tg 65.0 / 85.6 / 80.6 /
59.3: MTP now pays at 200K too (+11%: a verify pass's indexer scores read the keys once for both rows, and its top-k is
the faster one). VRAM free after each row 2.82 GiB, MemAvailable 38-41 GiB, as round 3 (no memory change).

**Speed at the full context, B65 (GPU 1, `speed4all.sh`'s before, `after64.sh`'s after - the final defaults - in two
lock windows of the same build; the same session and prompts):**

| prompt | pp before | pp after | tg before | tg after | with `NS_Q4_MTP=1`: pp | tg | drafts accepted |
|---|---|---|---|---|---|---|---|
| 1,949 | 1443.4 * | 1461.9 * | 47.82 * | 54.69 * (1.14x) | 1392.8 * | 53.96 * | 10 of 15 |
| 7,929 | 1318.5 | 1416.0 | 48.22 | 53.28 (1.10x) | 1346.7 | 65.51 | 57 of 70 |
| 32,091 | 1163.6 | 1380.4 (1.19x) | 48.25 | 52.26 (1.08x) | 1313.1 | 65.69 | 58 of 69 |
| 203,867 | 604.2 (337.4 s) | 1214.2 (167.9 s, 2.01x) | 43.46 | 47.23 (1.09x) | 1101.8 (185.0 s) | 54.17 | 57 of 70 |

\* `warm2k.sh`, the better of two repetitions (the B65's 2K rows swing: 497-1443 before, 1095-1462 after, the cold
first run of a window 471 / 774). Round 3's B65 rows: pp 1143 / 1310 / 1150 / 601, tg 45.5 / 47.5 / 48.1 / 42.3, with MTP
46.1 / 58.7 / 57.6 / 42.9. With parts of 128 in the decode attention (`NS_Q4_SATTN_PART=128`, an option: see the
exactness note) the B65's after rows are tg 58.1 / 56.0 / 56.4 / 49.5, with MTP 55.3 / 67.7 / 62.9 / 53.8.

**The row-blocked prompt attention, as an option (`NS_Q4_XATTN_RB=1`, `rbspeed.sh`, the same rows; pp):**

| prompt | B70 pp after | B70 with RB | B65 pp after | B65 with RB |
|---|---|---|---|---|
| 1,949 | 2350.5 | 2700.0 (1.15x) | 1452.0 | 1605.3 (1.11x) |
| 7,929 | 2383.9 | 2775.9 (1.16x) | 1430.0 | 1687.1 (1.18x) |
| 32,091 | 2364.0 | 2589.7 (1.10x) | 1383.7 | 1539.2 (1.11x) |
| 203,867 | 2099.5 (97.1 s) | 2215.4 (92.0 s, 1.06x) | 1214.2 (167.9 s) | 1276.3 (159.7 s, 1.05x) |

(At 200K the attention is a smaller share: the rest of a pass's work, the DeltaNet chunks and the experts, and the
indexer scores that still grow with the context. The B65 columns ran with parts of 128 in the decode attention, which does
not touch the prompt.)

**Tried, measured, not kept as defaults:**

- Overlapping 2 or 4 of a sub-group's cells in the split decode attention (their loads, dot products and lane sums at
  once, the softmax updates in order: the same numbers): B70 8K tg 73.9 / 74.0 against 74.1 with one - within noise,
  removed. Parts of 32 or 128 cells on the B70: tg 69-71 against 74 at 64.
- The FFN's tail (the routed experts' weighted sum, the shared expert) inside the residual update + norm kernel: that
  kernel runs a work-group a stream (4 for a decode row), so each redid the tail's sums; two launches were faster.
- The silo top-k: exact, ~25% faster at decode, the same as the shared kernel at prompt time (0.13 s of a 32K pass) -
  kept for decode.

**What is left after round 4 (measured, not done):**

- The prompt's QSA attention is now the largest prompt part (B70 32K: ~4.5 s of a 13.5 s synced pass): every row reads
  its ~2 K cells' K / V (8 GB a layer of a 2,048-row pass). The row-blocked kernel (`NS_Q4_XATTN_RB=1`, 4 rows over their
  pools' union) cuts the reads 2.1x and pays pp +10-18% at 2-32K, +5-6% at 200K, but it changes the softmax's chunks and so the long prompt's
  greedy ids at a near tie; the user made it the default on 2026-12-05 (`NS_Q4_XATTN_RB=0` restores the one-row
  kernel). 8 rows a block would read 3x less (1,341 pools for 8 rows' 4,096).
- The routed prompt experts (25% of a 32K prompt pass, ~20 TFLOPS on the B70): tiles of <= 64 rows of one expert, so the
  weights' decoding is spread over few rows; larger N-blocks (128 columns a work-group) are the next try.
- Decode is ~14 ms a step on the B70 (8K): QSA's split attention ~1.5 ms, DeltaNet ~3 ms (near its weights'
  bandwidth), the mixes ~1.5 ms, the experts ~2 ms. Graphing the MTP verify pass (still eager: ~1,300 launches + host
  queueing a step) is the next MTP step; a device-side argmax for the draft (it reads 1 MB of logits back) is small.
- The B65 decodes ~5% faster with parts of 128 (`NS_Q4_SATTN_PART=128`), but it reorders the merge and flips its long
  check's near tie: an option.

## Round 5: MTP passes as graphs, prompt-expert blocking, 8-row attention blocks (2026-12-06)

Build copies `/var/mnt/4TBSSD/nscopy-q4moe` and `nscopy-q4r4` (variants), work dir `q4moe-work` (`r5build.sh` the silo +
binary in 12 GB containers, `r5test.sh` greedy ids per switch set and binary, `r5a.sh` / `r5b.sh` / `r5b2.sh` / `r5c.sh` /
`r5d.sh` the runs below; `main-dist/` a copy of production's dist - its binary alone in the work dir loads no silo). All
speeds B70 (GPU 0), 1M-cell session, 128 generated, `speed3.sh`'s prompts; pp = prompt tokens/s, tg = generation tokens/s.

| change | file | switch | what | numerics |
|---|---|---|---|---|
| MTP draft + verify passes as graphs | engine (`draft_graphed`, `verify_graphed`, `replay`), `gdec.cpp` `ns_q4s_argmax` | `NS_Q4_MTP_GRAPHS` (on with `NS_Q4_MTP=1` and graphs) | the draft (the drafter's row, its head, the greedy token found on the card: 4 bytes read, not 1 MB of logits) and the two-row verify pass (main layers with the DeltaNet snapshots and the engram row kept, the drafter's row at p0 + 1, the head on both rows) recorded once a (session, 4,096 positions, kind) and replayed; positions [p0, p0 + 1] and their rotary triples read from the card, both rows' embeddings and engram rows written into fixed buffers; the eager draft uses the card's argmax too | **bit for bit**: B70 long + short greedy ids equal eager MTP's and no MTP's (13 of 18 drafts accepted on the long one) |
| prompt experts 128 columns a work-group | `pmoe.cpp` | `NS_Q4_PMOE_NT=128` (default 64) | 8 sub-groups (4 row x 2 column groups) a work-group, a lane decoding one output column: the tile's activations read by half as many work-groups | the same numbers (every output the same sequence of 16-wide products): ids equal |
| 8 rows a block in the row-blocked prompt attention | `xattn.cpp` (`Rb<RB>` templated) | `NS_Q4_XATTN_RB_ROWS=8` (default since 2026-12-06; 4 = old) | 32 sub-groups, the union of 8 rows' pools (three merge rounds; union entries pool << 8 \| 8 row bits), Q staged 4 rows at a time (8 rows' do not fit the words); 93 KB of local memory a work-group | the 4-row kernel's to float rounding; the long prompt's greedy ids part from 4 rows' at token 14 (a near tie, as 4 rows did from 1 at token 12) - the default since 2026-12-06 (user decision) |

**MTP graphs (`r5a.sh`), MTP tg eager -> graphed:** 2K 75.87 -> 75.75 (13 drafts: drafting starts at 2,048), 8K 85.07 ->
87.01 (+2.3%), 32K 88.98 -> 89.97 (+1.1%); pp unchanged (2,774 / 2,632-2,677 / 2,461-2,471). The step is GPU-bound, as round
3 found for decode graphs: what the graphs remove is host queueing. (The MTP tg here is below round 4's 95 at 8K: the
row-blocked attention, now the default, changes the generated text and the drafts accepted - 54 of 74 at 8K against 61 of 67.)

**Prompt experts (`r5b.sh`, `r5b2.sh`, two repetitions, pp):**

| variant | 8K | 32K | experts' part of a 32K pass (profile) |
|---|---|---|---|
| 64 columns (default) | 2,765 / 2,832 | 2,609 / 2,624 | 3.381 s of 12.31 (27.5%) |
| 128 columns (4 x 2 sub-groups) | 2,823 / 2,849 | 2,632 / 2,632 | 3.356 s |
| 128 columns (2 x 4 sub-groups) | 2,683 / 2,709 | 2,510 / 2,508 | - |
| 64, steps of 256 inputs | 2,412 / 2,383 | 2,258 / 2,249 | 5.393 s (the 8 decoded sub-blocks in registers spill) |
| 128, steps of 256 inputs | 2,245 / 2,240 | 2,106 / 2,096 | - |

Larger N-blocks halve the activation re-reads and buy ~1%: the experts are not bound by them. They run at ~19 TFLOPS (6.5e13
products over 3.38 s); each work-group's weight decoding (a lane a column, 4 sub-blocks a step, two barriers) is amortized
over a tile's <= 64 rows, and at 2,048-row chunks an expert averages 64 rows (16,384 pairs / 256), so more rows a tile
needs longer chunks. The 128-column kernel is kept as an option; the 2 x 4 and 256-input variants were removed.

**8 rows a block (`r5c.sh`, two repetitions, pp):** 2K 2,890 / 2,764 -> 2,952 / 2,903 (+2-5%), 8K 2,736 / 2,826 -> 2,969 /
3,030 (+7-8%), 32K 2,590 / 2,629 -> 2,778 / 2,808 (+7%); `llm check` long prompt against llama.cpp Q4: l_last-38 0.976859
-> 0.977802, logits 0.971530 -> 0.973094 (closer). Not the default: the greedy ids differ from main's at a near tie.

**Exactness (greedy ids, 32 generated, `r5test.sh`).** B70: the defaults, `NS_Q4_MTP=1` (graphed), `NS_Q4_MTP=1
NS_Q4_MTP_GRAPHS=0` and `NS_Q4_PMOE_NT=128` all give `8160 369 264 2250 1402 21679 11782 25 271 12 2972 3480 82 5986 369
264 15606 3040 ...` on the long prompt (the row-blocked attention's ids: round 4's B70 table predates that default) and
the same short-prompt ids. B65 (`r5d.sh`, against production main's dist on the same card): main's defaults and `NS_Q4_MTP=1` give `8160 369 264 2250 1402 21679 11782 25 271 12 2972 3480 82 5986 332 369 264 32671 5792 12263 ...` (15 of 16 drafts accepted) and short `... 248044 2 220 96407 6115 ...`; the final build's defaults, MTP graphed, MTP eager and `NS_Q4_PMOE_NT=128` give exactly those, long and short.

**What is left after round 5:**

- MTP: a step is GPU-bound (~20 ms for ~1.7 tokens at 8K); the gains are in the kernels (decode's QSA split attention, DeltaNet,
  the mixes), not the launches. Between the draft and the verify pass the host still embeds the draft and gathers its
  engram rows (the card idles meanwhile): the first row's could be gathered before the draft.
- The prompt experts (~27% of a 32K pass) are bound by the per-tile weight decoding and its barriers, not the activation
  reads: tiles of 128 rows with 4,096-row chunks (the decoding amortized over twice the rows; needs a register plan for 16
  accumulators a sub-group), or decoding into local memory once per expert for all its tiles.
- 8 rows a block: +7% pp, an option until the user decides (it flips the long check's near tie, as 4 rows did).

## Round 6: MTP from the first token, chained drafts, a part-vocabulary drafter head (2026-12-06)

Build copy `/var/mnt/4TBSSD/nscopy-q4moe`, work dir `q4moe-work` (`r6test.sh` greedy ids per switch set - the long prompt,
32 generated, and the short one, 200 generated with the ignored-EOS tail, both against `NS_Q4_MTP=0`; `r6speed.sh` the
1M-session rows with every variant's generated ids compared against the first's; `chk6.sh` `llm check`). All of it in the
engine and the silo (`attn.cpp`, `gdec.cpp`), each behind its switch.

| change | file | switch | what | numerics |
|---|---|---|---|---|
| drafts from the first token | `attn.cpp` (split decode attention), engine `drafting` | `NS_Q4_MTP_FROM` (default 0; 2048 = round 5) | below the indexer's first 512 pools a verify pass's last row has one more complete pool than its first, so the pass's top-k size K was the last row's and the first row read its selection with the tail shifted by 4 items: the parts of 64 then split the cells differently from a one-row pass (another merge order). The split kernel now takes each row's own size, `Kr = min(K, (p0 + t + 1) / 4)`: under 512 pools a row's selection is all its pools in ascending order (the score kernel gives the rest -inf, the top-k lists them last), so its first Kr ids are the one-row pass's and the items, parts and sums are the same. Drafting starts at position 3 (row 0 needs a complete pool: with none a one-row pass runs the plain kernel); below 2,048 tokens the draft / verify passes run eager (their top-k size still grows, a recorded graph holds it fixed) | **bit for bit** a one-row pass at every position (a one-row pass has Kr = K, unchanged; few-row prompt passes in a short context now read what one-row passes read) |
| a few-row pass writes every row's indexer key | engine `qsa_layer` | - | passes of 2-8 rows write the ring row by row (as one-row passes would) instead of the tail pool's cells only | none (the ring is read for the open pool's earlier cells only; the slots end the same) |
| chained drafts | engine (`mtp_draft`, `draft_graphed`, `verify_graphed`, `mtp_rollback`, `step`) | `NS_Q4_MTP_DRAFTS` 1-3 (default 1) | draft i + 1 from draft i and the drafter's own output streams (llama.cpp `graph_mtp`: "the next draft step reads this residual as its h"); one verify pass of k + 1 rows; the DeltaNet states and convolution histories snapshotted after each row but the last (the shared kernels' `[T-1]` snapshots), the engram history kept whole, the main QSA rings kept (a later row's key can take the slot of a kept cell of the open pool); the model's tokens keep the guesses while they agree, then the pass rolls back to the rows kept; the drafter's chain rows are refilled from the main streams by the verify pass. Graphs a (session, 4,096 positions, chain step / row count) | **bit for bit**: the verify rows are one-row passes (B70 + B65: 2 and 3 drafts, graphed and eager, every rollback depth, ids equal) |
| a gate on the chain | `gdec.cpp` `ns_q4s_argmax` (out[1] = the guess's softmax probability), engine | `NS_Q4_MTP_GATE` (default 0) | a chain goes on past a guess only when the drafter gave it at least this probability | none (only which guesses are made) |
| a part-vocabulary drafter head | engine `mtp_rows` | `NS_Q4_MTP_VOCAB=N` (default 0 = the whole head) | the drafter's head on ids below N (the BPE merge ranks, most frequent first) and the 276 control tokens (from the file's token types): two products over the stored Q6_K head, no copy, the argmax over the part, the index mapped back on the host | none (the verify head is whole: only the drafts change) |

**Exactness.** B70 (`r6test.sh`, tags a / b): `NS_Q4_MTP=1` graphed and eager, 2 and 3 drafts (gated and not), the 32K and
64K heads - the long prompt's 32 ids and the short prompt's 200 (answer + ignored-EOS tail, drafted from position 36)
**all equal** `NS_Q4_MTP=0`'s; every `r6speed.sh` row below (chat, Chinese chat, 2K, 8K, 32K, 128-200 generated, every
variant) generated the drafter-off ids. B65 (tag c): `NS_Q4_MTP=0` gives round 5's B65 ids (`8160 369 264 2250 ...`, short
`760 6511 ... 248046`), and round 5's MTP (`NS_Q4_MTP_FROM=2048`), the new MTP graphed and eager, the 32K head, 3 gated
drafts graphed and eager all equal them, long and short. `llm check` (B70, `chk6.sh`): long against llama.cpp Q4
l_last-38 0.977802, logits 0.973094; short against F32 logits 0.999934 - round 5's numbers to the last digit.

**Speed (B70, GPU 0, 1M-cell session, `r6speed.sh` in two lock windows s1 / s2; chat = a 111-token travel question, 200
generated, `--effort low`; zh = the same in Chinese (79 tokens); 2K / 8K / 32K = `speed3.sh`'s prompts, 128 generated; pp
= prompt tokens/s, tg = generation tokens/s; "round 5" = `NS_Q4_MTP_FROM=2048`, today's production behaviour):**

| prompt | pp | tg no drafts | tg round 5 MTP | tg round 6 MTP (default) | drafts accepted (round 6) |
|---|---|---|---|---|---|
| chat (111) | 550-690 | 74.2 / 75.9 | 73.8 (no drafts) | **97.2 / 94.9** (1.28x) | 82 of 117 |
| zh chat (79) | - | 73.9 | - | **98.4** (1.33x) | 87 of 113 |
| 2K (1,949) | 2,720-2,970 | 73.6 | 75.6 (13 of 15: from 2,048) | **93.5** (1.27x) | 58 of 69 |
| 8K (7,929) | 2,840-2,930 | 71.3 / 70.1 | 90.0 | 91.1 / 90.5 | 56 of 72 |
| 32K (32,091) | 2,660-2,750 | 69.6 / 69.5 | 89.5 | 92.8 / 91.1 | 57 of 70 |

(Two numbers: windows s1 / s2. pp does not move: the prompt passes are unchanged; at 8K / 32K round 6's default is round 5's
path - the same drafts accepted.)

**Variants (tg, same windows; ids all equal):**

| variant | chat | zh | 2K | 8K | 32K | drafts accepted (8K) |
|---|---|---|---|---|---|---|
| 1 draft, whole head (default) | 97.2 / 94.9 | 98.4 | 93.5 | 91.1 / 90.5 | 92.8 / 91.1 | 56 of 72 |
| 1 draft, head on 32,768 + 276 | 97.3 | - | 95.8 | 95.0 | 92.2 | 56 of 72 (chat 78 of 121) |
| 1 draft, head on 65,536 + 276 | 101.5 / 101.6 | **81.3** | 96.5 | 93.4 / 92.7 | 96.2 / 96.2 | 56 of 72 (zh 58 of 141) |
| 2 drafts (whole head) | 91.4 | - | 90.5 | 86.3 | 85.1 | 70 of 116, 58 passes |
| 3 drafts (whole head) | - | - | - | - | - | (long-prompt test only: 81 tg vs 92 at 1) |
| 2 drafts, 32K head | 91.4 | - | 92.8 | 92.1 | 87.1 | 69 of 118 |
| 2 drafts, 64K head, gate 0.5 | 95.8 | 79.1 | - | 92.4 | 88.8 | 68 of 106 |
| 2 drafts, 64K head, gate 0.8 | 96.8 | 82.0 | - | 96.0 | 96.7 | 67 of 97 |
| 2 drafts, 64K head, gate 0.95 | 98.0 | 83.1 | - | 96.0 | 96.2 | 64 of 89 |
| 3 drafts, 64K head, gate 0.8 | 93.8 | 79.0 | - | 89.2 | 95.9 | 67 of 107 |

What the numbers say:

- **Drafting from the first token** is the win: short chats were never drafted before (most chats), now tg +27-33%.
- **Chained drafts do not pay** as defaults. The step costs (8K, graphed): one plain decode ~14 ms; 2-row verify + 1 draft
  ~19.4 ms; 3-row verify + 2 drafts ~25.6 ms. A chained second guess is accepted only ~25-35% of the time after an
  accepted first (the MTP block is trained for one step ahead), so the extra ~6 ms buys ~0.2 tokens. The gate (0.8-0.95)
  recovers it to even at 8-32K (+0-5% over 1 draft with the same 64K head) and loses on chat; kept as options.
- **The part-vocabulary head** is +3-5% on English text (the head product 248,320 -> 65,812 rows, ~0.75 -> ~0.2 ms a draft,
  the drafts accepted unchanged at 64K; 32K loses a few) but the BPE ranks put CJK tokens past ~95,000: a Chinese chat's
  drafts fell from 87 of 113 to 58 of 141 accepted (tg 98 -> 81). Off by default; a measured multilingual token histogram
  (or a per-session part: the 64K ranks + the prompt's own tokens) would make it safe.

**DFlash 2 for Qwen4-35B-A3B (checked, not ported).** There are drafters: `RadixArk/Qwen4-35B-A3B-Dflash2` (base
Qwen/Qwen4-35B-A3B, created 2026-12-03, 22.6K downloads; a 5-layer Qwen3-style block-diffusion drafter, hidden 2048,
block size 8, sliding window 2048, conditioned on target layers 19 / 23 / 27 / 31 / 35, mask token 248077, full
248,320-row vocabulary; safetensors) and many re-quantizations / GGUFs of it (e.g. `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF`,
`linsonkurian/Qwen4-35B-A3B-Dflash2-GGUF`), plus `petterice/qwen4-35b-a3b-strata-dflash2-kit`. A port would need the five
target layers' hidden states kept per step and a block-of-8 verify (the silo's few-row kernels take 8 rows: a 9-row verify
needs the prompt kernels or a 7-token block), and the rollback here already handles any kept depth.

**What is left after round 6:**

- The draft is ~3 ms of a ~19 ms step at 8K (graphed: the MTP block's QSA + MoE + head + the host's embed of the guess
  between the draft and the verify replay); profiling it is the next MTP step.
- A drafter head part that keeps CJK (measured histogram) would give the +3-5% safely.
- Below 2,048 tokens the draft / verify passes run eager (the selection size is a kernel argument); a top-k size read from
  the card would let them record too (MTP graphs gained 1-2% past 2,048).

## Round 7: the step profiled, graphs from the first pool, a safe drafter head, DFlash 2 tried (2026-12-07)

Build copy `/var/mnt/4TBSSD/nscopy-q4moe`, work dir `q4moe-work` (`r7build.sh` silo sources + binary in 12 GB containers,
`r7test.sh` greedy ids per switch set against `NS_Q4_MTP=0` - the long prompt, 32 generated, and the short one, 200 with
the ignored-EOS tail -, `r7speed.sh` the 1M-session rows, `dfsmoke.sh` / `dfdbg.sh` the DFlash 2 runs, `cover.py` the
head-part coverage of generated text; `r6dist/` round 6's dist for the "before" rows). Everything is in the engine and the
silo (`dflash.cpp`), each behind its switch.

| change | file | switch | what | numerics |
|---|---|---|---|---|
| the step profile | engine `step`, `draft_graphed`, `verify_graphed` | `NS_Q4_MTP_PROF` | a drafting step's parts timed on the host, the GPU's by their read-backs | none |
| graphs from the first pool | engine `graph_pos`, `graph_pools`, `qsa_layer` | `NS_Q4_GRAPHS_FROM` (default 0; 2048 = round 6) | decode, draft and verify passes record from position 3 on. A recorded pass's selection size is its pools: below the indexer's 512 rounded up to 64 (a recording serves 256 positions), then 512 as before. With more pools selected than a row has complete, the silo top-k lists the complete ones first in ascending order (the -inf scores last) and the split attention reads the row's own share `Kr` - a one-row eager pass's items, parts and sums. (A first build used 512 at every length: short chats lost 2-5%, the empty parts and the 1,024-pool scores cost more than the launches saved.) | **bit for bit**: `NS_Q4_MTP=0` ids = round 6's on both cards; graphed = eager = `NS_Q4_GRAPHS_FROM=2048` |
| pipelined verify inputs | engine `io_write`, `draft_graphed`, `verify_graphed` | `NS_Q4_MTP_PIPE` (default 1) | positions written once a step (the draft's are the verify pass's), the pending token's engram rows gathered and queued while the draft runs, its embedding not written twice, the fixed buffers filled through the upload ring without a wait | none |
| greedy picks on the card | engine `verify_graphed`, `Rows` | with `NS_Q4_MTP_PIPE` | a greedy sampler (`Sampler::greedy`): each verify row's token by the silo argmax, 8 bytes a row read instead of 1 MB of logits and the host's argmax | none (the first index of the largest, as the sampler's) |
| the head part, safe | engine `whole_head`, `note_tokens`, `part_ranges`, `cjk_block` | `NS_Q4_MTP_VOCAB` (default **65536** now), `NS_Q4_MTP_VOCAB_FALLBACK` (0.1), `NS_Q4_MTP_VOCAB_CJK` | the drafter's head on ids below 65,536 + the control tokens, unless the session's committed tokens (prompt and generated) are more than 10% outside: then the whole head. Optionally the first L ids of the CJK block (found at load) as a third product | none (only the drafts change) |
| DFlash 2 | `dflash.rs`, silo `dflash.cpp` | `NS_Q4_DFLASH` (a file), `NS_Q4_DFLASH_DRAFTS`, `NS_Q4_DFLASH_CAUSAL` | below | **bit for bit** (the verify pass decides) |

**The profile (B65, `NS_Q4_MTP_PROF`, ms a drafting step):**

| prompt | draft inputs (host) | draft (GPU, to its read) | verify inputs (host) | verify (GPU, to the logits' read) | sampling | rollback | the step |
|---|---|---|---|---|---|---|---|
| chat (111) | 0.02 | 1.87 | 0.31 | 21.28 | 0.46 | 0.11 | 24.07 |
| 8K | 0.07 | 2.09 | 0.76 | 24.40 | 0.48 | 0.08 | 27.59 |

The draft is ~2 ms of the step, not ~3 (round 6's estimate was the step's difference); the host parts are ~1 ms (4%), of
which the logits' read and the host argmax were the largest (0.46 ms: now on the card for greedy samplers) - the
verify pass is 88%. The draft's GPU part is the MTP block (one QSA layer + MoE) and its head (~0.75 ms whole, ~0.2 ms on
the 64K part). A device gather of the guess's embedding row was not done: the verify pass needs the guess's engram rows
too, 16 rows of an 11.5 GB table only the host reads, so the round trip stays; what it costs is in "verify inputs".

**Speed (B70, GPU 0, 1M-cell session, `r7speed.sh` tag s3, one lock window, back to back; chat / zh / ru = a ~100-token
travel question in English / Chinese / Russian, zh2 a Chinese tea-history question, code = a Rust CSV-to-JSON program
(300 generated), 200 generated for the short ones, 2K / 8K / 32K = `speed3.sh`'s prompts with 128; `--effort low`;
pp = prompt tokens/s, tg = generation tokens/s; "round 6" = `r6dist/` with `NS_Q4_MTP=1`; every row's ids equal the
first variant's):**

| prompt | pp round 6 / 7 | tg no drafts | tg round 6 MTP | tg round 7 MTP (default) | tg round 7, whole head | drafts accepted (round 7) |
|---|---|---|---|---|---|---|
| chat (111) | 532 / 498 | 78.0 | 93.9 | **103.2** (+9.9%) | 98.4 | 83 of 116 |
| zh (79) | 344 / 431 | 79.0 | 98.1 | **104.9** (+6.9%) | 105.2 | 87 of 113 (whole head: fallback) |
| ru | 275 / 371 | 78.5 | 93.1 | **101.8** (+9.4%) | 99.0 | 84 of 116 (whole head: fallback) |
| code (133) | 637 / 667 | 79.0 | 110.4 | **118.8** (+7.6%) | 118.8 | 146 of 154 |
| 2K (1,949) | 2,672 / 2,885 | 72.7 | 91.3 | **99.9** (+9.3%) | 94.9 | 58 of 69 |
| 8K (7,929) | 2,813 / 2,872 | 73.7 | 87.7 | **96.8** (+10.4%) | 94.0 | 56 of 72 |
| 32K (32,091) | 2,644 / 2,683 | 71.8 | 89.1 | **97.2** (+9.1%) | 94.5 | 57 of 70 |

(pp is the prompt pass, unchanged; its short-prompt numbers move by load and are noise.) Against round 6 the default
gains 7-10% everywhere; the whole-head column shows the part head's share (+0-5% where the text is in it, nothing where
the fallback takes the whole head), the rest is graphs below 2,048 + the pipelined inputs + the greedy picks.

**Which part of the gain is which (B70, tag s2, same window):**

| prompt | round 6 (two runs) | graphs from 2,048, pipe + greedy | short graphs, no pipe | round 7 (whole head) | + 64K head | 64K + CJK 24K |
|---|---|---|---|---|---|---|
| chat | 94.5 / 97.5 | 95.8 | 98.1 | 102.7 | 105.1 | 105.6 |
| zh | 97.8 / 100.9 | 100.9 | 102.6 | 105.2 | 106.0 (fallback) | 102.8 (83 of 117: 6% of its tokens outside) |
| code | 110.8 / 110.9 | 112.4 | 114.9 | 118.7 | 119.6 | 120.4 |
| 2K | 91.6 / 90.7 | 95.2 | 91.6 | 96.4 | 97.8 | 97.6 |
| 8K | 87.7 / 88.2 | 91.2 | 86.7 | 91.4 | 94.1 | 93.6 |

Below 2,048 tokens the graphs pay (+3-5% on short chats: an eager step there is host-bound); past it the pipelined
inputs and greedy picks pay (+3-4% at 8K). 

**The head part (task 3).** `cover.py` on the generated text: ids below 65,536 hold 97.5% of an English chat's tokens,
97% of code, 98-100% of the long documents, 49% / 36% of the two Chinese chats and 56% of the Russian one; the CJK block's
first 24,576 ids (from 95,726) add Chinese to 94%. A part with a CJK range (`NS_Q4_MTP_VOCAB_CJK`) still loses on Chinese
- the 6% of tokens outside it are drafts that cannot hit (83 of 117 accepted against 87 of 113, tg 102.8 vs 105.2) - and
49,152 + CJK loses on code (139 of 161: code wants ids 49-65K). What makes the 64K part safe is the per-session
fallback: a session more than 10% outside drafts with the whole head (round 6's part without it: a Chinese chat tg 98 ->
81). So the default is now 65,536 + the fallback; `NS_Q4_MTP_VOCAB_CJK` stays an option.

**DFlash 2 (`NS_Q4_DFLASH`, time-boxed).** The drafter is `RadixArk/Qwen4-35B-A3B-Dflash2` as `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF`'s
Q8_0 (431 MB, sha256 7a6e254e...; at `/var/mnt/4TBSSD/nextsycl-models/qwen4-35b-a3b-dflash2/`; **no license declared
upstream**). Its graph follows Strata's DFlash2 drafter (Niko1221/Strata `engine/src/core/dflash2.cpp`, read for the
semantics, not copied): context = the mean of the 4 streams after layers 19 / 23 / 27 / 31 / 35 (the file's
`target_layers` 20..36 count HF's hidden states) -> `fc` (10,240 -> 2,048) -> `hidden_norm` -> each layer's K (norm, rope
1e7 on 128) and V into a ring of 2,064 slots (the 2,048-position window); the block = embed(pending token) + 7 x
embed(`<|MASK|>` 248077) at positions s .. s + 7, 5 layers of rms -> grouped dynamic 2-tap conv (`attn_conv` / `ffn_conv`:
`base_kernel` + a per-row kernel from `kernel_projection`, groups of 16, over the block's rows) -> GQA attention (16 / 2
heads) over the ring and the block's 8 rows -> o -> conv + residual -> the same around a SwiGLU 6,144 MLP; the final norm,
the target's head on rows 1..7, each row's top 16, then the selector's walk (score = logit + (pred[prev] . hp_i) .
succ[cand], codebooks of 256 a token). Only committed rows enter the ring (the kept rows of a verify pass, after it).
The verify pass is the MTP machinery's (8 rows, DeltaNet snapshots, rolled back to the rows kept; the silo's few-row
kernels take 8, so the block's 7 guesses fit), graphed as the MTP verify pass. The drafter runs eager (~4.4 ms a block on
the B65). Kernels in the silo's `dflash.cpp` (taps, conv, ring, block attention, top-16, selector); host in `dflash.rs`.

Exact: every DFlash run's ids equal `NS_Q4_MTP=0`'s (chat, code, the r7test prompts, 7 and 3 guesses, both cards).

**DFlash 2 against MTP (B70, `dfsmoke.sh` tag b70, one window; tg; drafts accepted of made, verify passes; AL = tokens a
step):**

| prompt | no drafts | MTP (round 7 default) | DFlash 7 guesses | DFlash 3 guesses |
|---|---|---|---|---|
| code (300) | 76.4 | **120.2** (146 of 154; AL 1.95) | 96.0 (212 of 616, 88 steps; AL 3.41) | 112.1 (187 of 336; AL 2.67) |
| chat (200) | 76.0 | **104.2** (83 of 116; AL 1.72) | 51.4 (88 of 777, 111 steps; AL 1.79) | 77.2 (87 of 336; AL 1.78) |
| 8K (128) | 71.0 | **94.1** (56 of 72; AL 1.78) | 52.2 (73 of 385, 55 steps; AL 2.33) | 73.3 (66 of 186; AL 2.06) |

Step profile (B70, 7 guesses): the block 2.7-3.4 ms, the 8-row verify pass 30.7 ms (chat) / 39.6 ms (8K) against MTP's
2-row pass and draft at ~17-19 ms; B65: 4.4 ms and 47.6-48.1 ms. The drafter works - on code it guesses 3.4 tokens a
step (the card's own figures: AL 4.5-4.9 on HumanEval / MBPP with thinking, 3.0 on MT-Bench) - but an 8-row verify pass
costs ~2.6 one-row steps here: each row routes its own 8 of 256 experts and the silo's few-row expert kernels read every
(row, expert) pair's weights (~64 expert reads a layer for 8 rows), so the pass grows with its rows almost linearly. On
chat the drafter's guesses after the first are rarely kept (AL 1.8, no better than MTP's one guess). It loses everywhere
on these cards; kept as an option (`NS_Q4_DFLASH`, `NS_Q4_DFLASH_DRAFTS`), no card change. (Causal block attention
`NS_Q4_DFLASH_CAUSAL=1` drafted as well as the full block on the code prompt's first 120 tokens, B65: 85 vs 84 kept.)

**Exactness.** B70 (`r7test.sh` tag a2, final binary) and B65 (tag c2): `NS_Q4_MTP=0`, round 6's binary without drafts,
graphs from 2,048 and from the first pool, MTP default (64K head + fallback), eager, no pipe, 2 and 3 drafts (gated),
the whole head, the 64K head without fallback, 64K + CJK 24K, DFlash 7 and 3 guesses - the long prompt's 32 ids and the
short prompt's 200 **all equal** `NS_Q4_MTP=0`'s, on both cards; every `r7speed.sh` / `dfsmoke.sh` row generated the
no-draft ids. `llm check` (B70, `chk6.sh`): long against llama.cpp Q4 l_last-38 0.977802, logits 0.973094; short against
F32 logits 0.999934 - round 6's numbers to the last digit.

**What is left after round 7:**

- The verify pass is ~88% of a drafting step (B65 chat: 21.3 of 24.1 ms). A two-row pass costs ~1.25 one-row passes and
  an 8-row one ~2.6: the few-row routed experts read each (row, expert) pair's weights. A few-row expert kernel that
  reads an expert once for every row that picked it (how many experts a pass's rows share is not measured yet) would cut both the
  MTP verify pass and DFlash's; DFlash (AL 3.4 on code) would pay on code once an 8-row pass costs under ~1.7 steps.
- DFlash itself: the drafter runs eager (~2.7 ms on the B70; a graph like the MTP draft's would save ~1 ms); its ring is
  not in a checkpoint (a mounted conversation drafts poorly until its window refills); upstream has no license.
- The MTP draft (~2 ms) is its QSA layer + MoE + head; the head is ~0.2 ms on the 64K part. Little left there.

## Vision: pictures in (2026-12-07)

Unsloth's `mmproj-F16.gguf` (0.84 GiB of tensors, 899,283,200 bytes, sha256 in the card's `vision` file entry) beside the
model: `clip.projector_type qwen3vl_merger`, **Qwen3-VL's tower**, the same as `llm/qwen35`'s. 27 blocks of 1152 (16 heads
of 72, MLP 4304, GELU-tanh, layer norm 1e-6), 16-pixel patches with two temporal kernels summed (`v.patch_embd.weight` and
`.1`: a still picture is the same frame twice), a learned 48 x 48 position table mixed bilinearly to the picture's grid,
2-D rotary attention (a head's first quarter of frequencies turns by the patch row, the second by its column), full
attention over every patch, then the merger: `v.post_ln`, a 2 x 2 unit's four patches as one row of 4608, `mm.0` with GELU
(erf), `mm.2` to 2048 (the trunk's width). No deepstack layers (334 tensors = 27 x 12 + 10). Pictures are scaled (bicubic,
as PIL) to a multiple of 32 pixels, at most `NS_Q4_IMAGE_TOKENS` positions (default 4,096, one per 1,024 pixels; at least 64),
mean and std 0.5.

**Code.** `llm/qwen4/src/vision.rs` (the host side: file, plan, patches, positions, rotary table, the pictures' rows held
by hash, the prompt-span ids) and `llm/qwen4/src/vit.rs` (the card's side: the tower's passes with the engine's own
kernels - the shared `ns_q35_vit_*` and `ns_gemm_batch*` ops, oneMKL half products). Same design as qwen35's, with its
own copy of the host code (the crates do not depend on each other).

**How the picture enters the trunk.**

- The chat template's `<|vision_start|><|image_pad|><|vision_end|>`: serve replaces the pad with `image_tokens()`: start,
  a span of cells, end. A cell's engine id is `0x8000_0000 | key << 13 | position` (key: 18 bits of the picture's hash),
  so the prompt cache, keyed by ids, tells two pictures apart and a repeated picture is a hit.
- `embed()` (the host row of a token) takes a picture cell's row from the tower's rows; the 4 hyper-connection streams
  start from it as for text. The tower runs when the pass that reaches the span runs (`image_rows_for`), a picture once:
  its rows (a few MB) stay on the host with the picture (8 pictures), so a follow-up turn whose prompt the cache holds
  never runs the tower, and a miss on a picture still held does not run it again.
- **M-RoPE.** `qwen4exp.rope.dimension_sections [11, 11, 10, 0]`, interleaved: a cell's position is three numbers. Text:
  all three the same, `cell - sum(len - advance)` of the pictures before it. A picture's cell: `(base, base + row, base +
  col)`, the next text from `base + max(rows, cols)` on. The sessions keep a list of spans (`Span {start, len, rows, cols,
  advance}`: cleared by a reset, copied by `copy_session`, in a checkpoint after the parts: text-only checkpoints keep the
  old format, so the live disk cache stays valid). `ns_q35_qk_norm_rope_pos` (the shared kernel, `pos [T][3]`) rotates
  the attention layers' q and k.
- **The QSA indexer** (the 3 + ... layers with pooled keys): llama.cpp rotates a pooled key (the norm of the mean of 4
  raw indexer keys) at the M-RoPE position of the block's **first** cell and the indexer q at its row's; new kernel
  `ns_q4_idx_pool_rows` (the `idx_pool` with a rotation position per block, `ppos[block][3]`, from the interleaved
  sections). Attention and top-k stay on cells.
- **Engram (the n-gram hashed rows).** A picture cell hashes as the model's `ple.image_token_id` (248056, `<|image_pad|>`),
  as llama.cpp does; `s.prev` (the n-gram state) holds mapped ids, so a text token after a picture hashes alike.
- **MTP** drafts and verifies with the same rows: `mtp_rows` takes the same `rope_rows` (the draft's embedding of a cell
  past the span is a text token, the MTP block's own attention rotates at the M-RoPE positions). Greedy answers with
  `NS_Q4_MTP=1` and `0` are the same bytes on all four test pictures.
- The graph passes (decode, MTP) assume position = cell, so **a session that holds a picture runs eager** (a cell and
  its rope position differ by a constant: the graph kernels read one). Measured cost: small at these contexts (tg below);
  a session without pictures is untouched (`spans` empty = the old code path, kernels and checkpoints bit for bit).
  Making the graph kernels take a position offset is the next step if pictures chat a lot.
- DFlash and pictures exclude each other (the drafter's context rows know no spans): `NS_Q4_DFLASH` turns vision off.

### Memory: the tower's weights come and go

The tower needs scratch (activations of up to 4,096 positions x 4 patches, the attention scores, the MLP's 4304-wide
rows) and its weights (0.82 GiB: half matrices and float32 vectors). The **scratch is the prompt arena** the engine already
has for the prompt passes (1.02 GiB at 2,048-row chunks; 0.98 GiB used by a 4 MP picture): no VRAM of its own. The weights:

- loaded on the first picture, **kept on the card while pictures come** (`NS_Q4_VISION_IDLE_S`, default 300 s: no picture
  for that long and they are freed; 0: never kept, each picture reads the file and uploads a layer at a time through the
  arena); freed at once when a session is created (the room first) and when the card falls under its **1.5 GiB floor** (a
  watcher thread, every 2 s); not loaded when the card would be left under the floor (the layer-at-a-time path runs
  then). The picture's rows are activations: they stay valid whatever happens to the weights.
- Measured (B65, UD-Q4_K_XL, free VRAM from the driver):

| | 32K session | 1M session (184K cells' K / V on the card) |
|---|---|---|
| free before the first picture | 6.72 GiB | 2.89 GiB |
| tower loaded (0.82 GiB) | 5.88 GiB free | 2.05 GiB free (above the 1.5 floor) |
| after the idle time (`IDLE_S=1`, 500 tokens generated) | 6.64 GiB free (= a text-only run's 6.64) | |
| load | 0.25 s (file in the page cache: read, convert, upload) | 0.25 s |

  A picture then: **0.12 s of tower** (30 x 40 patches) once resident; a reload costs the 0.25 s on top; with
  `IDLE_S=0` (nothing resident) a picture costs 0.23 s and 0.34 s (30 x 40, 40 x 64 patches): the file read each time
  (page cache) instead of 0.25 s once.
- With pictures the 1M session still fits: a 4 MP picture (4,096 positions) in a 1,048,576-cell session ran with 2.05 GiB
  free at its peak.

### Parity

References (neither in the repo's code: run outside, built in a copy): **llama.cpp mtmd + the qwen4exp graph, CPU**,
`reference/qwen4/q4-vis-ref.cpp` (written against mtmd's public API; `q4-vis-ref.sh` builds it beside a llama.cpp
checkout and runs it in a memory-capped container: the picture's rows, the last prompt position's logits, 80 greedy
tokens with their gaps), and **an independent numpy (float64) forward of the tower**, `reference/qwen4/vit-ref.py` (reads
the GGUF itself; written from the published architecture, shares nothing with the engine).

Tower, one picture (photo 640 x 480, 30 x 40 patches, 300 positions), the engine against the float64 numpy tower from the
same patches (`NS_Q4_VISION_DUMP=P` writes the stages):

| stage | relative L2 | cosine | max abs |
|---|---|---|---|
| after the patch embedding + positions | 1.1e-4 | 1.0000000 | 9.5e-4 |
| block 0 | 2.1e-4 | 1.0000000 | 1.7e-3 |
| block 13 | 8.8e-4 | 0.9999996 | 6.4e-2 |
| block 26 | 5.0e-3 | 0.9999873 | 3.4e+2 (the stream's outlier channels, norm in the thousands) |
| rows (merger out) | 1.5e-2 | 0.9998819 | 1.0e-1 |

The rows against llama.cpp's mtmd (the same file, F16 weights; preprocessing included: both resize bicubic, mine PIL's
filter, llama.cpp's own):

| picture | positions | rows cosine | relative L2 | worst row's cosine |
|---|---|---|---|---|
| photo 640 x 480 | 300 | 0.999956 | 0.0094 | 0.99675 |
| chart 1024 x 640 | 640 | 0.999947 | 0.0103 | 0.99956 |
| page 1088 x 1408 | 1,224 | 0.999892 | 0.0148 | 0.99952 |
| screenshot 1184 x 1376 | 1,359 | 0.999909 | 0.0135 | 0.99917 |

The first token's logits after the picture (prompt = the chat turn with the picture and "Describe this image in detail."),
the engine's default (silo, MTP) against llama.cpp Q4 on CPU, same file: **the top token is the same in all four**
("This"), KL(llama.cpp || engine) 0.0004 (photo), 0.014 (chart), 0.036 (page), 0.0002 (screenshot); the page's with
`NS_Q4_EXACT=1` 0.007 (the 0.036 is the default's Q4 products at 1,500 rows, as in the text-only table above: the
docs' "engine default against llama.cpp Q4" cosine 0.976 on a long prompt). The greedy 80 tokens differ from
llama.cpp's where its own margin is small (photo: position 12, `*,` against `*` with a 0.88 gap; the answers agree on
what the picture shows).

### Answers (B65, greedy, `--effort low` = thinking off, 140 tokens, "Describe this image in detail.")

MTP on and off give the same text for all four. The images are in `reference/qwen4/` only as the method (made with PIL: a
chart, a text page, a screenshot of the studio; the photo is a newspaper front page).

- **Photo** (640 x 480, a front page): "This image shows the front page of *The New York Times* from Monday, July 21, 1969 -
  the historic day when humans first landed on the Moon. ... **Headline:** ... > MEN WALK ON MOON / ASTRONAUTS LAND ON
  PALE, COLLECT ROCKS, PLANT FLAG ..." (llama.cpp's answer is the same up to a comma at one near-tie).
- **Chart** (quarterly revenue bars 12 / 18 / 25 / 31 and a margin line): "a combined bar and line chart titled
  "Quarterly revenue and margin, 2026" ... four quarters ... Legend: upper left. Blue square -> Revenue. Red line with
  circular markers -> Operating margin. Y-Axis ..."
- **Text page** (a harbour notice): "a formal document titled "Harbour Maintenance Notice No. 47", issued by the Port
  Authority on 14 March 2026 ... due to repairs on the northern quay, berths 4 to 7 will be closed to commercial traffic from
  Monday, 23 March until Friday, 3 April 2026 ... must report to the harbour office on channel 12 at least six hours before
  arrival ... assigned to berths 1 ..." (every number and name in the page read right).
- **Screenshot** (the nextsycl studio, dark): "a screenshot of a dark-themed software interface, likely a dashboard or
  control panel for a system named "NEXT SYCL" ... a circular logo ... the title "NEXT SYCL" in large, bold, white
  sans-serif font. "NEXT" is white, and "SYCL" is purple ..."

Not compared with qwen35 / Inkling vision (another model's load on the same card; not done).

### Speed (B65, GPU 1, silo + `NS_Q4_MTP=1`, 32K session, `--ignore-eos`; pp = prompt tokens / s, tg = generated / s)

"Tower" is the encode's wall time (a first picture's includes the 0.25 s weight load; with the weights resident it is the
time less that).

| picture | patches -> positions | tower | prompt (all, with the tower) | tg (128 tokens) |
|---|---|---|---|---|
| 640 x 480 | 1,200 -> 300 | 0.37 s (0.12 resident) | 331 tokens, 0.7 s: pp 490 | 79.8 tg |
| 1024 x 1024 (1 MP) | 4,096 -> 1,024 | 0.81 s | 1,055 tokens, 1.5 s: pp 725 | 76.1 tg |
| 2048 x 2048 (4 MP) | 16,384 -> 4,096 | 9.15 s | 4,127 tokens, 11.5 s: pp 359 | 65.0 tg |
| text only (30 tokens) | | | | 80.3 tg (graphs) |

Without the tower's time the 1 MP prompt reads at pp 1,530 and the 4 MP prompt at pp 1,756 (the text passes' own rate at
those lengths). The tower's cost grows with the square of the patches (full attention over every patch of a picture: 16,384
x 16,384 scores per head at 4 MP): a flash-style attention pass is the next step for 4 MP pictures. tg with a picture
(76-80 tg at 1K, MTP on) is the text-only run's, within 5%; MTP off: 59-60 tg.

**B70 (GPU 0, the same runs):**

| picture | tower | prompt (all, with the tower) | tg (128 tokens) |
|---|---|---|---|
| 640 x 480 | 0.31 s (0.07 resident) | 331 tokens, 0.5 s: pp 623 | 103.1 tg |
| 1024 x 1024 (1 MP) | 0.63 s | 1,055 tokens, 1.0 s: pp 1,009 | 103.2 tg (MTP: 60 of 67 drafts accepted) |
| 2048 x 2048 (4 MP) | 7.41 s | 4,127 tokens, 8.9 s: pp 464 | 92.4 tg |
| text only (33 tokens) | | | 101.0 tg |

## Qwen's MTP update (2026-12-07) and two drafts

Qwen updated the MTP module ("to improve generation speed; main weights unchanged"); Unsloth re-uploaded UD-Q4_K_XL shard
00001 at 252c8a4e (same size, sha256 df7f699d...). Old and new shard: the same 911 tensors, types and metadata; exactly the
30 tensors of `blk.40` (the MTP block) differ, the other 881 byte-identical; shard 00002 unchanged.

B70, 1M-cell session, `r7speed.sh` prompts, silo + graphs, one run a cell (+-3% is noise); tg, drafts accepted / made:

| prompt | old, 1 draft | new, 1 draft | new, 2 drafts | new, 3 drafts | new, no MTP |
|---|---|---|---|---|---|
| chat | 99.3 (83/116) | 100.2 (80/119) | 100.5 (104/190) | 88.3 (109/270) | 77.0 |
| zh | 100.0 (87/113) | 94.7 (81/118) | 101.5 (112/174) | 92.8 (119/240) | 74.1 |
| code | 115.3 (146/154) | 112.1 (143/157) | 131.2 (189/220) | 132.7 (212/264) | 74.2 |
| 8K | 92.4 (56/72) | 89.7 (54/74) | 90.1 (70/118) | 81.8 (78/156) | 69.4 |
| 32K | 92.9 (57/70) | 96.6 (59/68) | 91.7 (71/112) | 83.3 (77/150) | 69.3 |

pp unchanged (~2,900 at 8K, 2,690-2,700 at 32K). Every greedy output with MTP on equals MTP off (B70; new weights at 1, 2
and 3 drafts, old at 1). At one draft old and new are a wash; two drafts win on code (+17%) and lose at 32K (-5%). The card
takes the new shard and `NS_Q4_MTP_DRAFTS=2` (the user's choice, 2026-12-08). Not measured: the old weights at 2 or 3 drafts,
the B65.

## Review against nextcuda's MoE decode playbook (2026-12-09)

The playbook is in docs/ports/moe-decode-playbook-nextcuda.md. This is a read-only review of engine.rs and the silo; nothing was built.

**Already done:**
- per-part profiling and MTP draft/verify splits;
- chained MTP with draft and verify graphs;
- argmax on the card, returning its probability;
- the 64K shortlist draft head with a fallback (Q6_K);
- 8-row weight reads for dense matvecs and fused paths;
- flash-decode split (parts of 64);
- graph replay with positions read on the card;
- radix top-k.

**N/A:** expert-cache upkeep (fully resident); an un-interleave kernel (outputs are per matrix).

**Not worth it here:**
- DPAS for decode matvecs: weight-bound, and it breaks MTP bit-exactness. Revisit only if verify widths reach 8 or more (DFlash).
- A second queue for the shared expert: other engines measured that the card runs two queues in turns.

**Next, ranked:**
1. Count how many routed experts a verify pass's rows share. Then build a sort-by-expert kernel for moe.cpp that reads each weight block once for every column that picked it, keeping each column's lane order so results stay bit-exact. Today it runs one work-group per (row, expert), so 2-row and 8-row passes cost 1.25x and 2.6x a one-row pass. This is why 3 drafts lose and why DFlash does not pay.
2. Default-on PIPESTOP: stop drafting when q < 0.88 or prod(0.25 + 0.75 q) < 0.70 (NS_Q4_MTP_GATE exists, fixed threshold, default off), plus adaptive depth 1-3 per session.
3. Time a pass by part at t = 1, 2, 4, 8 before doing 1. This doc blames experts for the whole increase but has no by-part table.
4. Ring rollback: mtp_rollback copies 2 MB x 30 layers and syncs on each reject (~30-45% of steps). Move an index into a ring of states instead.
5. Log at load which fast path each layer takes (mmvq_experts falls back silently). Copy-first drafts for code and quoting.

Unknown: expert overlap between consecutive rows; whether the graph cache is bounded; the ~1 ms host round trip between draft and verify.

## Round 8: the pass by part, the decode attention's registers, the draft stop (2026-12-10)

The model as named in the run tables: `qwen4_qwen4_35b-a3b_q4kxl_qwen4-35b-a3b` (engine qwen4, silo qwen4, card
qwen4-35b-a3b-q4kxl). Build copy `~/src/nsbuild-q4` (targets and dists on the 4TB: `/var/mnt/4TBSSD/nsq4-target`,
`nsq4-dist-base` = main 86c13272's, `nsq4-dist-e` = this round's final), work dir `/var/mnt/4TBSSD/nsq4-work` (`kl.sh` the llm
library and the silo, `rs.sh` the binary, `batch.sh GPUS LIST` runs `llm generate` lines under the card's lock, `table.py`
the A/B tables, `calib.py` / `sim.py` the draft calibration and its replay, prompts in `prompts/`). Every run: `nextsycl llm
generate ... --ignore-eos`, greedy, `--gen-out` ids; chat = a 118-token travel question (200 generated), zh = the same in
Chinese (104 tokens, 200), code = a Rust CSV-to-JSON program (119 tokens, 300), 8K = engineering notes from docs/ports
(9,920 tokens, 128), 32K = the same longer (41,646 tokens, 128); pp = prompt tokens/s, tg = generated tokens/s.

| change | file | switch | numerics |
|---|---|---|---|
| a pass timed by part with device stamps | engine `gnote` / `gread` / `stamp` | `NS_Q4_PROFILE=gpu` (with `NS_PROFILE=gpu`) | none (passes eager) |
| the split decode attention: the key head's 8 query heads over 4 sub-groups (2 each) instead of one | silo `attn.cpp` (`attend_cells<HG>`, `split_parts`), engine | `NS_Q4_SATTN_HEADS` (default **2**; 8 = before) | **bit for bit**: each head's dot, butterfly and running softmax, and the merge, are the same statements on the same cells |
| the experts' Q6_K down rows (512 inputs) two a sub-group | silo `moe.cpp` (`q6k_experts_t<PAIR>`) | `NS_Q4_Q6_PAIR` (default **1**) | **bit for bit**: the one-row kernel's lanes 16-31 had no block (they added 0 at the butterfly's first step) |
| the draft stop | engine `draft_policy`, `MtpStop` | `NS_Q4_MTP_STOP=P,Q[,S]` (default **0,0.8,0**; replaces `NS_Q4_MTP_GATE`) | none (only which guesses are verified) |
| a one-row verify pass (the first guess dropped: `S` > 0) | engine `verify_graphed` | with `NS_Q4_MTP_STOP`'s S | bit for bit |
| up to 7 chained drafts (timing 5-8-row passes) | engine `MTP_MAX` | `NS_Q4_MTP_DRAFTS` 4..7 | not exact at 8 rows (below) |
| the rows' experts counted | engine `ffn_fz` | `NS_Q4_MOE_STATS` | none (a read-back a layer; no graphs) |
| a verify pass's experts over their union | silo `moe.cpp` (`union_index`, `experts_union_launch`, `q6k_union_t`), engine | `NS_Q4_MOE_UNION` (default 0: loses) | bit for bit |
| the drafter's probabilities in the draft log | engine `step` | `NS_Q4_DRAFT_DEBUG` | none |
| card | `qwen4-35b-a3b-q4kxl.yml` | `NS_Q4_MTP_DRAFTS` 2 -> **3** | none |

### The pass by part (B70, the 8K prompt, eager passes, device stamps, ms a pass)

Each part sits between two device timestamps (a one-item kernel each, read after the pass - no syncs). The passes run
eager (no graphs), so "embed + engram" includes the host's engram gather the GPU waits for; the whole pass is within ~1 ms
of the graphed pass (no-MTP tg 72-73 graphed = 13.7 ms a token against 13.6 here). t = a verify pass's rows (MTP drafts +
1); "draft" = one MTP draft pass.

| part | t=1 | t=2 | t=3 | t=4 | t=8 | after: t=1 | t=2 | t=3 | t=4 | t=8 |
|---|---|---|---|---|---|---|---|---|---|---|
| embed + engram | 0.15 | 0.34 | 0.35 | 0.70 | 3.19 | 0.15 | 0.25 | 0.35 | 0.44 | 0.77 |
| hc mix (80 a pass) | 1.83 | 1.95 | 2.11 | 2.35 | 2.95 | 1.81 | 1.93 | 2.07 | 2.34 | 2.93 |
| DeltaNet (30) | 2.85 | 3.09 | 3.35 | 3.68 | 5.09 | 2.82 | 3.06 | 3.33 | 3.67 | 5.08 |
| QSA (10) | 3.17 | 4.26 | 5.50 | 7.33 | 13.11 | 1.77 | 2.21 | 2.67 | 3.13 | 4.52 |
| - of which attention | 1.78 | 2.64 | 3.61 | 5.17 | 10.06 | **0.40** | **0.62** | **0.85** | **1.06** | **1.56** |
| hc combine (80) | 1.23 | 1.25 | 1.27 | 1.27 | 1.27 | 1.23 | 1.24 | 1.26 | 1.26 | 1.28 |
| router (40) | 0.62 | 0.79 | 0.99 | 1.19 | 1.98 | 0.62 | 0.79 | 0.99 | 1.18 | 1.97 |
| routed experts (40) | 2.11 | 3.53 | 4.86 | 6.05 | 11.09 | 2.08 | 3.48 | 4.80 | 5.99 | 11.05 |
| shared expert (40) | 0.76 | 0.79 | 0.82 | 0.90 | 1.11 | 0.73 | 0.78 | 0.81 | 0.89 | 1.10 |
| head | 0.74 | 0.76 | 0.79 | 0.83 | 1.16 | 0.74 | 0.76 | 0.79 | 0.83 | 1.16 |
| the MTP block's rows | - | 0.53 | 0.71 | 0.89 | 1.68 | - | 0.38 | 0.50 | 0.60 | 0.96 |
| **whole pass** | **13.64** | **17.46** | **20.90** | **25.35** | **42.80** | **12.10** | **15.05** | **17.72** | **20.49** | **30.96** |
| one draft | - | 0.92 | 0.86 | 0.92 | 0.85 | - | 0.71 | 0.70 | 0.69 | 0.66 |

("after" = `NS_Q4_SATTN_HEADS=2`; the Q6_K pair is not in it.) What it says:

- **The decode attention was the part that grew with the rows and it was slow at one row too**: 178 us a layer for ~2 K
  cells, ~4 MB of K / V (~23 GB/s). One sub-group held the key head's 8 query heads (queries + sums: 128 floats a lane).
  Spreading the heads over 4 sub-groups (`HG` 2: 4 x 4 sub-groups a work-group) runs it 4.4x faster at one row and 6.4x at
  8 rows with the same bits. (Register spills are the likely cause; not confirmed from the compiler's output. HG 4: 2.5x,
  HG 1: as 2.)
- **The routed experts are now the part that grows**: +1.3-1.4 ms a row (2.08 / 3.48 / 4.80 / 5.99 / 11.05). At one row they
  read ~0.65 GB a pass at ~310 GB/s, about half the card's bandwidth.
- **What does not grow**: the hyper-connection mixes and combines (3.0 ms at t=1: 160 small launches, ~19 us each of a few
  MB), DeltaNet (2.8 ms, ~375 GB/s), the head, the shared expert. These are the one-row floor (12.1 ms).
- The review's "GPU-bound ~14 ms vs ~6 ms of weights" holds: ~2.9 GB of weights a pass at ~610 GB/s is ~4.8 ms; the rest is
  small kernels' latency (hc, router, the QSA's small steps) and the parts below bandwidth.

### The rows' experts overlap, and the union kernel (`NS_Q4_MOE_STATS`, `NS_Q4_MOE_UNION`)

A verify pass's rows share experts: 2 rows 17.9% of the (row, expert) pairs are repeats (21,120 pairs, 17,335 distinct, 8K
prompt), 4 rows 35.2% (8K) / 39.3% (chat), 8 rows 48.8%. The union kernel (a table of the distinct experts made on the card,
each expert's weight blocks decoded once and dotted with every row's column that picked it, each column's lanes and order
the per-slot kernel's) is exact (8K ids = no-MTP at 1, 2, 3 and 7 drafts) but **slower**: routed experts 3.48 -> 4.98 ms
at 2 rows, 5.99 -> 7.69 at 4; tg with 3 drafts chat 122.4 -> 111.3, code 164.3 -> 149.8, 8K 141.1 -> 128.2 (3 runs each,
same window). The repeated expert's second read in the per-slot kernel already hits the cache (the two work-groups run at
the same time), so the union saves little traffic, and one work-group now does an expert's columns one after another with
8 columns' accumulators. Kept as an option, off. The sibling round's lesson holds here.

### The draft stop (`NS_Q4_MTP_STOP`)

Calibration (B70, 3 drafts, `NS_Q4_DRAFT_DEBUG`, 623 steps over the five prompts, `calib.py`): a first guess with p >= 0.95
is accepted 93-100% of the time, one at p 0.4-0.7 17-75% (under 50% on chat and zh); a second guess after an accepted
first is accepted 85-96% at p >= 0.95 and mostly 0-50% below 0.7 (small bins). `sim.py` replays the logged steps under a policy with the step costs from
the table above (a draft 0.7 ms + 0.3 host, verify passes 12.1 / 15.1 / 17.7 / 20.5 ms + 0.5): fixed 2 drafts 115.5 tg, fixed
3 114.5, and 3 drafts with the running product of (0.25 + 0.75 p) >= 0.75-0.8 ~124 - the stop on the first guess (S) adds
nothing, P on its own little. Measured (B70, 131K session, 3 interleaved runs, tg; drafts accepted / made of one run):

| prompt | A: main (2 drafts, fixed) | B: this round, 2 drafts | C: 3 drafts, stop 0,0.75 | D: 3 drafts, stop 0,0.8 (default) |
|---|---|---|---|---|
| chat | 111.5 / 111.5 / 111.3 (109/184) | 120.2 / 120.9 / 120.8 (103/145) | 118.9 / 122.5 / 122.5 (110/160) | **124.9 / 125.0 / 125.0** (109/146) |
| zh | 105.6 / 108.6 / 108.6 (112/178) | 117.8 / 118.4 / 118.4 (106/140) | 116.5 / 117.1 / 117.2 (112/152) | **120.1 / 120.1 / 120.3** (112/143) |
| code | 139.0 / 143.3 / 143.5 (192/216) | 153.2 / 153.1 / 153.1 (191/208) | 163.5 / 164.2 / 164.5 (210/231) | **161.4 / 161.3 / 161.5** (207/230) |
| 8K | 107.5 / 109.4 / 109.5 (77/102) | 134.2 / 134.2 / 134.6 (75/86) | 140.7 / 141.2 / 141.1 (82/97) | **137.9 / 137.6 / 137.7** (80/96) |
| 32K | 104.3 / 105.9 / 105.8 (77/104) | 121.9 / 126.2 / 126.2 (74/91) | 128.8 / 133.0 / 133.2 (80/100) | **129.0 / 133.1 / 133.0** (79/96) |

(B = this round's kernels with the stop at 2 drafts; the B-A gap is mostly the attention: the 8K / 32K verify passes read
~2 K cells a row.) D against A: chat +12%, zh +12%, code +14%, 8K +27%, 32K +25%. C and D are within 3% of each other in
opposite directions (D ahead on chat / zh, C on code / 8K); D is the default (chat is most of the traffic) and the card goes to
3 drafts. pp is the prompt pass, unchanged (the first run of each prompt is lower: the page cache).

### The Q6_K pair (`NS_Q4_Q6_PAIR`)

B70, 131K session, attention heads 2, 2 runs each interleaved: no-MTP 8K tg 82.43 / 82.50 -> 83.10 / 83.02 (+0.7%); chat with
2 drafts 116.87 / 116.62 -> 118.62 / 118.73 (+1.6%); ids equal. Default on.

### Final: main against this round at the card's 1M session (B70) and the B65

B70 (GPU 0), the card's 1,048,576-cell session, 3 interleaved runs (tg; drafts accepted / made), main = main 86c13272 with
the card's env (`NS_Q4_MTP_DRAFTS=2`), this round = `nsq4-dist-e` with the new card env (3 drafts, the default stop); no MTP:
one run each. (The B65 runs below went at the same time on GPU 1: the host was shared.)

| prompt | main, MTP | this round, MTP | gain | main, no MTP | this round, no MTP |
|---|---|---|---|---|---|
| chat | 107.9 / 108.3 / 110.0 (109/184) | **122.3 / 122.6 / 122.2** (109/146) | +12.6% | 77.1 | 83.1 |
| zh | 105.5 / 106.0 / 105.4 (112/178) | **117.8 / 117.3 / 117.8** (112/143) | +11.4% | 76.9 | 84.2 |
| code | 139.1 / 139.2 / 139.5 (192/216) | **157.2 / 157.3 / 157.1** (207/230) | +12.9% | 76.8 | 82.8 |
| 8K | 105.9 / 106.2 / 107.6 (77/102) | **134.7 / 133.4 / 137.0** (80/96) | +26.8% | 72.1 | 82.0 |
| 32K | 101.8 / 102.9 / 104.1 (77/104) | **130.6 / 132.3 / 130.5** (79/96) | +27.4% | 70.8 | 80.0 |

pp is unchanged (the prompt passes run the same kernels; only passes of up to 8 rows take the split attention): 8K 2,250-2,830,
32K 2,270-2,570 across runs of both builds, by page cache and load.

B65 (GPU 1), 131K session, 2 interleaved runs (beside the B70's 1M runs): chat main 70.9 / 71.7 (98/204) -> this round
82.1 / 82.4 (99/159), +15%; 8K 76.1 / 74.5 (78/100) -> 94.7 / 95.8 (76/96), +27%; no MTP (one run) chat 60.9 -> 65.4, 8K
54.6 -> 63.0.

### Exactness

Greedy ids (md5 of `--gen-out`), B70:
- every prompt (chat, zh, code, 8K, 32K): main's served config (MTP, 2 drafts), this round with MTP off, 2 drafts, 3 drafts
  with the stop at 0.75 and 0.8, the union kernel on and off, heads 8 / 4 / 2 / 1 (8K, chat), the Q6_K pair on and off -
  **all the same ids per prompt** (chat 62386824, zh de2c3e5d, code 9c5a27a0, 8K ff5d18b5, 32K 7331c2cd at 131K; the same ids at the 1M session, main and this round, MTP on and off);
- the host-tier attention (`NS_Q4_KV=host NS_Q4_KV_DEV_CELLS=4096`, 8K): main, this round, this round with 3 drafts - the
  same ids as the VRAM cache's;
- the one-row verify pass (`NS_Q4_MTP_STOP=0,0.75,0.5`, the first guess dropped below p 0.5): chat and 8K ids equal;
- B65 (its own ids, as before: the card's arithmetic differs): chat b94ea40d and 8K a5e72ea1 for main MTP / no MTP and this
  round MTP / no MTP alike.
- **Not exact: 7 drafts (8-row verify passes)** on main's kernels already (heads 8): the 8K prompt's 64 ids part from the
  no-draft ids at token 62. 1-3 drafts are exact; 4-7 are a timing aid only (`NS_Q4_MTP_DRAFTS` past 3 never paid). Not
  looked into (DFlash's 8-row passes were exact on round 7's prompts).
- `nextsycl llm spec-check` was not run this round; the per-prompt id equality above is the check.

### What lost, and corrections to the 2026-12-09 review

- **The union expert kernel** (review item 1): exact, overlap real (18% of pairs at 2 rows, 35-39% at 4), but slower (-9%).
- **Ring rollback** (item 4): round 7's step profile already timed the rollback at 0.08-0.11 ms a step (B65), not the
  "2 MB x 30 layers + sync" cost the review guessed; not built.
- "DPAS for decode matvecs: weight-bound" was wrong as stated - a pass is ~12 ms against ~4.8 ms of weights at bandwidth; the
  time is the attention (fixed here), small kernels' latency and the experts below bandwidth. DPAS would still change the
  numbers (not exact), so it stays out.
- "2-row and 8-row passes cost 1.25x and 2.6x a one-row pass because of the experts": half of that growth was the
  attention. After this round: t=2 1.24x, t=4 1.69x, t=8 2.56x (from 1.28 / 1.86 / 3.14 before), the experts the main
  part of what is left.
- The router already runs on the card with no host read-back in the fused decode path (ffn_fz); nothing to move.

### What is left after round 8

- The routed experts' growth (+1.3 ms a row) and their one-row rate (~310 GB/s).
- The one-row floor: the hyper-connection mixes and combines (3.0 ms) and the routers (0.6 ms) are small kernels' latency;
  fusing a combine with the next mix needs a grid-wide reduction (the mix reads the whole normed row).
- Adaptive depth (a session that keeps accepting full chains drafting 4) was not tried: 4-6 drafts were never checked for
  exactness, 7 are not exact (above).

## Round 9: long prompts past the VRAM tier (2026-12-10)

The model: `qwen4_qwen4_35b-a3b_q4kxl_qwen4-35b-a3b`. Build copy `~/src/nsbuild-q4` (target `/var/mnt/4TBSSD/nsq4-target`),
dists `/var/mnt/4TBSSD/nsq4-dist-r9a` (the profile switches only), `-r9b` / `-r9c` (steps), `-r9d` (this round's final), base =
`nsq4-dist-e` (round 8); work dir `/var/mnt/4TBSSD/nsq4-work` (`batch9.sh` = `ladder.sh` under its own lock owner, lists
`r9*.txt`, `r9prof.py` reads a bucketed gpu profile; outputs `out/R9*`). Every run: the card's env (`NS_Q4_MTP=1
NS_Q4_MTP_DRAFTS=3`), `--ctx 1048576`, greedy, `--ignore-eos`; pp = prompt tokens / s, tg = generated tokens / s.

On the card's 1M session pp fell past ~128K: 118 tokens ~600, 9,920 ~2,500, 41,646 ~2,350, 107,935 ~2,200, 224,270 ~1,840,
483,542 ~1,060 (7.6 min). The session's K / V is in two tiers (round 2): the first 178,148 cells in VRAM, the other 870,428 in
pinned host memory.

### The profile (B70, device stamps, `NS_Q4_PROFILE=gpu` + `NS_Q4_PROFILE_SPAN`: prompt passes bucketed by position)

Seconds a bucket of 16 passes (32K positions) at 224K, then 32 passes (64K) at 484K:

| bucket | whole | K / V store | indexer scores | indexer top-k | attention | the MTP block |
|---|---|---|---|---|---|---|
| 224K: 96-128K | 15.7 | 0.03 | 1.21 | 0.41 | 3.78 | 0.77 |
| 224K: 128-160K | 16.3 | 0.03 | 1.61 | 0.49 | 3.87 | 0.82 |
| 224K: 160-192K (crosses 178K) | 22.6 | **4.14** | 1.94 | 0.59 | **4.90** | 1.36 |
| 224K: 192-224K | 24.6 | **5.95** | 1.83 | 0.54 | **6.83** | 1.61 |
| 484K: 320-384K (64K) | 83.6 | **15.10** | 7.96 | 2.24 | **32.79** | 5.94 |
| 484K: 384-448K (64K) | 90.1 | **15.13** | 9.60 | 2.67 | **36.72** | 6.69 |

(The 484K run's buckets below 320K came out garbled - negative times: the device stamps of a 7-minute run wrap - so only the
late ones are quoted; they agree with the 224K run's shape. The MTP block is one more QSA layer with the same two costs.) The
rest of a pass (DeltaNet, experts, mixes) does not move with the position. So past the VRAM tier:

- **the K / V store** - `ns_q35_kv_store`, a work-item a half: into pinned host memory each 2-byte write is its own PCIe
  write, ~0.1 GB/s (4 MB a layer and pass took ~43 ms). Forced with `NS_Q4_KV_DEV_CELLS=16384` at 128K: 7.6 s a 32K bucket
  against 0.03 s from VRAM;
- **the attention reading host cells**: the row-blocked kernel (8 rows a work-group) reads its block's union of pools
  (~1,300-2,000) chunk by chunk, 32 cells, then the products - small dependent loads over PCIe. The same 128K forced to 16K
  VRAM cells: 12.6 s a bucket against 2.95 s;
- the indexer's pool scores grow with the context as they must (each row scores every pool: quadratic over the prompt, the
  arithmetic fixed for exactness) - 1.2 -> 1.9 s a bucket at 224K, 8-10 s a 64K bucket at 484K; the second part left.

`NS_Q4_SEL_STATS` (now also the union of a whole row group and its host part), 484K: a group (the 256 MB score block, 2,048
down to ~550 rows) picks 260-360K host (row, pool) pairs but only ~15-30K distinct host pools (p99 28,137, max 32,901 of
6,171 groups): each 8-row block re-read pools other blocks of the group had already pulled over the bus.

### What changed

| change | file | switch | numerics |
|---|---|---|---|
| a prompt pass's host-tier rows stored into an arena scratch laid out as the tier, then copied a key head at a time (4 device copies of up to 1 MB a layer) | engine `qsa_layer` | `NS_Q4_KV_HOST_COPY` (default **1**) | the same halves: bit for bit |
| a row group's host pools staged: mark the group's picked host pools (among each row's complete pools) and its incomplete pools, number them in pool order by a one-work-group scan, copy each once into a VRAM stage (a work-group a pool, many loads in flight); the row-blocked attention reads a staged cell from the stage through the map, an unstaged one (past the stage's room) from the host as before | silo `stage.cpp` (`ns_q4s_kv_stage`), `xattn.cpp` (`ns_q4s_sattn_xmx_rb_staged`: the kernel's `STG` template copy), engine (`Stage`, the session's sizing) | `NS_Q4_KV_STAGE_MIB` (default **256** = 32,768 pools; 0 off) | the same halves in the same order: bit for bit |
| prompt passes bucketed by position in the gpu profile; the group union in the selection stats | engine | `NS_Q4_PROFILE_SPAN`, `NS_Q4_SEL_STATS` | none |

The stage comes out of the VRAM tier's room: 178,148 -> 166,184 cells in VRAM on the B70's 1M session (VRAM free at the end
2.85 GiB either way). Forced host tier, B70: 32K with 4,096 VRAM cells pp 1,066 (round 8) -> 1,450 (store copy) -> 2,489 (store
copy + stage); with a 32 MiB stage that overflows (falls back to host reads per pool) 1,352 without the copy; 128K with 16,384
VRAM cells 1,051 -> 1,523 (stage) -> 2,264 (both; 2,386 with the whole prompt in VRAM). The same 128K profile with both: the store
0.06 s a bucket (was 7.6), the attention 3.40 + 0.38 staging (was 12.6; 2.95 from VRAM).

### Final: round 8 against this round (B70, GPU 0, the card's 1M session)

The full ladder (`r9lad.txt`): each prompt twice, base and new interleaved (base first in each pair), then the B65's rows
(`r9b65.txt`) after it. pp / tg of each run:

| prompt | base pp | new pp | base tg | new tg |
|---|---|---|---|---|
| chat (118) | 601.1 / 594.6 | 594.3 / 622.1 | 119.59 / 120.98 | 120.12 / 120.93 |
| code (119) | 589.7 / 603.6 | 599.8 / 624.9 | 154.80 / 156.17 | 155.65 / 156.73 |
| 8K (9,920) | 2622.8 / 2422.3 | 2646.9 / 2794.5 | 133.16 / 133.39 | 134.17 / 135.38 |
| 32K (41,646) | 2341.0 / 2351.7 | 2646.1 / 2647.4 | 129.22 / 129.53 | 131.58 / 130.68 |
| 128K (107,935) | 2188.4 / 2200.1 | 2412.4 / 2425.5 | 120.60 / 121.23 | 121.49 / 123.80 |
| 224K (224,270) | 1843.7 / 1837.1 (122 s) | **2149.7 / 2155.7** (104 s) | 97.46 / 97.78 | 97.41 / 97.49 |
| 484K (483,542) | 1061.4 / 1064.2 (455 s) | **1686.0 / 1704.1** (285 s) | 77.61 / 77.68 | 77.44 / 77.39 |

**The second run of a pair is ~10% faster whichever build it is** (the 8K-128K gains above are that, not this round: these
prompts never reach the host tier). Checked: 32K, four builds twice each in one window (`r9att.txt`: base, new, new with both
switches off, r9a) all 2,614-2,660; reversed pairs (`r9rev*.txt`, new first): 128K new 2,217.7 / base 2,422.6 - the mirror of
the ladder; 224K new **2,108.3** / base 1,885.7 (+12%); 484K new **1,682.9** (287 s) / base 1,077.4 (449 s) (+56%). So: **224K
+12-17%, 484K +56-60%; up to 128K and tg unchanged** (tg after the long prompts too: the decode passes take neither path).

B65 (GPU 1), the same session and env (`r9b65.txt`, base first in each pair):

| prompt | base pp | new pp | base tg | new tg |
|---|---|---|---|---|
| chat | 279.7 / 396.8 | 325.2 / 430.1 | 83.13 / 82.41 | 82.85 / 83.66 |
| 32K | 1290.6 / 1471.2 | 1309.6 / 1588.0 | 88.68 / 88.45 | 88.87 / 88.53 |
| 224K | 1098.2 / 1144.6 (204 / 196 s) | **1189.0 / 1277.9** (189 / 176 s) | 74.69 / 74.95 | 73.99 / 74.58 |

(The B65's chat / 32K differences are inside the order effect above; its 224K +8-12%. The B65 was not run reversed or at 484K.)

### Exactness

Greedy ids (md5 of `--gen-out`), base (`nsq4-dist-e`) against this round, every run above: **all equal** - B70 chat 62386824,
code 9c5a27a0, 8K ff5d18b5, 32K 7331c2cd, 128K fa3f34f7, 224K 75bc8d73, 484K 3027bfb8 (both ladder rounds and the reversed
pairs); B65 chat b94ea40d, 32K 8590db4e, 224K ab496fdc (both rounds). With the host tier forced at 32K
(`NS_Q4_KV_DEV_CELLS=4096`): round 8, the stage alone (256 and 32 MiB - the second overflows and mixes staged and host
reads), the store copy alone, both - all 7331c2cd. (Both changes read and write the same halves in the same order; the
row groups and 8-row blocks are untouched, so the attention's sums are the same statements.)

### What is left after round 9

- The indexer's pool scores: every prompt row scores every complete pool (4 heads x 128, float32, in order - the arithmetic
  the selection's exactness rests on), so they grow with the context: ~0.3 s of a 2,048-row pass at 450K. A faster
  bit-exact score kernel (the tiled one is 64 x 64 a work-group, scalar float) is the next prompt part; the top-k (4 reads
  of the row) is a third of it.
- The stage copies a group's host pools each layer (0.4-0.7 s of a 32K bucket with 16K VRAM cells); the copies of one layer
  could overlap the previous layer's work on a second queue.
- Decode past the VRAM tier (tg 77 after 484K against ~121 after 128K) reads its ~2K host cells a token over PCIe and its
  indexer scores grow; untouched here.

## Round 10: decode after long prompts (2026-12-10)

The model: `qwen4_qwen4_35b-a3b_q4kxl_qwen4-35b-a3b`. Build copy `~/src/nsbuild-q4` (target `/var/mnt/4TBSSD/nsq4-target`),
base = `nsq4-dist-r9d` (round 9 = main 87e3c477), steps `nsq4-dist-r10a` .. `-r10h`, this round's final `nsq4-dist-r10i`; work dir
`/var/mnt/4TBSSD/nsq4-work` (`batch10.sh` = `ladder.sh` under its own lock owner, lists `r10*.txt`, `mklad10.sh` the final lists,
outputs `out/R10*`). Every run: `--ctx 1048576`, greedy, `--ignore-eos`; "card env" = `NS_Q4_MTP=1 NS_Q4_MTP_DRAFTS=3`; pp =
prompt tokens / s, tg = generated tokens / s. On this box's B70 the 1M session keeps 225,320 cells in VRAM without the drafter
and 166,180 with it (one more QSA cache), so with the card env the 224K prompt already reaches the host tier.

### The decode profile (B70, `NS_Q4_PROFILE=gpu`: eager passes, device stamps, ms a pass)

Main = round 9. t = rows of the pass (1: no MTP; 2 and 4: MTP verify passes); "draft" = one drafter pass (one QSA layer).

| prompt, pass | whole | QSA | indexer scores | indexer top-k | attention |
|---|---|---|---|---|---|
| 32K, t=1 | 12.78 | 1.92 | 0.20 | 0.19 | 0.40 |
| 224K, t=1 (all in VRAM) | 14.81 | 4.04 | 1.74 | 0.70 | 0.42 |
| 484K, t=1 | 18.12 | 7.31 | **3.61** | **1.33** | 0.99 |
| 224K, t=2 | 21.11 | 7.11 | 3.01 | 0.71 | 1.60 |
| 224K, t=4 | 27.73 | 9.73 | 3.53 | 0.71 | 2.89 |
| 484K, t=2 | 25.88 | 11.75 | **6.11** | 1.34 | 2.51 |
| 484K, t=4 | 33.91 | 15.57 | **6.95** | 1.36 | **4.66** |
| 484K, draft | 1.27 | - | 0.36 | 0.14 | 0.11 |

Graphed tg without MTP (256 generated): 224K 68.2, 484K 56.7 (32K ~79). So **past ~100K the indexer is most of the
slowdown, not PCIe**: each token scores every complete pool of every QSA layer (121K pools at 484K: 31 MB of pooled keys a
layer) and the one-pool score kernel read a query value from local memory for each of its 512 products a pool and row
(~80-150 GB/s of keys; a verify pass's rows multiplied it); the top-k ran one work-group a row over the whole row four times.
The host reads show in the attention: 0.4 ms from VRAM, 1.0 at 484K for one row, 4.7 for a 4-row verify pass.

**Pick churn** (`NS_Q4_PICK_STATS`, 484K, 128 generated): a decode row picks 222 host pools a layer (290 from the VRAM tier;
with the card env's smaller tier 302 / 210). Of the host picks, 50-53% were picked by the same layer the row before, 8-9% two
rows before, 7% 3-4, 10% 5-16, 5-6% 17-64, ~1% 65-256, and **15-17% never before** (the first row's included); the last 16 rows'
picks are ~1,200-1,500 distinct host pools a layer, the last 64 rows' 2,500-3,200. So a cache of a few thousand pools a layer
serves ~85% of the host picks.

### What changed

| change | file | switch | numerics |
|---|---|---|---|
| a few-row pass's scores: the work-group's pools' keys copied into local memory 32 inputs at a time in whole 64 B lines, the query values held in registers (a lane input i0 + lane of each row and head) and taken by a sub-group broadcast of a constant lane; one pool a work-item | silo `idx.cpp` `ns_q4s_idx_score_dec4` (and the steps `dec2`: P pools a work-item, `dec3`: + staged keys) | `NS_Q4_IDX_DEC` (default **4**; 1 = before), `NS_Q4_IDX_DEC_P` | **bit for bit**: each (row, pool, head) sum one work-item's over the inputs in order, the same statement (`NS_Q4_IDX_VERIFY` with eager passes: 0 scores differ, every launch, dec2 / dec3 / dec4) |
| a few-row pass's top-k over many work-groups: the first digit's histogram by many (global atomics), every work-group finds the digit's bin and lists its share's keys above it ("sure") and in it (candidates); one work-group a row does the last two digits over the candidates, marks the selection in a bitmap of the row's positions and reads it out in order; the histograms in a session buffer kept zero; the old way when the candidates overflow | silo `idx.cpp` `ns_q4s_topk_dec` | `NS_Q4_TOPK_DEC` (default **1**) from `NS_Q4_TOPK_DEC_MIN` (8192) pools | **the same selection** (the K-th key and the ties rule fix the set, the bitmap the order; `NS_Q4_TOPK_VERIFY`: 0 ids differ, 563 + 200 launches at 8K and the host-tier 32K) |
| a VRAM cache of each main QSA layer's picked host pools for decode / verify passes: a one-work-group kernel looks each committed host pick up in the layer's map (hit: stamped), gives the misses slots in ring order (slots this pass uses skipped) and rewrites the picks (slot = flag + index); a copy kernel brings only the misses over PCIe; the split attention reads a cached pool from its slot. The slots are the stage's (256 MiB = 2,978 pools a layer; prompt passes, the stage's users, leave the cache to be cleared); pools with cells at or after the pass's first position are never cached, so a rolled-back verify row is never in it; positions going back clear it | silo `dcache.cpp` (`ns_q4s_dc_prepare`, `ns_q4s_dc_copy`), `attn.cpp` (`ns_q4s_sattn_split_dc`: `attend_cells<HG, DC>`), engine (`DcState`, `dc_begin`, graphs keyed with `G_DC`) | `NS_Q4_KV_DCACHE` (default **1**) | **bit for bit**: the same halves in the same order |
| the prompt pass's blocked scores with the query values in registers (sub-group broadcasts) instead of local memory | silo `idx.cpp` `ns_q4s_idx_score_tiled2` | `NS_Q4_IDX_TILED2` (default **1**) | **bit for bit** (`NS_Q4_IDX_VERIFY`: 0 differ, 200 launches) |
| pick reuse statistics | engine | `NS_Q4_PICK_STATS` | none (read-backs, no graphs) |

### The score kernels (B70, 484K, card env, eager; ms a pass)

| kernel | t=2 | t=3 | t=4 | draft (one layer) |
|---|---|---|---|---|
| round 9 (one pool a work-item) | 6.11 | 6.88 | 6.95 | 0.360 |
| dec2, P 4 / 4 / 2 | 2.05 | 2.11 | 1.37 | 0.165 |
| dec2, P 1 | 0.96 | 1.11 | 1.27 | 0.066 |
| dec3 (staged keys), P 1 | 0.93 | 1.13 | 1.40 | 0.069 |
| **dec4 (staged keys + query registers), P 1** | **0.72** | **0.78** | **0.84** | **0.064** |

(One row without MTP: round 9 3.61 ms, dec2 P 4 1.47, dec3 P 4 0.93; dec4 P 1 is ~0.064 a layer.) A pool a work-item wins
everywhere: more work-items to hide the key reads; dec2 P 4 at 4 rows (64 sums a lane) spilled and ran 9.3 ms at 224K.

### The decode profile after (this round's final, `nsq4-dist-r10i`; the same runs as the first table)

| prompt, pass | whole | QSA | indexer scores | indexer top-k | attention |
|---|---|---|---|---|---|
| 224K, t=1 | 14.81 -> **13.53** | 4.04 -> 2.26 | 1.74 -> 0.34 | 0.70 -> 0.38 | 0.42 -> 0.41 |
| 484K, t=1 | 18.12 -> **13.77** | 7.31 -> 3.10 | 3.61 -> 0.65 | 1.33 -> 0.39 | 0.99 -> 0.72 |
| 484K, t=2 | 25.88 -> **17.67** | 11.75 -> 4.06 | 6.11 -> 0.72 | 1.34 -> 0.40 | 2.51 -> 1.18 |
| 484K, t=3 | 29.57 -> **19.82** | 13.92 -> 4.67 | 6.88 -> 0.78 | 1.37 -> 0.41 | 3.53 -> 1.41 |
| 484K, t=4 | 33.91 -> **23.47** | 15.57 -> 5.73 | 6.95 -> 0.84 | 1.36 -> 0.43 | 4.66 -> 1.92 |
| 484K, draft | 1.27 -> 0.90 | - | 0.36 -> 0.065 | 0.14 -> 0.040 | 0.11 -> 0.11 |

(The attention here includes the cache's two kernels; a 4-row verify pass at 8K was 20.5 ms in round 8, so a verify pass after
484K now costs ~15% more than after 8K, against ~65% before.) The prompt side of the same runs, the whole prompt's seconds by
part: 224K indexer scores 8.16 -> 3.95 s; 484K 28.1 -> 15.3 s, with its top-k 10.7 s, attention 31.3 s and stage 14.4 s.

### Final: round 9 against this round (B70, GPU 0, the card's 1M session, card env)

The full ladder (`r10lad.txt`): each prompt twice, base (`nsq4-dist-r9d`) and new (`nsq4-dist-r10i`) interleaved, base first
in each pair; generated: chat 200, code 300, 8K / 32K 256, 128K / 224K / 484K 512 (so the long rows' tg is over 512 tokens:
round 9's 128-token figures were lower, e.g. 484K 77). pp / tg of each run, drafts accepted / made of one run:

| prompt | base pp | new pp | base tg | new tg | drafts |
|---|---|---|---|---|---|
| chat (118) | 683.0 / 635.3 | 684.7 / 641.8 | 123.27 / 121.99 | 124.10 / 123.40 | 109/146 both |
| code (119) | 626.3 / 671.6 | 716.9 / 682.4 | 154.75 / 157.41 | 159.48 / 159.23 | 207/230 both |
| 8K (9,920) | 2826.2 / 2810.4 | 2837.6 / 2849.5 | 134.27 / 133.77 | 135.97 / 135.71 | 158/194 both |
| 32K (41,646) | 2334.3 / 2430.6 | 2413.3 / 2584.3 | 130.16 / 130.40 | 132.26 / 131.55 | 157/193 both |
| 128K (107,935) | 2164.6 / 2266.0 | 2263.1 / 2447.8 | 121.32 / 121.76 | **131.88 / 132.20** | 316/378 both |
| 224K (224,270) | 2032.7 / 2105.1 | **2162.0 / 2266.6** | 101.73 / 101.83 | **125.56 / 127.04** | 315/372 both |
| 484K (483,542) | 1668.1 / 1682.4 (290 / 287 s) | **1825.4 / 1833.1** (265 / 264 s) | 86.96 / 87.09 | **126.71 / 126.87** | 330/376 both |

Reversed pairs (`r10rev.txt`, new first): 128K new pp 2434.8 tg 132.29 / base 2496.0, 121.78; 224K new 2160.4, 125.89 /
base 2262.5, 101.86; 484K new 1707.8 (283 s), 126.78 / base 1829.9 (264 s), 87.78. **pp: the order effect again dominates**
(the second run of a pair is 5-9% faster whichever build it is). Compared at the same place in a pair - first runs: 224K
base 2033 / 2105 against new 2160 (+3-6%), 484K base 1668 / 1682 against new 1708 (+2%); second runs: 224K new 2162 / 2267
against base 2262, 484K new 1825 / 1833 against base 1830 (+0%) - **pp is unchanged to +4% at 224K-484K** (the prompt's
indexer scores, `NS_Q4_IDX_TILED2`, are ~4 s of a 95 s 224K prompt fewer by the profile; the rest of the pass hides it in this
noise) and unchanged below. **tg (no order effect): chat / code / 8K / 32K +0.5-2% (run-to-run noise), 128K +9%, 224K +24%,
484K +46%** - tg after 484K is now within 4% of tg after 128K (round 9: 87 against 121).

Without MTP (`r10nomtp.txt`, one run each, base first - pp with the order effect): 32K tg 79.36 -> 79.92 (pp 2765 -> 2786),
224K **67.73 -> 79.69** (pp 2268 -> 2399), 484K **56.95 -> 74.82** (pp 1859 -> 2014). Without MTP tg is now flat from 32K to
224K and 6% lower at 484K (round 9: -15% and -28%).

B65 (GPU 1), the same session and env (`r10b65.txt`, base first in each pair, after the B70's runs):

| prompt | base pp | new pp | base tg | new tg | drafts |
|---|---|---|---|---|---|
| chat | 437.3 / 405.9 | 456.8 / 417.2 | 83.26 / 83.29 | 84.83 / 84.43 | 99/159 both |
| 32K | 1590.7 / 1572.2 | 1607.8 / 1593.5 | 94.14 / 94.28 | **97.13 / 97.39** | 160/195 both |
| 224K | 1264.9 / 1261.1 (177 / 178 s) | 1328.0 / 1341.9 (169 / 167 s) | 76.02 / 75.90 | **94.16 / 94.39** | 318/380 both |

(B65: tg +2% chat, +3% 32K, +24% 224K; its pp +1-6% inside the order effect. Not run at 484K.)

### Exactness

Greedy ids (md5 of `--gen-out`), base (`nsq4-dist-r9d`) against this round, every run above: **all equal** - B70 chat
62386824, code 9c5a27a0, 8K f637d47f, 32K da63521d, 128K a2ae671d, 224K 66f11bac, 484K 5cfd34b1 (both ladder rounds and the
reversed pairs: 256 / 512 generated, so not round 9's 128-token md5s); without MTP 32K / 224K / 484K the same md5s as with it;
B65 chat b94ea40d, 32K cffc9d42, 224K c23d1c38. The host tier forced at 32K (`NS_Q4_KV_DEV_CELLS=4096`, 128 generated, the
cache serving nearly every pick): round 9 with MTP, this round with MTP, without MTP and with `NS_Q4_KV_DCACHE=0` - all
7331c2cd (round 9's 32K md5), on the final build and on the step `-r10d`; tg there 106.8 (round 9) / 108.0 (cache off) /
**123.1** (cache on), the cache's own gain (+14%) where nearly every pick is a host cell. Kernel checks with eager passes: `NS_Q4_IDX_VERIFY` (dec2, dec3, dec4 against the one-pool
kernel at every decode / verify launch, tiled2 against the engine's kernel at every prompt launch: 0 scores differ) and
`NS_Q4_TOPK_VERIFY` (the many-work-group top-k against the shared kernel, 8K and the forced host tier at 32K: 0 ids differ).

### Not done, not kept

- **Stretch: the stage copy overlapped with the previous layer** (round 9's `ns_q4s_kv_stage`): not built. It needs a second
  queue and events through the engine's single in-order queue. The 484K prompt's profile above puts the stage at 14.4 s of
  ~264 s (5%) - the bound on what overlapping could save.
- The steps `dec2` / `dec3` stay as options (`NS_Q4_IDX_DEC=2/3`); dec4 is faster at every row count measured.
- The prompt's top-k (one work-group a row, 10.7 s of the 484K prompt) was not touched; the many-work-group decode top-k is
  for passes of up to 8 rows.
- Not measured: the B65 at 484K and reversed on the B65; DFlash verify passes with the cache (they take the same few-row path
  and the same rules, but were not run); a session reused with a shorter prompt (positions going back clear the cache: by
  construction, no test of it beyond the code path).

### What is left after round 10

- A decode row's attention past the tier is 0.72 ms against 0.41 in VRAM (the cache's two launches and the 15% new pools a
  token); a 4-row verify pass's attention 1.9 ms against 1.06 at 8K, which also grows in VRAM alone (224K, all cells on the
  card: 2.9 ms in round 9) - the scattered picks, not PCIe.
- The prompt past ~200K: attention, the stage and the top-k (above) are now its long-context parts.

## Round 11: copy drafts and wide verify passes (2026-12-25)

The model: `qwen4_qwen4_35b-a3b_q4kxl_qwen4-35b-a3b`. Build copy `~/src/nextsycl-mgr3` (baseline = main 07f53d5b's
`dist/nextsycl-q4base` + `silo-q4base/`), scripts `~/src/q4r11-{build,silo,locked,run}.sh`, work dir
`/var/mnt/4TBSSD/q4r11-work` (`prize.sh` step 1, `t1.sh`..`t4.sh` the checks, `bench/` the server A/B: `run.sh`, `ask.py`,
`ab.sh`, `table.py`, `mktasks.py`; prompts in `prompts/`, outputs `out/<tag>/`, `bench/results.jsonl`, `bench/text-*.txt`).
The idea is the museglimmer engine's echo (docs/ports/muse-glimmer-1.5.md, round 3; Sneo's, MIT): when the answer
repeats the conversation - an edited file, a quoted passage - the continuation of the earlier copy is a draft that costs
no drafter pass, and a long one is worth a wide verify pass. pp = prompt tokens / s, tg = generated tokens / s.

### Step 1: the prize

The baseline with the card's env (MTP, 3 drafts, the stop), greedy, `llm generate`; the Muse bench's tasks (a 900-token
edit of a 93-line Python file - "rename the class, add a method, reply with the whole file" -, code, prose, Q&A, a 12K
document question) and the Qwen4 rounds' kinds (chat, Chinese chat, Rust code, summaries of a 16K and a 61K document).
"copy >= 16": the share of generated positions whose next 16 tokens are somewhere in the context before them, verbatim;
"in runs": tokens inside maximal verbatim runs of at least 8 / 16 / 32 (`prize.py`).

| task | prompt | generated | copy >= 16 | copy >= 32 | in runs >= 8 / 16 / 32 | MTP tokens a step | tg |
|---|---|---|---|---|---|---|---|
| edit (900) | 898 | 885 | 84.6% | 77.3% | 824 / 824 / 780 | 3.86 | 174.3 |
| long (12K doc question) | 12,386 | 256 | 10.2% | 0 | 144 / 79 / 0 | 2.93 | 144.9 |
| code (Python) | 83 | 256 | 0 | 0 | 30 / 0 / 0 | 2.68 | 134.7 |
| Rust code | 94 | 300 | 0 | 0 | 29 / 0 / 0 | 2.99 | 149.0 |
| 16K summary | 15,821 | 256 | 0 | 0 | 43 / 0 / 0 | 2.68 | 136.1 |
| 61K summary | 61,478 | 256 | 0 | 0 | 68 / 0 / 0 | 2.38 | 123.8 |
| prose, Q&A, chat, zh | 47-110 | 200-256 | 0 | 0 | 0 | 1.89-2.35 | 106-121 |

The echo's next-token guess at every position with the true prefix (2,066 guesses over these texts, `calib.py`), right
by its match's length (`echo::chance`): 2 tokens 41% when its votes agree (9% when they do not), 3 65%, 4-5 72-93%, 6-11
80-100%, 12-23 98-100%, 24+ 99.6-100% (677 guesses, nearly all the edit's).

What a verify pass costs today (B70, the 16K document, eager passes, device stamps; 13-32 rows run the prompt path today:
not row-invariant, so the last columns are only the bound a copy chain had to beat):

| rows | 1 | 2 | 3 | 4 | 8 | 13 (prompt path) | 16 (prompt path, mean of a 16-row-chunk prompt) | 32 (the same) |
|---|---|---|---|---|---|---|---|---|
| ms | 12.04 | 14.85 | 17.66 | 20.30 | 31.18 | 57.0 | 64.3 | 75.8 |

At 8 rows: routed experts 9.97 ms (+1.1 a row: each row reads its own 8 experts), DeltaNet 5.16, QSA 4.11, the mixes
3.71, the routers 1.98 - the step-1 expectation of +2.7 ms a row past 8 with today's few-row kernels held (below).
A replay of the logged texts under a planner (`sim.py`: per step the better of MTP's measured chain and an echo chain cut
where its expected tokens a millisecond are most) gave the edit +35% with 8-row passes, +48-52% with 16 / 32 rows at
+2.7 ms a row, and +80-150% if wide rows cost 0.8-1.2 ms; the other tasks within +-2% with a calibrated chance (an
uncalibrated echo - any chain of 4 - lost 15-60% on them).

### What changed

| change | file | switch | numerics |
|---|---|---|---|
| copy drafts: the decoder indexes its conversation (the server's `set_context`: prompt + committed tokens; a bigram index, 4 bytes a token and a map entry a distinct pair), a step asks the echo for a chain of guesses (each of the latest 64 earlier places of the last pair votes for its follower by its match length squared, up to 32 back) | `echo.rs`, engine `Decoder`, lib `set_context` / `drafts` | `NS_Q4_ECHO` (default 1 with `NS_Q4_MTP=1`) | none: the verify pass decides every token (greedy: the argmax; a temperature: draw-and-match with the sampler's own draws, one a committed token, as the drafter's) |
| the planner: per step the drafter's chain or a copy chain cut where its expected tokens a millisecond are most - each guess's chance by its match length and share (`echo::chance`, the step-1 calibration), a pass's time from a table (round 11's B70 passes) scaled by the card's measured speed (the drafter's steps until copy steps are measured; steps that recorded a graph left out), against this conversation's measured drafter tokens a step / step time; the chances scaled by the echo's record in the conversation (each step's chain against the tokens it committed, copy step or not: (right + 3) / (claimed + 3)); a copy chain needs a 1.4 margin (1.15 once the echo has been right 16+ times and as often as claimed), a first guess at least 0.8 likely, at most 4 guesses + 2 for each right one so far, and pays 30% more for a size whose verify graph is not recorded yet; sizes 2-8, 10, 12, 16, 20, 24, 32 | engine `plan_copy`, `copy_ms`, `step` | `NS_Q4_ECHO_ROWS` (32), `NS_Q4_ECHO_FIX` (timing), `NS_Q4_STEPLOG` | none |
| wide verify passes (more rows than the drafter's snapshots, up to 32): the few-row path's launches that take 8 rows at most run 8 rows at a time - the shared `ns_mmvq`, the silo's `q80_multi`, the indexer scores / top-k / split attention in groups of 8 with the recorded positions offset to each group's first row; the router's and indexer's one-row oneMKL products a row at a time as before | engine `few`, `wide_mode`, `mmvq_at`, `mm_many`, `qsa_layer` | (with `NS_Q4_ECHO`) | **bit for bit** a one-row pass a row (a column's sums do not depend on the others) |
| a wide pass's rollback: each DeltaNet layer's state and convolution history before the pass kept with the pass's scan inputs (q, k, v, decay, beta) and convolution inputs - a rollback to row k restores the state and scans rows 0..k-1 again with the same kernel (the state after row k-1 the pass's, bit for bit), the history from the inputs; the engram history from the pass's rows; 0.16 GiB a session | engine `WideGdn`, `gdn_layer`, `ple_block`, `mtp_rollback` | - | bit for bit |
| the indexer ring after a rollback of a pass of 5+ rows: row r + 4 takes row r's ring slot (the open pool's cells), so a rollback to fewer rows left the later row's raw key there - the rows' keys are kept and put back. This was the "7 drafts are not exact" of round 8: 4-7 MTP drafts are exact now | engine `qsa_layer` (`Cache::vk`), `mtp_rollback` | - | fixes an exactness bug of 5-8-row passes |
| verify passes from `forward_rows` (2..32 rows with every row's logits, the drafter loaded) and `rollback` into them: `nextsycl llm spec-check --rows R` runs on qwen4 | engine `forward_rows`, `rollback`, `verify_rows`; lib `max_verify` | - | - |
| copy passes recorded as graphs of their own (no draft before them: the drafter's rows from p0), graph kinds as u16, 48 recordings kept (16 thrashed with the copy sizes) | engine `verify_graphed`, `mtp_follow`, `GRAPHS_KEPT` | - | bit for bit |
| a recorded pass at a temperature reads a row's logits when its token is drawn (a 32-row pass kept 12 rows deep reads 12 MB, not 32) | engine `Rows::Card` | - | none |
| the head (Q6_K) of a wide pass 16 columns a launch: the shared wide Q6_K kernel copied (`ns_q4s_q6k_cols`); `ns_q4s_q80_multi` takes up to 16 columns (off by default: no gain) | silo `fuse.cpp` | `NS_Q4_WIDE_PROD` (1: Q6_K; 2: + Q8_0) | bit for bit (`NS_Q4_WIDE_VERIFY`) |
| a wide pass's routed experts over the union of its rows' experts: a table of entries of up to 16 slots made on the card, each entry's weights decoded once a chunk of 4 columns | silo `moe.cpp` (`union_index_w`, `ns_q4s_experts_union_w`; the old union templated) | `NS_Q4_MOE_UNION_W` (from 16 rows) | bit for bit (`NS_Q4_WIDE_VERIFY`) |

### A wide pass by part (B70, edit, eager passes, device stamps, ms a pass; `NS_Q4_ECHO_FIX` 16 / 32)

| part | 4 rows (MTP) | 16 rows | 32 rows | 32 rows, union | a row past 4 |
|---|---|---|---|---|---|
| routed experts | 5.62 | 18.51 | 35.35 | 30.99 | +1.07 (union +0.91) |
| DeltaNet | 3.73 | 7.92 | 14.46 | 14.47 | +0.38 |
| QSA | 2.45 | 6.18 | 11.68 | 11.68 | +0.33 |
| hyper-connection mixes | 2.41 | 5.64 | 10.23 | 10.23 | +0.28 |
| routers + ids | 1.18 | 3.44 | 6.42 | 6.42 | +0.19 |
| shared expert | 0.92 | 2.43 | 4.39 | 4.39 | +0.12 |
| head (16 columns a launch) | 0.86 | 2.42 (2.24) | 4.81 (4.27) | 4.27 | +0.14 |
| the MTP block's rows | 0.55 | 1.54 | 2.84 | 2.84 | +0.08 |
| **whole pass** | **20.17** | **50.90** | **94.48** | **~89** | **+2.6** |

A 32-row pass costs 4.7 one-row passes and keeps up to 32 tokens; the experts (each row its own 8 of 256) are a third of it.
Tried on the way: the Q8_0 products 16 columns a launch (DeltaNet 7.92 -> 7.85 ms at 16 rows, the mixes 5.64 -> 6.68: their
260-row matrices make 65 work-groups) - off; the union with 16 columns a lane at once (16 rows 18.5 -> 29.4 ms, 32 rows 35.4
-> 45.6: its accumulators and column pointers left the registers) - replaced by 4 at a time; entries of 4 slots (32 rows
31.7 ms) - no better than 16.

### Speed: the baseline against this round (B70, GPU 0)

`bench/ab.sh`: a server a build (`llm serve --ctx 1048576 --parallel 1`, the card's env `NS_Q4_MTP=1 NS_Q4_MTP_DRAFTS=3`),
the tasks at t0 (code / edit / prose / Q&A / long = the Muse bench's five at 256 tokens; edit900 the 900-token edit; chat,
zh 200; Rust code 300; doc8k / doc32k / doc110k summaries of 15,821 / 61,478 / 107,471 tokens, 256), then edit900 at t1
(top_p 0.95, seeds 7 / 8 / 9), interleaved: round 18 the baseline first, round 19 this round first (the final build,
5758c6ef). tg (round 18 / round 19):

| task | baseline | this round | gain (means) | this round's drafts accepted / made (MTP + copy) |
|---|---|---|---|---|
| **edit900** | 174.9 / 174.2 | **260.9 / 261.7** | **+49.9%** | 815 / 873 |
| **edit (256)** | 176.2 / 175.5 | **252.9 / 253.1** | **+43.9%** | 246 / 250 |
| **edit900 t1, seed 7** | 162.1 / 162.8 | **233.8 / 236.9** | +44.9% | 816 |
| **edit900 t1, seed 8** | 162.7 / 162.6 | **201.8 / 202.4** | +24.2% | 802 |
| **edit900 t1, seed 9** | 162.1 / 162.8 | **249.5 / 249.6** | +53.6% | 816 |
| code (Python) | 149.3 / 147.3 | 148.2 / 148.3 | 0.0% | 168 / 192 |
| prose | 108.6 / 109.3 | 111.5 / 112.3 | +2.7% | 120 / 191 |
| Q&A | 124.8 / 125.4 | 126.3 / 126.7 | +1.1% | 147 / 210 |
| long (12K question) | 148.2 / 148.5 | 148.8 / 148.9 | +0.3% | 173 / 189 |
| chat | 114.8 / 113.8 | 117.0 / 117.4 | +2.5% | 101 / 149 |
| zh | 110.8 / 111.3 | 112.6 / 112.5 | +1.4% | 106 / 150 |
| Rust code | 148.3 / 149.6 | 150.4 / 151.8 | +1.4% | 199 / 234 |
| doc8k (16K) | 132.7 / 134.2 | 133.3 / 133.4 | -0.1% | 160 / 194 |
| doc32k (61K) | 118.3 / 117.0 | 117.1 / 117.5 | -0.6% | 139 / 185 |
| doc110k (107K) | 118.9 / 118.9 | 119.2 / 119.0 | +0.2% | 142 / 184 |

Rounds 6-7 (the build before the card-speed scaling, the same tasks) agree within 1% on every row (edit900 261.7 / 261.9,
code 148.5 / 148.3, doc32k 117.6 / 116.9). pp is unchanged: the prompt path is untouched, and the runs' pp moves 3-10%
with their place in a pair, as rounds 9-10 found (doc110k 2,336 / 2,238 against 2,404 / 2,379). Rounds 3-4 ran a third
server, this round's build with `NS_Q4_ECHO=0`: its tg is this round's on the tasks without copies (prose 111.1 / 114.8,
chat 116.5 / 118.7) and the baseline's on the edits (176.0 / 175.6) - the +1-3% on the short tasks is not the echo but the
graphs kept (48 recordings, not 16: the baseline re-recorded its decode / draft / verify graphs). Those rounds' planner (a
1.2 margin, no record) lost 5.5% on code and 3.5% on doc32k (12-row copy chains whose first or second guess failed); the
echo's record, the chain's ramp and the 1.4 margin took that out.

Where the edit's time goes (`NS_Q4_STEPLOG`, `llm generate`, an earlier planner): 61 copy steps of 12-18 rows kept 731 of
752 guesses (13 tokens a step at 45-60 ms), 14 MTP steps at the file's edit points (3.9 tokens at ~22 ms); the copy steps'
time is 1.0-1.3 x the cost table (a size's first use records its graph).

### The B65 (GPU 1)

The same bench, the main rows (no doc110k), rounds 20 (baseline first) / 21 (this round first), tg:

| task | baseline | this round | gain |
|---|---|---|---|
| **edit900** | 128.2 / 127.7 | **175.5 / 174.7** | **+36.8%** |
| **edit (256)** | 129.1 / 129.1 | **171.0 / 172.1** | **+33.0%** |
| edit900 t1, seeds 7 / 8 / 9 | 121.1 / 120.8 / 121.3, 121.3 / 121.2 / 121.8 | 135.9 / 168.5 / 164.1, 135.9 / 168.4 / 164.1 | +12% / +39% / +35% |
| code (Python) | 107.8 / 108.1 | 108.1 / 108.3 | +0.2% |
| chat | 79.8 / 79.3 | 81.0 / 81.4 | +1.9% |
| zh | 93.3 / 93.5 | 94.4 / 94.6 | +1.2% |
| Rust code | 109.0 / 108.8 | 109.2 / 109.7 | +0.5% |
| doc8k | 99.3 / 99.3 | 99.1 / 99.4 | 0.0% |
| doc32k | 95.8 / 95.9 | 95.4 / 96.8 | +0.3% |

A copy step costs the B65 ~1.7 x the B70's where a drafter step costs ~1.4 x (fewer Xe cores for the wide passes), so the
copy costs are scaled by the card's measured speed (the B70's table x the drafter steps' measured ratio until copy steps
are measured, steps that recorded a graph left out) - with the B70's table as it was, the B65 lost 3% on code (copy steps
that only looked cheap) - and a proven echo needs a 1.15 margin, not 1.4 (with 1.4 everywhere the B65's edit900 gained only
13%: its copy steps' rate is ~1.4 x the drafter's there). Greedy texts: 9 of 11 the baseline's bytes in both rounds - all
t0 tasks and t1 seed 7; seeds 8 / 9 move with the shared stream as on the B70 (below).

### Exactness

- **`nextsycl llm spec-check --rows R`** (the edit prompt, 40-48 greedy tokens one at a time as the reference, then every
  offset's R-row verify pass rolled back to its first row, every row's logits compared): R = 4, 6, 8, 12, 16, 32 - **0 rows
  with any difference** (worst max|diff| / max|ref| 0.00e0) at each width (180, 258, 328, 444, 528, 544 rows); again with
  the wide kernels and `NS_Q4_WIDE_VERIFY` at 12 / 16 / 32 rows (348 / 400 / 288 rows: 0 differ), with the union of 4
  columns a lane at 16 and 32 rows (400 / 288 rows: 0 differ).
- **Kernel checks** (`NS_Q4_WIDE_VERIFY=1`, eager passes): every wide product (16-column Q8_0 `q80_multi`, `q6k_cols`) and
  every union of experts (gate, up, down) against the 8-column / per-slot kernels on the same inputs: 5,858 + 5,050 + 1,818 +
  2,025 + 729 comparisons, **0 outputs differ**.
- **Greedy texts**: every server A/B round - B70 rounds 1-7 and 18-19 (12 tasks at t0), B65 rounds 8-9 and 20-21 (8 tasks)
  - the same bytes as the baseline's for every t0 task (`table.py`; also this round's build with `NS_Q4_ECHO=0`); every `llm generate` pair in the checks (edit, code,
  chat, 16K / 61K summaries: the same ids, md5 per run); the 400-token copy runs at fixed 16 / 32 rows the same ids with the
  wide kernels on and off.
- **Temperature 1**: `llm generate --temp 1 --seed 7/8/9` (each run its own seeded draws) on the 900-token edit: the same
  ids as the baseline's at every seed (90daf48e, c2cc508e, 7b518c15). In the server bench the t1 texts of seeds 8 and 9
  differ: the server draws every request's tokens from one stream, and a step that returns more tokens than the request
  wants still spent their draws - a 32-row copy step overshoots `max_tokens` by up to 31 draws where the drafter's by 3, so
  the next request starts at another point of the stream (the baseline's MTP already differs from plain decoding that way;
  seed 7, the first request after the warm-up, is the same text). The acceptance rule is unchanged (draw-and-match, one draw
  a committed token).
- **4-7 MTP drafts** (5-8-row passes), round 8's open "not exact": the cause was the indexer ring (a later row's raw key in
  a kept cell's slot); spec-check at 6 and 8 rows passes now. They still do not pay; the card keeps 3.

### Tried and dropped

- An uncalibrated echo (any chain of 4+ guesses verified): the replay of step 1 lost 15-60% on every task but the edit.
- The planner without the echo's record (rounds 1-4: chances from the calibration alone, a 1.1-1.2 margin): -4% on the 16K
  summary, -5.5% on the Python code task, -3.5% on the 61K summary (a vote of a 6+-token match whose first or second guess
  failed, at 7-12 rows). A 0.8 charge for an unrecorded size: the edit fell back to 181 (every 256 positions a size records
  again below 2,048 tokens).
- The Q8_0 products 16 columns a launch, the union of experts 16 columns a lane (numbers in the table above); entries of 4
  slots for the union.
- A copy chain grown from the drafter's guesses (MTP's chain then the echo past it): not built - in the edit the drafter
  already keeps 3.86 of 4 rows, the copy chain is what is long.

### Repeated requests: the server's 32K session kept its K / V in pinned host memory

Production (one `llm serve` with the card's `ctx` `1048576,32768`: two sessions; `NS_Q4_MTP_DRAFTS=2` from the registry)
ran the first edit after the load at tg 258 and every later one at ~188, fresh prompts too. Not the planner: the server's
`pick_slot` takes the session holding the prompt's prefix, else the smallest - the first edit went to the 1M session (empty,
so a prefix of every prompt), every later request to the 32K one - and that session had no VRAM at all for its K / V. The
1M session is two-tier and left only `NS_Q4_KV_RESERVE_GIB` (1 GiB) of the card beside the spare "for another session";
round 11's room for wide verify passes (each DeltaNet layer's state, history and scan inputs) took the 32K session's
states + K / V past it, so `session` made it host-resident with fewer than 4,096 cells' room: all 32,768 cells in pinned
host memory, every pass reading its selected cells over PCIe - a wide pass once a row. The round's bench never saw it
(`--parallel 1`: one 1M session).

The step log of one server, round 11's build, B70, 2 drafts (`q4fix-work/steplog-r11d2-1.txt`), same planner choices on
both edits (11 / 10 / 15 copy steps of 10 / 24 / 32 rows): those steps 38.4 / 76.5 / 99.6 ms on the 1M session, 48.6 /
105.5 / 151.2 ms on the 32K one (+1.0-1.6 ms a row: each row's ~900-1,800 cells x 11 layers x 2 KB read over PCIe),
the drafter's 3-row steps 22.1 -> 23.0 ms. With 3 drafts the copy-speed scaling then shortened the chains (16 / 32 rows
-> 20 / 24 / 32): it followed the slower passes, it did not cause them. The B65 the same (copy steps 57 / 118 / 154 -> 66
/ 148 / 208 ms).

The fix (`kv_reserve`): a two-tier session leaves the larger of the floor and what the rest of the load's plan needs -
`LoadOptions.kv` (the server's sessions' cells in all) less the live sessions' cells, as one more session: its states,
room for wide passes, pooled keys, K / V and top-k scratch, + 128 MiB - when that fits the card beside it (a second 1M
session would not: the floor). The engine logs every session's tiers. B70: the 1M session keeps 152,172 cells' K / V in
VRAM (2 drafts; 146,324 with 3) and leaves 1.17 GiB (1.23), the 32K session is all in VRAM.

One server a build, the production order (greedy; `q4fix-work/ab.sh`, `seq.py`), tg round 1 / round 2 (round 1 round
11's build first, round 2 the fix first; the first server of a round loads a cold page cache and decodes ~3-5% slower
everywhere - the engram rows are read from the file - so round 2's fix at 2 drafts is low on the short tasks):

| B70 | chat | edit900 | edit900 | code | zh | edit900 | edit900, first line changed | another change |
|---|---|---|---|---|---|---|---|---|
| round 11, 2 drafts | 112.1 / 115.2 | 254.1 / 258.8 | **184.1 / 183.9** | 137.2 / 139.8 | 108.1 / 111.2 | **188.4 / 188.2** | **191.7 / 191.5** | **187.5 / 187.2** |
| fix, 2 drafts | 118.9 / 111.1 | 258.5 / 256.1 | **258.4 / 257.1** | 140.5 / 133.8 | 113.7 / 108.5 | **266.1 / 265.7** | **262.2 / 261.4** | **265.3 / 264.7** |
| round 11, 3 drafts | 112.9 / 110.6 | 259.4 / 258.8 | **190.6 / 190.6** | 145.4 / 141.8 | 110.5 / 108.5 | **189.7 / 189.7** | **196.2 / 196.0** | **191.4 / 191.5** |
| fix, 3 drafts | 116.6 / 117.1 | 259.0 / 259.5 | **260.3 / 260.1** | 151.7 / 152.4 | 113.6 / 115.3 | **278.3 / 272.5** | **269.8 / 269.5** | **270.7 / 270.5** |

Round 3 (2 drafts, round 11's build first and cold): round 11 108.7, 258.1, **183.9**, 134.5, 106.5, **188.1**, **191.0**,
**187.1**; fix 117.6, 259.1, **258.5**, 139.7, 113.6, **265.8**, **261.9**, **265.1**. (Round 1's fix is the first commit,
rounds 2-3 and the B65 the second: the same tiers in this layout.)

Rounds 2-3 then asked the 1M session two long summaries (doc32k 61,478 tokens, doc110k 107,471; in its VRAM tier with
either build), round 11 / fix: 3 drafts 117.1 / 119.0 and 119.2 / 121.2; 2 drafts, the warm runs, doc110k 118.0 / 118.0
and **doc32k 116.0 / 109.3**. That one is the round's planner, not the tiers: with 2 drafts it tries two 20-row copy
chains in that summary (positions 61,559 and 61,585: 1 and 3 tokens kept, 75 ms each) and one 16-row chain in the code
task (1 kept; the code task absorbs it) - the chains its gates pass when the copy steps' measured speed (`copy_ratio`,
process-wide) is the true one. Round 11's build made none there in this order only because its 32K-session copy steps
(1.3-1.5 x the 1M session's) had raised that ratio: in production's state right after its first edit (chat, the edit on
the 1M session, then doc32k; one server each) it makes the same two chains, doc32k 105.8 (its run cold) / 109.2 with the
fix. With 3 drafts (the card's value; the registry's 2 is stale) the planner makes no copy step in doc32k or code.

The B65, 2 drafts, round 11 / fix, pair 1 (the fix first) and pair 2 (round 11 first): chat 79.0 / 80.9, 79.1 / 81.0;
edit900 170.4 / 170.7, 170.5 / 170.6; **edit900 again 136.6 / 170.7, 137.7 / 170.6**; code 101.2 / 102.6, 101.5 / 103.7;
zh 92.8 / 93.3, 92.0 / 94.2; **edit900 136.6 / 173.5, 138.2 / 173.4; first line changed 138.0 / 176.7, 139.8 / 176.7;
another change 136.6 / 173.6, 137.4 / 173.6**; doc32k 95.0 / 92.7, 94.1 / 95.5 (no copy step there on the B65 with either
build: its copy steps cost more against its drafter steps).

Exactness: every request of every run the same bytes as round 11's build's (B70 md5s db67da33 48ad6f6b 48ad6f6b 9839050d
67a9a315 48ad6f6b 04bc63be 48ad6f6b, doc32k 4ca8e755, doc110k 5bcf0704, at 2 and 3 drafts; the B65's its own, the same
for both builds: the 32K session's tier never changed a token). `nextsycl llm spec-check --rows 16` and `--rows 32` on the
fix (the edit prompt, 3 drafts; 32 rows with 2 drafts too): **0 rows differ** (400 / 288 / 288 rows, worst max|diff| /
max|ref| 0.00e0). The t1 rule and the card's defaults are untouched.

### What is left after round 11

- **A wide pass's routed experts**: a third of a 32-row pass (31 ms of ~89 with the union), the per-slot kernel at the
  card's bandwidth. The union reads each distinct expert once but its work-groups do 4 columns at a time; a kernel that
  decodes an expert's rows once for all its columns with the per-slot kernel's parallelism (or bit-exact DPAS on the
  int8 dots, as museglimmer's kfrag) is what would make 32 rows cheap - the replay put the edit near +100-150% at 0.8-1.2
  ms a row against today's 2.6.
- The other per-row costs of a wide pass: DeltaNet +0.38 ms a row, QSA +0.33, the mixes +0.28, the routers +0.19 (the
  router's and indexer's oneMKL products stay one row at a time: their one-row numbers are oneMKL's).
- t1 in the server: a long copy step overshoots `max_tokens` by its draws (the shared stream: the next request's text
  moves); a step told the request's remaining tokens would end the chain there.
- The two-tier session (past ~166K cells): a wide pass's later row groups read their host picks over PCIe (the picked-pool
  cache serves the first group only: its rows' bound is the pass's first position) - not measured; the doc110k prompt is
  in the VRAM tier.
- The cost table's shape (its 2.6 ms a row past 8) is the B70's on both cards, only its scale measured; the B65's wide
  passes grow faster with the rows (a copy step ~1.7 x the B70's, a drafter step ~1.4 x).
- Not measured: DFlash with the wide passes (its 8-row passes take the same few-row path; copy drafts are off with it),
  pictures (a session with pictures runs eager passes; the echo works on its token ids, pictures' cells never match).
