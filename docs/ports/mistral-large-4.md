# Mistral-Large-4-1T-A52B (unsloth UD-IQ1_M): port notes

Engine: `llm/mistrallarge4` (GGUF arch `mistral-large4`), its kernels `kernels/llm/mistrallarge4/`, its silo
`kernels/llm/mistrallarge4/silo/`. Files: `unsloth/Mistral-Large-4-1T-A52B-GGUF` revision 1eb4373d, `UD-IQ1_M/` (7 shards,
259.6 GB) at `/var/mnt/4TBSSD/nextsycl-models/mistral-large-4-iq1m` on hardac1. Card:
`model-cards/llm/mistral-large-4-iq1m.yml` (not registered, not pulled in production). Original: `mistralai/Mistral-Large-4-1T-A52B`
(Hugging Face createdAt 2026-09-30), licence "other": the Mistral Ecosystem Open-Weight License, a modified MIT - use,
change and redistribution free, but a business that runs the model as a service for third parties needs a commercial
licence from Mistral (internal use and embedded end-user products exempt).

**Status (2026-12-05, evening): first GPU runs done on hardac1 (B65 + B70).** It loads, matches llama.cpp layer by layer
(teacher-forced every layer >= 0.99997, logits 0.99994; the same 16 greedy tokens), the DSA selection past 2,048
positions matches llama.cpp's, chat works (thinking split out by the server), and the speed rows are measured - see
"First GPU runs" at the end. Not registered in production. **2026-12-10: decode tg 1.37 -> 1.66 on prose, 1.18 -> 1.45 on code, exact** (piece copies + guesses in a second read queue: "Read schedule round" at the end).

## The model (from the shards' headers and llama.cpp's src/models/mistral-large4.cpp)

The reference is llama.cpp at `~/src/llama.cpp-ling` (2026-12-03 checkout, the one Ling's port used), which has the
arch. The HF config (`MistralLarge4ForConditionalGeneration`, FP8 block weights) agrees on every count below.

- 72 layers, hidden 6,144, vocabulary 204,800 (gpt2 BPE, pre `tekken-num3`: Tekken with numbers in right-aligned groups
  of 3 digits), context 1,048,576 in the file. BOS `<s>` 1, EOS `</s>` 2; 1,000 control tokens (`[INST]` 3, `[/INST]`
  4, `[THINK]` 34, `[/THINK]` 35, `[MODEL_SETTINGS]` 36, ...).
- **Attention: MLA without a query rank** - `attn_q` 6,144 -> 64 heads x 128 (Q6_K), `attn_kv_a_mqa` 6,144 -> 512 latent
  (+ 64 rotated on rotating layers; Q8_0), the latent RMS-normed, `attn_k_b` [nope, 512, 64] and `attn_v_b` [512, 128,
  64] (Q8_0, expanded to fp16 at load), absorbed: q~ = k_b q_nope, scores over the cache [latent | rotated], u = softmax
  . latent, out = v_b u, `attn_output` 8,192 -> 6,144 (Q6_K). Scale 1/sqrt(128).
- **NoPE layers**: `rope_pattern` false on every fourth layer (3, 7, ..., 71: 18 layers) - the whole 128 of a query head
  is nope, the cache row is the 512 latent alone (llama.cpp zero-pads it to 576; this engine keeps 512).
- **Shared latent caches**: `kv_source_map` sends layers 39, 43, ..., 71 (9 NoPE layers) to layer 35's cache: they have
  no kv_a, only their own q / k_b / v_b. The plan never splits the cards between 35 and its readers.
- **Scalable softmax (SSMax)**: each query head times `s_h * log(pos + 1) + b_h` (`attn_ssmax.weight` / `.bias`; pos 0-based;
  llama.cpp's attn-temperature input with floor 1, scale 1, offset 0, minus 1). Applied to the whole query (linear, so
  the same as on the absorbed query llama.cpp scales).
- **RoPE**: NORM (adjacent pairs), base 1e4, 64 rotated, `rope_freqs.weight` [32] learned factors dividing each pair's
  angle (LeRoPE, shared by all layers), YaRN factor 2,048 over an original 512 (beta fast 32, slow 1, ext 1);
  `yarn_log_multiplier` 1 makes llama.cpp's attention factor exactly cancel ggml's magnitude: no magnitude scaling
  (`model::yarn_mscale` = 1, tested). Corr dims 3..16 (tested against ggml's formula).
- **DSA lightning indexer** (DeepSeek-V3.2's) on the 44 layers whose `indexer.types` is true (0-16, then 19-20, 23-24,
  ..., 67-68, 71); the others reuse the selection of the last full one. q = `indexer.attn_q_b`(LayerNorm(x; q_norm w, b))
  -> 32 heads x 128, times its own SSMax, rotated on its first 64 dims (`[rope | nope]`); k = LayerNorm(`indexer.attn_k`
  x; k_norm w, b) -> 128, rotated likewise, cached; head weights `indexer.proj` (F32) / sqrt(128 x 32); score(t, j) =
  sum_h relu(q_h . k_j) w_h; a row attends to its top 2,048 positions. LayerNorm eps 1e-6. llama.cpp also rotates q and
  k by a Hadamard matrix (for its quantized key cache): orthonormal, so the scores are the same without it.
- **FFN**: layer 0 dense SwiGLU 24,576 (Q8_0); layers 1-71 MoE: router F32 [6,144 -> 128], **softmax**, top 4, weights
  renormalized (scale 1); a shared expert of 6,144 (Q8_0); experts of 6,144.
- Final RMS norm, head Q6_K, **logits soft-capped**: 30 tanh(x / 30). RMS eps 1e-5.
- **Types (UD-IQ1_M)**: routed gate / up IQ1_S on 64 layers, IQ2_XXS on 7; down IQ2_XS on 64, IQ3_XXS on 7 (no IQ1_M
  tensor at all despite the name); routed experts 224.1 GiB, the rest 16.7 GiB on the cards plus the 0.96 GiB
  embedding (read a row at a time from the file).
- **Chat template**: `<s>`, before the first user turn `[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]` and
  `[MODEL_SETTINGS]{"reasoning_effort": "low|medium|high"}[/MODEL_SETTINGS]`, `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`,
  `[INST]...[/INST]`, assistant `[THINK]...[/THINK]text` + `[TOOL_CALLS]name[ARGS]{json}` + `</s>`,
  `[TOOL_RESULTS]...[/TOOL_RESULTS]`; consecutive same-role messages joined by a blank line. `nextsycl_tok::mistral_chat`
  (effort low / medium / high, max -> high), `[INST]` added to `USER_TURNS` (and the server's turn marks read a bracketed
  special token), `mistral_tool_calls` in `tool_calls`. The vision tower of the HF model is not in the GGUF: text only.
- No MTP block or DSpark drafter in this GGUF set: nothing to wire (on two cards DSpark did not pay for V4-Flash-0731).

## What the engine reuses

| part | from |
|---|---|
| engine structure, sessions, checkpoints, two-card pipeline, the expert store (VRAM / pinned / warm page-cache tier / O_DIRECT file reads in waves into pinned staging, the copy lane into VRAM, decode's recency places, read-ahead on the card's guess of the next layer's routing), expert profile (`NS_EXPERT_PROFILE`), `NS_PROFILE` sections | `llm/ling3` (copied, adapted) |
| file reader (`store.rs`) and the plan's card order / fit / chunk logic (`plan.rs`) | ling3's, copied; the plan adds `legal_bounds` (kv source and indexer selection on one card) |
| dequantization, half GEMMs, oneMKL batches, RMS / Layer norms, Q8_1 decode products (Q6_K, Q8_0, IQ2_XXS, IQ2_XS, IQ3_XXS) | `kernels/llm/glm5next` + `kernels/llm/common` (shared) |
| IQ1_S: expansion to half and its decode product (split-Q8 activations) | `kernels/llm/deepseek2` (ds2.h) |
| SwiGLU, the rank planes (`scatter_rank`) and their ordered sum | `kernels/llm/ling3` (l3.h: exact, shape-free) |
| RoPE with factors under YaRN, the cache rows (with or without a rotated part), SSMax, the selected softmax (the attention's GEMM path, prompt and - since the first run - decode, a row at a time), the indexer's scores, top-k as a bitmask (radix select), soft cap; MLA attention over a selection bitmask in one kernel (`NS_ML4_ATTEND=direct` only: it re-reads the cache for each of 64 heads) | new: `kernels/llm/mistrallarge4/ml4.cpp` (plain, float32) |
| silo: Q8_0 products sharing one quantized input in one launch (shared expert / layer 0 gate | up), SwiGLU + its Q8_1, the router a sub-group a row | the qwen4 silo's `fuse.cpp` / `gdec.cpp`, copied and renamed (`ns_ml4s_*`); bit for bit the plain launches per its notes |

## The latest advancements, and how they are in (or why not)

From docs/strategy.md (3.1-3.4a, 7), the V4-Flash-0731 speed round, ling3 and qwen4 rounds 3-4:

- **Memory plan first (strategy 7)**: a store per slot size - this design (ling3's) already places every expert at its
  own layer's size (VRAM and pinned slabs packed by the layer's [gate | up | down] bytes), so the 7 IQ2_XXS / IQ3_XXS
  layers (~30% bigger experts) pad nothing; only the staging ring and the 4 transfer slots are sized for the largest.
  Prompt passes read file-only experts with the 32-thread pool into pinned staging (two waves of 8) and copy them in;
  they never evict VRAM experts (recency moves happen on decode only). The pinned budget is now shared by the cards'
  layers, **the last card first, a share it cannot use handed to the card before it** (`engine::pinned_shares`,
  tested). `generate --warm` is the CLI's own; the hot-expert profile and read-ahead on the card's guess (default 4, the
  layer's own count) are in. Not built: deepseek41's far guesses (two layers ahead) - measure the one-layer guess's hit
  rate first (`[read ahead ...]` line).
- **Fused decode launches (3.4a)** in the silo with switches: `NS_ML4_FUSE` (shared expert and layer 0: gate | up one
  launch over one Q8_1 input, SwiGLU emitting the down product's Q8_1), `NS_ML4_SILO_ROUTE` (the router on the card, only
  the 4 picks and weights read back). The plain path stays the fallback (no silo, `NS_SILO=0`, or the switch 0).
  Not fused yet, candidates for round 1: kv_a | indexer k (both Q8_0 on the normed input: `ns_ml4s_q80_multi` takes it,
  the engine computes them in two places today).
- **Graphs (3.3)**: not built. A layer's MoE needs its routing on the host every layer (the file tier: which experts to
  read is a host decision), so a whole decode step cannot be one recording; the attention halves could be, but at
  tg ~1-2 the step is the drive's (below), not launches. Revisit only if the profile shows launch time.
- **Grouped prompt experts and XMX prompt attention (qwen4 round 3)**: not copied - the qwen4 silo's `moe_gemm` /
  `experts` take Q4_K / Q5_K / Q6_K only (this file's experts are IQ1_S / IQ2_XS / IQ2_XXS / IQ3_XXS) and its XMX
  attention is GQA with heads of 128 (MLA here is one 576-wide key head). The prompt path uses the half GEMMs (oneMKL on
  XMX) for both. A grouped IQ prompt-expert kernel would be new silo work after the profile.
- **Profile from day one (strategy 7)**: `NS_PROFILE=1` syncs each section and prints per-layer seconds by category
  (attn proj, attend/index, route, expert read wait, expert products, shared/dense, other) for one-token and wider
  passes, plus the store's counters (VRAM / pinned / file shares per card, bytes read, read-wait histogram, read-ahead
  hits, the arena's most used).

## Memory plan (estimates, hardac1: B65 + B70, 61 GB RAM)

- Cards: dense 16.7 GiB split 28 / 44 layers (40% on the slower card; 28 is legal: it owns its indexer and every later
  layer's kv source is >= 28) - ~7 GiB on the B65, ~10.7 GiB + the 1.0 GiB head on the B70. KV a position: 63 latent
  caches (54 x 1,152 + 9 x 1,024 bytes) + 44 indexer key rows (256 bytes) = 82 KiB; 32K context = 2.6 GiB over both
  cards. Arena (estimate, `plan::arena_bytes`): 0.44 GiB + 768 KiB a row = 3.4 GiB at 4,096 rows. Left for experts:
  ~31.5 - 7 - 1.0 - 3.4 - 0.64 - 1.9 ~= 17 GiB (B65), ~13 GiB (B70) -> ~30 GiB of VRAM experts.
- Host: pinned 36 GiB (card env, an estimate: ling3 measured 44 for itself), warm tier 8 GiB. Experts on the cards or
  pinned: ~66 of 224 GiB = 29%.
- tg estimate: a token uses 71 x 4 = 284 experts of ~25.6 MiB (IQ1_S / IQ1_S / IQ2_XS) = 7.1 GiB; with the profile's
  skew say 50% from VRAM / pinned (ling3's decode reached 91-96% on the cards with 45% of its experts there; this is 29%),
  ~3.6 GiB from the drive at ~6 GB/s (the P310's sequential read, an assumption) = ~0.6 s, plus ~0.1-0.2 s of compute
  and PCIe copies -> **tg ~1.2-1.6 tok/s** (excluded: the warm tier's hits, which would raise it; drive slowdowns on
  aged data, which would lower it).
- pp estimate: a 4,096-row pass touches nearly all 9,088 experts: ~158 GiB off the cards from the drive at ~6 GB/s =
  ~28 s, plus the dense compute -> **pp ~120-140 tok/s** at 4K chunks (excluded: the warm tier; the two-card pipeline's
  overlap).

## The first GPU run's checklist (done 2026-12-05: the results are in "First GPU runs" below)

1. Build the kernels (`./build.sh kernels` in a build copy: `ml4.cpp` and the silo compile into the llm library and
   `dist/silo/libnextsycl-mistrallarge4.so`) and `cargo test -p nextsycl-llm-mistrallarge4` with `NS_ML4_FILE` = shard 1
   (the description against the file, the types by role).
2. `nextsycl llm info` on shard 1 and a load on `--gpu 1,0` with `NS_PROFILE=1`, `--ctx 4096`: the load log's split
   (expect 0-27 | 28-71), RoPE line (corr dims 3-16, magnitude 1.0000, 32 factors), experts placed per card, memory
   after load (>= 1.5 GiB free on each), MemAvailable (stay above 10 GiB - check the box is idle first, the GPU lock).
3. **Parity against llama.cpp** (`~/src/llama.cpp-ling`, CPU, capped container as Ling's `reference/ling3/l3-dump.sh`):
   dump `attn_norm-0`, `q-0` (after SSMax), `Qcur`/`kv_cmpr` of a rotating and a NoPE layer, `attn_out-0`, `l_out-N`,
   `result_output`, on a short prompt (< 2,048 tokens: the indexer selects everything) - teacher-forced with
   `NS_ML4_FORCE`, then free-running logits and 32 greedy tokens. Watch especially: the LeRoPE factors (divide, not
   multiply), the YaRN ramp, the SSMax at pos 0 (= b), layers 39+ reading layer 35's cache, the NoPE layers' absorbed
   width (k_b of 128 nope), the soft cap.
4. **DSA past 2,048 positions**: a ~3K-token prompt with `NS_ML4_DSA=1` against `=0` and against llama.cpp's logits:
   with the selection the logits should match llama.cpp's, not the dense run's. Check the selection itself on one row:
   2,048 bits set, the indexer keys' rows (`indexer_k-N` taps) against llama.cpp's (Hadamard aside: compare scores, or
   q . k, not the raw rows).
5. Decode vs prompt agreement: a prompt's last token alone after the rest vs the whole prompt at once (cosine >= 0.99);
   `spec-check` rows (2-row verify passes against one-token passes).
6. Silo switches: greedy ids with `NS_ML4_FUSE=0` / `NS_ML4_SILO_ROUTE=0` against the defaults (should be identical);
   then `NS_SILO=0`.
7. Chat: `llm chat` with effort low and high (the reply starts with `[THINK]...[/THINK]` - the server does not split
   Mistral's thinking out yet, nor hold back a streamed `[TOOL_CALLS]`: the card keeps tools off until it does), and a
   second turn's request shows `reused` > 0 (the `[INST]` marks).
8. Speed with the profile (`NS_PROFILE=1`): tg on prose / code / 2K doc, pp at 2K / 8K / 32K; where the time goes
   (expect "expert read wait" to dominate decode); the `[one-token uses ...]` shares; arena's most used (set
   `NS_ML4_ARENA_GIB` / fix `plan::arena_bytes` to it); then build the expert profile (`NS_EXPERT_PROFILE`, a few
   decode runs) and tune `NS_ML4_PIN_GIB` against MemAvailable's low.

## First GPU runs (2026-12-05)

hardac1, B65 (layers 0-27) + B70 (28-71), the build copy `/var/mnt/4TBSSD/nscopy-ml4`, runners and logs in
`/var/mnt/4TBSSD/ml4-work` (`run.sh` takes both cards' locks, `g.sh` one `llm` command with MemAvailable's low and each
card's VRAM peak from the process's DRM fdinfo). Reference: llama.cpp `~/src/llama.cpp-ling` (59b7165) on the CPU through
`reference/ling3/l3-dump.sh` (`NS_L3_REF_MODEL` = shard 1, `taps=...`), capped at 20-24 GiB.

**The load** (`--gpu 1,0`, `--ctx 4096`): `[layers 0-27 | 28-71]`, `[RoPE: base 10000, YaRN scale 1/2048 over 512 positions,
corr dims 3-16, magnitude 1.0000, 32 learned factors]`, 5.7 GiB free on each card after the load, ~25-40 s (the pinned
experts' reads are most of it). `cargo test` with `NS_ML4_FILE` passes (the file against the description).

### Bugs found and fixed

- **The absorbed query and the value products failed at once** (`gemm q~: ... gemm_batch_f16f16f32: invalid argument:
  Illegal value supplied for parameter stride_c`): one oneMKL batch over the 64 heads with each head's output columns
  inside the same rows (stride_c = 576 < ldc x rows) - oneMKL wants a batch's outputs apart. Now `per_head` (deepseek2's
  split): decode widths a row at a time with the heads one batch (a verify pass's rows equal one-token passes), wider
  passes a head at a time with its rows one product.
- **Decode attention grew with the context**: the plain `mla_attend` kernel ran a work-group a head, each work-item one
  position's 576-long dot (uncoalesced) and every head re-reading the whole cache - ~2.5 ms a layer at 2K positions; the
  host's wait for the routers' read-back went 0.20 s a token (33 positions) -> 0.42 (2.3K) -> 0.72 (8.4K). Decode now takes
  the prompt path's GEMMs a row at a time (64 heads x positions, each row over its own position count, so verify rows
  stay exact): the wait is 0.23 s a token at 8.4K, **tg 0.84 -> 1.18 at 8.4K, 1.01 -> 1.10 at 2.3K**. The kernel stays
  behind `NS_ML4_ATTEND=direct`.
- **The prompt arena was planned 3.44 GiB at 4,096 rows; its most used was 2.21 GiB** (8,421-token prompt, the selection on).
  At 8,192-row passes 4.31 GiB was not enough (21 / 33 requests past it): `plan::arena_bytes` is now 256 MiB + 576 KiB a
  row (2.5 GiB at 4,096, 4.75 at 8,192) and `plan::CHUNKS` starts at 8,192 (below).
- **Read-ahead took the drive's bandwidth**: `NS_ML4_AHEAD` default 4 -> 0 (below).
- **The server did not split Mistral's thinking**: the answer opens with the `[THINK]` token (the prompt never does) and
  closes it with `[/THINK]`; `glue/serve` now starts the thinking at a first piece `[THINK]` and ends it at `</think>` or
  `[/THINK]` (`think_close`, tested). Checked through the copy's own server: `"content": "391"`, the working in
  `reasoning_content`; streamed, 98 `reasoning_content` deltas then `"content": "391"`.
- `llm check` gained `NS_CHECK_SAVE_DECODE=DIR` (the last token's own pass's tensors, against the whole prompt's last rows
  saved by `NS_CHECK_SAVE`) - how the decode gap below was placed.

### Parity against llama.cpp

`short`: `[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]What is the capital of France? Answer in one
sentence.[/INST]` (27 tokens, the same ids as the engine's template). `doc3k`: the first 9,500 characters of
docs/strategy.md to summarize in five points (2,682 tokens: past the indexer's 2,048).

| check | result |
|---|---|
| teacher-forced (`NS_ML4_FORCE`), short | every `l_out` >= 0.99997 (lowest l_out-24 0.999968), every `ffn_inp` / `ffn_moe_logits` / `ffn_shexp` >= 0.9999, result_norm 0.999982, **logits 0.999943** |
| free-running, short | layers 0-30 >= 0.9999, l_out-60 0.9993, l_out-70 0.9944, l_out-71 0.947 (one row: llama.cpp prunes the last layer to the output row), **logits 0.981**, the same next token (`[THINK]` 26.73 against 12.44) |
| greedy, short, 16 tokens (`generate --temp 0`) | **the same 16 tokens as llama.cpp's**, including its near tie at position 5 (top-1 / top-2 gap 1.57): `[THINK]The user is asking for the capital of France and wants the answer in one sentence. This is a straightforward factual question` |
| doc3k teacher-forced, selection on (`NS_ML4_DSA=1`) / off (`=0`) | logits **0.999932** / 0.999854, l_out-71 0.999971 / 0.999894; rows past 2,048 (mean cosine to llama.cpp's): layer 3 1.000000 / 0.999943, layer 7 1.000000 / 0.999983, and on most layers above the dense run - the selection is llama.cpp's |
| doc3k free-running | logits 0.979 (on) / 0.975 (off), the same next token; on / off against each other 0.984 |
| a prompt's last token alone after the rest, against the whole prompt at once | logits **0.9892** (short), **0.9939** (doc3k). Layer by layer (short): every attention step >= 0.99999; the drops are in the MoE of layers whose router has a near tie that the decode path's Q8_1 products flip - layer 32's 4th / 5th logits 0.7309 / 0.7299 (expert 113 / 90), layer 59's 1.4274 / 1.4185 |
| `spec-check` (2-row verify passes against one-token passes) | **0 difference** in 22 of 22 rows (short prompt), 14 of 14 at ~2K positions after the decode-attention change |
| silo switches, 32 greedy tokens | defaults, `NS_ML4_FUSE=0`, `NS_ML4_SILO_ROUTE=0`, `NS_SILO=0`: the same text (md5 991428d2) |

Note: the silo's router (`ns_ml4s_route`: exp(l - max) of the picks over their sum) and the host's (`engine::route`:
llama.cpp's softmax over all 128, then the picks renormalized) are the same weights, not the same bits - over 256 tokens
the text can part at a near tie. `NS_ML4_AHEAD` above 4 (the layer's `used`) sends routing to the host.

### Chat (the copy's own `llm serve` on 127.0.0.1:18099)

- effort low, "What is the capital of France? One sentence.": `[THINK]...[/THINK]The capital of France is Paris.` (56
  tokens); turn 2 "And of Italy?" **reused 81 of 88 prompt tokens** (2 checkpoints), "The capital of Italy is Rome."
- effort high, "How many r letters are in the word strawberry?": spells it out, "There are **3** r's" (224 tokens).
- After the server change the thinking is in `reasoning_content` (above). Tools stay off on the card: the server still
  does not hold back a streamed `[TOOL_CALLS]`.

### Where a decode token goes

`NS_PROFILE=1`, prose, 47 one-token passes (each lap synced, so the parts add up to more than a token takes): expert
read wait 76%, expert products 14% (IQ1_S / IQ2_XS through the shared products, pinned experts over PCIe), attention and
indexer 8%, the projections 2%. ~74 experts a token come from the drive (~1.9 GB) - the drive is the step. Short prompts
are the drive's too: a 33-token pass touches ~65% of each layer's experts, ~15 s.

**Read-ahead** (the next layer's routing guessed on the card, its file experts read early), prose 256 tokens, one build:

| `NS_ML4_AHEAD` | tg | guessed reads / used | file read for the run |
|---:|---:|---|---:|
| 0 | **1.44** | - | 594 GiB |
| 4 (was the default) | 1.35 | 18,765 / 11,669 | 765 GiB |
| 8 | 0.71 | 52,180 / 15,295 | 1,502 GiB |

The text is the same at 0 and 4 (md5 7bc0b09f). Default now 0 - since 2026-12-10 4 again, read in a second queue behind the wanted reads (tg 1.47 -> 1.66): "Read schedule round" at the end.

**Prompt rows a pass** (doc8k, 8,421 tokens, pinned 40 GiB): 4,096 rows pp 68.9 / tg 1.17; **8,192 rows pp 89.0** / tg 1.18
(every pass streams the ~150 GiB of experts that are off the cards: half the passes, ~30% faster). Decode takes the bigger
arena back as expert places, so tg does not move.

**The expert profile** (`NS_EXPERT_PROFILE`, four 128-token decode runs - prose, code, essay, explanation - blended):
tg 1.21-1.37 on those runs; 8,086 experts in it. It changes little here: 30% of the experts fit the cards and pinned
memory, and the routing of a new text is mostly elsewhere.

### Speed (the final build of this round)

`llm generate --gpu 1,0 --effort low --temp 0 --ignore-eos`, a fresh process a rung (the load, ~40 s, not counted), the
expert profile copied fresh for each, pinned 40 GiB (`NS_ML4_PIN_GIB`), the warm tier its default (~6 GiB), read-ahead
off, 8,192-row prompt passes. Prompts from the repository's docs asked for a five-point summary (`doc2k` 7,000
characters = 1,945 tokens, `doc8k` 28,000 = 8,421, `doc36k` 112,000 = 36,612), `code` an 8,000-character Rust excerpt
(2,293 tokens) to explain and test, `prose` a one-line story request (33 tokens); 128 tokens generated (prose / code 256).

| prompt | pp | tg | experts on the cards (decode, B65 / B70) |
|---|---:|---:|---|
| prose (33) | 2.1 tok/s | **1.44 tok/s** | 73% |
| code (2,293) | 53.0 tok/s | 1.18 tok/s | 64% |
| doc2k (1,945) | 46.3 tok/s | 1.27 tok/s | 63% |
| doc8k (8,421) | 90.0 tok/s | 1.25 tok/s | 58% |
| doc36k (36,612) | 115.1 tok/s | 1.22 tok/s | 64% / 76% |

Before this round's fixes (pinned 40, 4,096-row passes, read-ahead 4, the per-head attention kernel): prose tg 1.40,
code pp 53.6 / tg 1.01, doc2k pp 46.8 / tg 1.09, doc8k pp 67.8 / tg 0.84.

Memory: each card's VRAM peak (the process's DRM fdinfo) 29.3-29.9 GiB of 31.9 up to 8K (>= 2.0 GiB free), **30.4 GiB at
36.6K with a 40K context (1.5 GiB free: at the guard - the card's 32K context stays under it)**; the arena's most used
4.38 of 4.75 GiB at 8,192 rows, nothing past it; MemAvailable's low 13-15 GiB (from 56 idle) - pinned 40 GiB, the
staging, the warm tier. The card: `vram_gib` 30.5, `ram_gib` 42, `NS_ML4_PIN_GIB` 40, `NS_ML4_CACHE_GIB` 6.

### More speed: the levers measured (2026-12-05, after the decode-attention fix)

The same harness, pinned 40 GiB, the final build. Agreement: the exact path's own 512 greedy tokens on doc2k
(`x512-ref.txt`) teacher-forced one row a pass (`generate --score ... --score-max 512`, `NS_SCORE_ROWS=1` - decode's path),
the share of rows whose likeliest token is the text's. File reads a token: one-token passes' file-tier experts (the
`[one-token uses ...]` lines) over the tokens.

| lever | prompt | pp before / after | tg before / after | agreement | file reads a token |
|---|---|---:|---:|---:|---:|
| exact (baseline) | doc2k, 512 scored | | 1.21 (829 ms a pass) | 99.80% (the one miss: the last row, the text's re-tokenization) | 87.0 |
| cold skip 0.1 (`NS_ML4_COLD_SKIP=0.1`) | doc2k, 512 scored | | 1.21 (828 ms) | 98.44% | 86.5 (0.5 skipped) |
| cold skip 0.2 | doc2k, 512 scored | | **1.44** (693 ms) | 98.05% | 68.6 (19 skipped) |
| cold skip 0.2, renormalized (`NS_ML4_COLD_RENORM=1`) | doc2k, 512 scored | | 1.43 (699 ms) | 96.68% | 69.4 |
| cold skip 0.3 | doc2k, 512 scored | | **4.45** (225 ms) | 96.29% | 7.7 (85 skipped) |
| cold skip 0.2 | doc8k, 128 | 90.0 / 90.0 | 1.25 / **1.54** | | 82.9 / 62.2 |
| cold skip 0.3 | doc8k, 128 | 90.0 / 89.9 | 1.25 / **4.47** | (the text reads well: the summary's plan, in order) | 82.9 / 8.2 |
| prompt passes 16,384 rows (`NS_ML4_CHUNK`) against 8,192 | doc8k | 90.0 / **125.9** | 1.25 / 1.21 | (exact; the text differs from the 8,192 run's: other pass edges) | |
| prompt passes 16,384 rows | doc36k | 115.1 / 115.8 | 1.22 / 1.18 | | |
| no expert profile against the four-run profile | doc2k (unseen by the profile) | 46.0 / 46.3 | 1.19 / 1.27 (+7%) | (exact) | 89.1 / 82.8 |
| no expert profile against the profile | doc8k | 89.6 / 90.0 | 1.17 / 1.25 (+7%) | (exact) | 89.2 / 82.9 |

- **Cold skip** (deepseek41's `NS_DS41_COLD_SKIP` on its -fast card, here `NS_ML4_COLD_SKIP=W`, APPROXIMATE, default 0):
  a one-token pass leaves out a routed expert that is in neither VRAM nor pinned memory when its routing weight
  (renormalized over the 4) is under W; its rank plane stays zero, never every expert of a layer. The weights are
  steep (the top expert usually holds most of the 4's weight), so 0.1 leaves out almost nothing and 0.3 leaves out 30% of
  all routed experts - nearly every file read. Renormalizing the kept weights is worse (96.68% against 98.05% at 0.2), as
  deepseek41 found too. Not a default: a "-fast" card could take 0.2 (98% agreement, tg +19-23%); 0.3 is 3.7x faster at
  96% agreement and perplexity 1.224 against 1.196 - an option to offer with its numbers, the user's call.
- **Bigger prompt passes**: every pass streams the ~150 GiB of experts that are off the cards, so pp is passes; 16,384
  rows read the 8.4K prompt in one pass. VRAM peak 29.2 GiB a card at 8K (arena 9.25 GiB, 4.50 used; decode lends it
  back). At 36.6K the same pp as 8,192 rows (115.8 / 115.1: past ~16K the passes are no longer the drive's alone) and the VRAM peak 30.7 GiB a card - 1.2 GiB free, under the 1.5 GiB guard. **Kept 8,192 as the default**; 16,384 (`NS_ML4_CHUNK`) pays only for prompts of ~8-16K (+40% pp at 8.4K).
- **The expert profile**: +7% tg on prompts it has not seen, ~6 fewer file reads a token. Keep it on the card
  (`NS_EXPERT_PROFILE`, the server's blends in each run).
- **A replica on the 2 TB SSD**: not built. 72 GB free there takes a partial replica only (<= 50 GB, ~20% of the
  experts), and the store reads by (shard, offset) - a partial copy needs its own index of which experts it holds and a
  second O_DIRECT file set in `store.rs` (deepseek41's `NS_DS41_REPLICA` copies whole shards). Its measured gain there was
  +9% tg with 30% of the reads on the second drive; here ~20% would give less. Not cheap: skipped.

### What is left

- Register it (the card's numbers above); a `-fast` card with `NS_ML4_COLD_SKIP=0.2` (or 0.3 with its numbers) is the
  user's call.
- Tools: done 2026-12-06 (below); both cards `tools: true`.
- Short prompts: done 2026-12-06 for the -fast card (`NS_ML4_COLD_SKIP_PROMPT`, below); the exact card still pays ~16 s.
- Decode is the drive's (~83 file experts a token, ~2 GB, ~0.6 s): the IQ1_S products (~14%) and the rest of the step
  (~0.23 s a token of GPU work behind the routers' read-backs) come after that.
- Long contexts: see 2026-12-06 below (the replaced selections' bitmaps were kept to the end of a pass; fixed: 64K leaves
  2.42 GiB a card).
- The silo router and the host router give the same weights in different bits (above); harmless, noted.

## Follow-ups (2026-12-06)

- **Tool calls**: `glue/serve` holds a streamed answer back from the first character of a `[TOOL_CALLS]` (as it did for
  `<tool_call>`: `CALL_MARKS`, `call_start`, `safe_end`), and the end parses it with `nextsycl_tok::tool_calls` (Mistral's
  `[TOOL_CALLS]name[ARGS]{json}`) into OpenAI `tool_calls`. Unit tests in serve.rs. Live through the copy's server (the
  -fast settings, `get_weather` tool): plain answer `finish_reason: "tool_calls"`, `{"city":"Paris","days":3}` (typed by
  the schema), content null, thinking in `reasoning_content`; streamed: 45 `reasoning_content` deltas, no content leak, one
  `tool_calls` delta, `finish_reason: "tool_calls"`; the tool-result turn (`[TOOL_RESULTS]`) answers with the forecast
  table (107 of 148 prompt tokens reused). Both cards `tools: true`.
- **Short prompts** (prose, 33 tokens, `NS_PROFILE=1`): exact 22.6 s, of which 5.9 s is layer 0's first-call warm-up (once
  a process) and 15.5 s expert read wait (~65% of each layer's experts, ~2,000 from the file); ~16.7-17.3 s without the
  warm-up. `NS_ML4_COLD_SKIP_PROMPT=W` (approximate, default 0; `_MAX` 8 tokens): a prompt pass leaves out a file-tier
  expert that at most 8 tokens picked, each under W. 0.3: **3.2 s** (1,893 experts left out), 1.0: 1.6 s. The exact path's
  next 128 tokens scored one row a pass after the prompt (decode exact): top-1 **95.31%** / perplexity 1.4320 against
  99.22% / 1.4196 exact; the first 16 greedy tokens the same. On the -fast card (0.3); the exact card unchanged.
- **Long contexts** (`--ctx`, generate, pinned 40): 128K loads (VRAM experts 12.3 + 7.3 GiB against 17.0 + 13.0 at 8K; peak
  28.8 GiB a card on a short prompt, 3.1 GiB free; tg 1.19 on 16 tokens). A 60,786-token prompt in a 64K context: pp 97.8,
  **peak 30.56 GiB a card - 1.33 GiB free, under the guard**. Cause: `run_layers` kept every replaced selection bitmap
  (8,192 rows x positions / 8 bytes, ~62 MiB at 60K) in `grave` until the pass ended - ~25 full-indexer layers a card,
  ~1.5 GiB, growing with the position. Now freed after each layer's sync in wide passes; the plan also reserves the two
  live bitmaps (`plan::sel_bytes`) and decode's small arena (0.25 GiB). The same 64K run after the fix: peak **29.47 GiB a card
  (2.42 GiB free)**, pp 96.5, the same output (md5 0f8a4ef1). 128K therefore fits too (the bitmaps there 2 x 128 MiB,
  now in the plan), at fewer VRAM experts.

## Read schedule round (2026-12-09/10): piece copies, and guesses read in a second queue

The review's item 2 (docs/ports/moe-speedup-review-2026-12-09.md) on hardac1, exact throughout: only the read schedule
changes, and every run below printed the same greedy text as main's build (md5 `2b64fd67`: prose, 128 tokens, with the
silo; the doc's `7bc0b09f` was 256 tokens). Harness `/var/mnt/4TBSSD/ml4w2`: `b2.sh` waits for idle, takes both cards'
locks and runs every config once per lock hold in a fresh process, three holds; `llm generate --gpu 1,0 --ctx 4096 --temp
0 --ignore-eos`, the 33-token prose prompt, 128 tokens, pinned 40 GiB, no expert profile, MemAvailable >= 52 GB before
each run. `ref` is main (6244ad6d); the other builds are this branch with switches.

**Result: prose tg 1.37 -> 1.66 (+21%; runs 1.61-1.67), exact, by two defaults: `NS_ML4_PIECE_COPY=1` and `NS_ML4_AHEAD=4` in the
new guessed-read queue.**

### What a token's time is (measured)

- **The drive's ceiling** (fio 3.40 on the shards, read-only O_DIRECT, under both GPU locks): random 2 MiB reads 3.3
  GB/s with 12-16 psync jobs, 3.9 with libaio QD16-32, 8 MiB x 4 jobs 4.2, sequential 4.5; 128 KiB QD64 1.4. The P310's
  "~6 GB/s" does not exist for this pattern. One fio pair (1 MiB x 16, 4 MiB x 8) gave 1.1 GB/s - the drive is noisy -
  and io_uring is refused in the container.
- **The engine reads at that ceiling**: a layer's own reads, first issue to last piece's end, average **3.3-4.05 GB/s**
  (the new `[achieved file read bandwidth ...]` line; 3.32 and 4.05 for the same build and text in two runs). So A1-A4
  have no room. The earlier agent's runs (two each): SPLITREAD 8 / 16 and READERS 64 with SPLITREAD 8 1.37-1.38 against
  1.37-1.38; PIECE_ALIGN 64 KiB 1.31 / 1.19, 1 MiB 1.38 / 1.34. **Refuted**: "the drive gives ~3.3 against ~6" - ~3.9
  GB/s is this drive's random-read ceiling.
- **Misses a layer** (127 tokens): 0 file misses 3,163 layers, 1-2 5,016, 3-4 838, 5 or more 0. **Verified**: waves of 8
  never split (A6 has nothing to do).
- **GPU idle per layer** (`NS_PROFILE=gpu`: device stamps on the compute queue around every host wait; per-layer table in
  the report). One token: attention 96 ms + MoE half 633 ms on the cards' clocks, of which the GPU idles **457 ms waiting
  for file reads**, 1.6 ms in the routers' read-backs and 1.9 ms in the host's turn (routing, places, issuing reads);
  wall 738 ms. The read-back and host turn are not worth shortening (the silo router's picks and weights are now one
  read-back instead of two anyway). The reads take ~500 ms a token (~2.0 GB at ~4 GB/s), so **the drive idled ~240 ms a
  token** while the GPU copied each read expert into VRAM (~1.2 ms each), ran it, and ran the next layer's attention.
  That idle time was the headroom, not the drive's speed. With the new defaults: attention 99.9 + MoE 494.9 ms, the GPU idle 350.7 ms on file reads (1.7 read-back, 2.1 host turn), wall 604 ms.
- **The guess** (`NS_ML4_AHEAD_LOG`, guesses made but not read with `NS_ML4_AHEAD_DRY=1`): the next layer's routing from
  this layer's residual is better than the old 62% said. For file-tier experts: rank 1 90.6%, rank 2 77.8%, rank 3 61.7%,
  rank 4 40.0% (prose; code 92.0 / 76.3 / 58.3 / 40.5); by weight, >= 0.3 is 98-100% right. K 2 is 83.5% precise and
  covers 35% of the file misses, K 4 63% and 65%. **Partly refuted**: the "stale residual" costs only the lower ranks;
  62% was K 4 unfiltered. The previous token's picks as the guess: 15% (rank 1), 9.5% (K 4) - dropped.
- **Bounce copy (A3)**: reading O_DIRECT straight into the pinned staging fails - Level Zero host allocations answer
  O_DIRECT with EFAULT. Built (slots laid out page by page as the file), 0 reads landed in place, removed.
- **Page cache instead of O_DIRECT (A5)**, `NS_ML4_DIRECT=0` with the new defaults: tg 1.45 against 1.60 (one run) -
  stays O_DIRECT.

### Changes (prose tg, three lock holds each, all exact)

| config | tg per hold | |
|---|---|---|
| main (`ref`) | 1.34 / 1.29 / 1.37, 1.37 / 1.34 / 1.37, 1.36, 1.35 | **1.37** |
| this branch, every new switch off | 1.37 / 1.36 / 1.37 | 1.37 (the measurements cost nothing) |
| `NS_ML4_PIECE_COPY=1` | 1.47 / 1.46 / 1.47 (+1.45, 1.47) | **1.47 (+7%)**, kept, default 1 |
| + AHEAD 2, deferred | 1.61 / 1.60 / 1.60, 1.60 x 3 | 1.60 |
| + AHEAD 2, queued at once | 1.63 x 3 | 1.63 |
| + AHEAD 2, deferred, QD 8 | 1.60 x 3 | 1.60 (QD 4 is enough) |
| + AHEAD 3, CONF 0.2, auto-off 75% | 1.52 / 1.52 / 1.51 | 1.52 (paused 6,090 layer passes) |
| + AHEAD 4, CONF 0.2 (auto-off 55% / off) | 1.61 x 3 / 1.63 x 3 | 1.63 |
| + AHEAD 4, deferred, auto-off off | 1.67 / 1.66 / 1.66, 1.61 / 1.66 / 1.61 | 1.65 |
| + **AHEAD 4, queued at once** (the new defaults) | 1.67 / 1.61 / 1.67, 1.67, 1.67 | **1.66 (+13% over piece copies, +21% over main)**, kept, default |
| + AHEAD 6, deferred | 1.64 x 3 | 1.64 |
| + AHEAD 8, at once | 1.61 / 1.61 / 1.62 | 1.61 |
| + `NS_ML4_EXTRA_GIB=2` (decode places in spare VRAM) | 1.63 (one hold; only the B65 took extra) | +2%: below the bar, off |

- **Piece copies (`NS_ML4_PIECE_COPY`, default 1)**: a read expert's ~12 pieces go to VRAM on the copy lane each as it
  lands, so the copy runs beside the drive and the products wait only for the last piece's copy (guesses too).
- **Guesses in a second queue (`NS_ML4_AHEAD`, default 4; `_QD` 4, `_DEFER` 0, `_AUTO` 0)**: the old read-ahead started
  its guesses beside the layer's own reads with no limit, so wrong guesses delayed the wanted reads (old: K 4 1.35, K 8
  0.71). Now guesses wait in the reader pool's second queue, which a worker takes only with no wanted read waiting and
  fewer than 4 guessed pieces in flight. At the next layer's routing a guess it wants moves its unread pieces to the
  front (`store::promote`), one it does not want is cancelled before it is read and its slot comes back once nothing of
  it is in flight. Because wrong guesses are now nearly free, the confidence gate and the auto-off (both kept as
  switches, off) only cost hits. The guessed row is routed on the card for any K up to the silo's 16 (K above 4 used to
  send the routing to the host, which changes the bits).
- **More decode places (`NS_ML4_EXTRA_GIB`)**: decode turned the 4.75 GiB prompt arena into empty places but left
  3.3-3.6 GiB free on each card; 2 GiB more (keeping 1.75 GiB free) cut file reads 5% and gave +2% tg - below the 5% bar,
  so off. (A first build counted the cap wrong and left 1.03 GiB free on each card for one hold: fixed.) On the B70 the
  free-memory query left no room for more places; not chased.
- **The earlier agent's batch** (`/var/mnt/4TBSSD/ml4w`): the method was sound (one prompt, md5 per run, fresh processes,
  MemAvailable gate) but it ran **without the silo** (its binaries were copied away from `dist/silo`: "no silo"), one or
  two runs a config, and its read-ahead variants read at once beside the wanted reads. Its numbers against 1.37-1.38:
  K 1 1.39, K 1 conf 0.5 1.40, K 2 1.08, K 3 conf 0.1 1.20, K 2 from residual + shared expert (`NS_ML4_AHEAD_SRC=sh`)
  1.44, K 4 sh conf 0.15 1.28, K 2 conf 0.3 1.33 - the schedule, not the guess, was the problem. Its gate, auto-off,
  `sh` source, READERS and PIECE_ALIGN stay as switches (off).

**Other prompt** (code: an 8,000-character Rust excerpt to explain and test, 2,236 tokens): main tg 1.18 / 1.18, the
new defaults **1.45 / 1.45 (+23%)**, the same text (md5 `a2ac74d9`), pp 52 unchanged (prompt passes also take the piece
copies; they take no guesses).

### Also asked (2026-12-10)

- **Drafts without a draft model (prompt lookup)**: not built. A verify pass of r rows reads the union of the rows'
  experts; from the logged picks (consecutive tokens' rows) a 2-row pass reads **1.96x** the file experts of one row (88 ->
  174 a pass on code), 3 rows 2.91x, 4 rows 3.84x - near linear: few experts are shared by neighbouring tokens (ling3
  measured 1.59x at 2 rows). With the reads ~70% of a pass, a 2-row pass costs ~1.67 one-row passes, so a draft must be
  accepted >= ~67% of the time to pay. Acceptance simulated exactly on the greedy outputs (the last 1-4 tokens looked up
  in prompt + output, verify keeps the matching prefix): code explanation 16 of 72 drafts (22%); a quoting request
  ("rewrite this file adding doc comments", 192 tokens, still thinking) 47 of 104 (45%); only drafts after a 4-token
  match reach 71% (17 of 24), on 2% of the passes - a gain under 0.5%. Pays only on long verbatim copies (~90%
  acceptance: +14% on those passes).
- **Resident-expert placement / profile**: a static placement of the top 38 experts a layer (~30%, what VRAM + pinned hold)
  chosen from one text's decode counts holds 57% of another text's picks (code -> quote 57.0%, quote -> code 56.3%);
  ranking the layers' room by count concentration instead of evenly adds 0.2-0.3 points (no gain from per-layer
  weighting); the test text's own counts (an oracle) would hold 77%. The live engine already reaches 70% on the cards with
  recency places on top. Using freed VRAM: `NS_ML4_EXTRA_GIB` above (+2%). A broader profile was not re-run (the doc's
  four-run profile gave +7%); the gap to the oracle is the texts' difference, not the weighting.
- **Argmax on the card**: not built - the head's read-back is 0.8 MB (~0.1 ms over PCIe) plus a host scan of 204,800
  floats (~0.1-0.2 ms) in a ~600 ms token: < 0.05%, under the run-to-run noise.

### Left

- With the defaults the drive is busy nearly the whole token: what is left is its ceiling (~3.9 GB/s random) and the
  bytes (~2 GB a token). A second drive (the replica idea above), fewer file experts (VRAM, pinned, profile) or the
  approximate cold skip are the levers.
