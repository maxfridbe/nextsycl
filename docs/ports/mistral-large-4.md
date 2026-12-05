# Mistral-Large-4-1T-A52B (unsloth UD-IQ1_M): port notes

Engine: `llm/mistrallarge4` (GGUF arch `mistral-large4`), its kernels `kernels/llm/mistrallarge4/`, its silo
`kernels/llm/mistrallarge4/silo/`. Files: `unsloth/Mistral-Large-4-1T-A52B-GGUF` revision 1eb4373d, `UD-IQ1_M/` (7 shards,
259.6 GB) at `/var/mnt/4TBSSD/nextsycl-models/mistral-large-4-iq1m` on hardac1. Card:
`model-cards/llm/mistral-large-4-iq1m.yml` (not registered, not pulled in production). Original: `mistralai/Mistral-Large-4-1T-A52B`
(Hugging Face createdAt 2026-09-30), licence "other": the Mistral Ecosystem Open-Weight License, a modified MIT - use,
change and redistribution free, but a business that runs the model as a service for third parties needs a commercial
licence from Mistral (internal use and embedded end-user products exempt).

**Status (2026-12-05): written, compiled, clippy-clean, unit-tested; never run on a GPU.** Everything about speed
below is an estimate with its calculation; the first run's checklist is at the end.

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
| RoPE with factors under YaRN, the cache rows (with or without a rotated part), SSMax, MLA attention over a selection bitmask (decode), the selected softmax (prompt GEMM path), the indexer's scores, top-k as a bitmask (radix select), soft cap | new: `kernels/llm/mistrallarge4/ml4.cpp` (plain, float32) |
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

## The first GPU run should check (in this order)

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
