# Ling-3.3-flash abliterated (Xylolabs' IQ2_S, mrfakename's patch): port notes

Engine: `llm/ling3` (arch `bailingmoe3`, the same name as Ling-3.1's files: the engine reads which by the metadata),
its kernels `kernels/llm/ling3/`. Files: `mrfakename/Ling-3.3-flash-abliterated-GGUF` rev 32119a42,
`Ling-3.3-flash-abliterated-IQ2_S/` (4 shards, 171.0 GB) at
`/var/mnt/4TBSSD/nextsycl-models/ling-3.3-flash-abliterated-iq2s` on hardac1, with Xylolabs' `mmproj-Ling-3.3-flash-F16.gguf`
and `dspark-Ling-3.3-flash-Q4_K_M.gguf` (not used yet). inclusionAI's weights, Xylolabs' quants and the patch are MIT.
Card: `model-cards/llm/ling-3.3-flash-abliterated-iq2s.yml` (not registered in production). The 3.1 notes
(docs/ports/ling3.md) hold the parts the two share: KDA, MLA, the expert store, the plan.
The DSpark drafter and copy drafts (2026-12-30): docs/ports/ling33-dspark.md - built and exact, off by default (both lose at the card's settings).

## What 3.3 changes (from the file's metadata and tensor table, read against llama.cpp-xylo)

- The same trunk: 72 layers (no MTP block: `block_count` 72), hidden 4096, 64 heads, 7 KDA : 1 gated MLA (7, 15, ... 71),
  dense SwiGLU on 0-3, 512 experts top 8 (+1 shared) in 8 groups (the best 4 by their best two), sigmoid router with
  its bias, x2.5. Vocabulary 157,184, the same tokenizer and chat template (Bailing V3, `detailed thinking on|off`),
  `<|role_end|>` (156895) ends a turn. 1,048,576 tokens in the file; rope base 2e7 (3.1: 6e6).
- The SwiGLU clamp (limit 10) on the routed **and** shared experts of layers 64-71 (3.1: routed 65-71), from the file's
  arrays, as before. The KDA gate's sign as 3.1's (the engine negates `ssm_a` at load).
- Types: experts IQ2_XXS / IQ2_XS / IQ2_S (gate and up IQ2_XXS on 39 layers, IQ2_S on 26, IQ2_XS on 3; down IQ2_XXS 51,
  IQ2_S 12, IQ2_XS 5), every other matrix Q8_0 (KDA projections included: 13.5 GB of them, 3.1's Q5_K 8.7), the
  norms, routers, beta, the MLA gate and the indexer float32. Experts 142.3 GiB, the rest ~17 GB.
- **The MLA's rotated values are halves.** The file carries `rope.dimension_sections` [8, 12, 12, 0] (the VL model's
  M-RoPE): llama.cpp-xylo then rotates q_pe / k_pe as ggml's MROPE - NEOX-style, pair i = values i and i + 32, with a
  per-slot frequency table that for text (t = h = w) gives pair i its own frequency (bailingmoe3-mrope.h). 3.1's files
  have no sections: NORM, adjacent pairs. The engine keeps the deepseek2 NORM kernels and reorders the rows of q_b (per
  head, the 64 after the 128 nope rows) and kv_a (the 64 after the latent 512) at load (`halves_row`): rows i, i + 32
  side by side, so a rotation of adjacent pairs on the outputs is the halves' rotation of the file's; the products
  compute each output row alone and q . k does not depend on the pairs' order (tests:
  `halves_become_adjacent_pairs`, `pairs_rotated_score_as_halves_rotated`).
- **Sparse attention: a lightning indexer** on every MLA layer (`attention.indexer.*`: 32 heads of 128, top_k 2,048 =
  512 pools of `kpool` 4, `kpool_select_tail`), llama.cpp-xylo's `build_kpool_select` in its CSA form
  (src/models/glm5-next.cpp, called from bailingmoe3.cpp):
  - per token a raw key `ik` = `indexer.attn_k` . x and a gate `ig` = `indexer_compressor_gate` . x (x: the attention's
    input, the attn_norm output; 128 each, float32 weights);
  - pool j (tokens 4j .. 4j + 3), once complete: per channel c, sum over its 4 members m of softmax_m(ig_m[c] +
    ape[m][c]) x ik_m[c] (`indexer_compressor_ape` [4][128]); then LayerNorm (`indexer.k_norm` weight and bias, eps 1e-6);
    then the first 64 values rotated in **adjacent pairs** at position 4j (the pool's first token). (GLM-5.3's form, the
    non-CSA one: ik normed per token before pooling, no rotation.)
  - queries: `indexer.attn_q_b` . q_a_norm (the MLA's normed q_a) as 32 heads of 128, the first 64 of each rotated in
    adjacent pairs at the token's position; head weights `indexer.proj` . x (32, **not** scaled: GLM's are by
    1/sqrt(128 x 32));
  - a row's score of pool j: sum over heads of max(q_h . k_j, 0) x w_h, only for the pools it sees whole (4j + 3 <= its
    position); its best 512 (`ggml_top_k`), the cells of those pools and of its incomplete pool (positions 4 (p + 1) / 4
    .. p, the `tail`) are all it attends to. A row that sees at most 512 pools attends to every earlier cell: the indexer
    selects only past 2,051 tokens.
  - The rotation (the indexer's, `bailingmoe3_build_indexer_rope`): the 64 leading values are moved from adjacent pairs
    into halves and rotated as M-RoPE - for text the same as NORM on the stored order, which the engine does.
- The routing weights over (sum + 1e-20) (llama.cpp-xylo sets `expert_weights_norm_eps` for these files; 3.1: the sum
  clamped at 6.1e-5 - the same unless 8 probabilities sum below 6.1e-5).

## The engine (llm/ling3, one engine for both)

`model::Geometry` gains `idx` (the indexer, from `attention.indexer.kpool`), `rope_halves` (rope sections t and h set)
and `norm_eps`; a 3.1 file has none of them and runs the code it ran (its greedy texts before and after: below).

- Each MLA layer's session state gains the indexer's ring (the last 8 tokens' ik | ig) and the pooled keys
  ([ctx / 4 + 1][128] float32, 128 bytes a token a layer beside the latent cache's 1,152); checkpoints carry both
  (`cache_fingerprint` ling3ck2 for 3.3 files).
- `select` (engine.rs): ik, ig (float32 GEMMs); the pools the pass completes (GLM-5.3's `ns_idx_pool`, the same pools of
  4 and position table); their LayerNorm and rotation (`ns_llm_ling3_pool_keys`, l3.cpp: a work-group a pool); past
  512 pools for the pass's last row, the queries, their rotation (deepseek2's `ns_ds2_rope` on the leading 64), the head
  weights, the pool scores (a float32 GEMM per block of rows, GLM's `ns_idx_score` for the heads' sum and the masking)
  and GLM's `ns_topk` (ties by position). Decode widths score a row at a time over the pools that row sees, so a
  verify pass's rows are the one-token passes' own.
- The attention with a selection: decode widths a row at a time - a row that still sees every cell runs deepseek2's
  one-launch `mla_decode` over the cache, a row with a selection its cells gathered (GLM's `ns_mla_cells`,
  `ns_gather_h`: at most 2,051 rows of latent + rope) and the same kernel over them; prompt passes GLM-5.3's gathered
  GEMMs (each row's cells, 32 rows a block: scores over latent + rope, the masked softmax, the latents) instead of the
  dense scores over the whole cache. Below the indexer's threshold nothing changes from 3.1.
- The prompt arena gains the indexer's scratch (`plan::idx_arena_bytes`: 192 MiB + 32 KiB a row).

## Reference

Xylolabs' llama.cpp fork (github.com/XylolabsInc/llama.cpp, d26bab5: mainline + 9 commits - the sparse attention, the
VL positions, the DSpark drafter; MIT), at `~/src/llama.cpp-xylo` on hardac1, CPU only, `reference/ling3/l3-dump.sh`
with `NS_L3_REF_LLAMA` / `NS_L3_REF_MODEL` (the tool `reference/inkling2/ink-dump.cpp`), in a container capped at
28 GiB. Its greedy ids for deepthought's 33-token prompt (thinking off, "What is the capital of France? Answer in one
sentence.") are deepthought's own from 978f60c: [678, 7706, 300, 11406, 341, 13997, 13, 156895] ("The capital of France
is Paris." and the end of the turn).

## Parity (2026-12-29, B65 + B70, `nextsycl llm check`, `generate --ids / --score-ids`, `spec-check`)

The reference dumps: `short` (deepthought's 33 tokens), `medium` ("Write a short paragraph about the history of the
bicycle.", 32 tokens) and `doc2k` (the 3.1 ladder's 2,826-token document asking for a five-point summary: 775 of its
rows see more than 512 pools - the indexer selects for them), all thinking off; the engine fed the reference's own ids.

| check | result |
|---|---|
| teacher-forced (`NS_L3_FORCE`), short | every `kda_out` >= 0.99995, every `mla_out` >= 0.99993, every `l_out` >= 0.99994, `indexer_k` 1.000000, routers >= 0.99999; result_norm 0.999986, **logits 0.999973** |
| teacher-forced, doc2k (the indexer selecting) | every `kda_out` >= 0.99995, every `mla_out` >= 0.99990, every `l_out` >= 0.99991, `indexer_k` and the head weights 1.000000 on all 9 MLA layers; **logits 0.999972** |
| the indexer, teacher-forced, doc2k (`reference/ling3/idxcmp.py`: the pool scores over the pools each row sees; the cells each row attends to, against the reference's `kq_mask_dsa`) | pool scores cosine >= 0.999995 on every MLA layer (997,578 each); the same cells in 632-689 of the 775 rows per layer, mean overlap 0.9996-0.9998, the worst row 0.9961 (2 pools of 512 traded at the 512th place's near ties) |
| free-running (each layer on its own output), short | `l_out` >= 0.9998 through layer 9, drifting to 0.929 at layer 71 (`kda_out` 0.966 at its worst, `mla_out` 0.991; the 2-bit weights against the CPU's Q8_K activations, as the teacher-forced rows show); logits 0.9645, the same next token ("The", 27.14 against 21.09) |
| free-running, doc2k | logits 0.9339, the same next token ("-", 23.58 against 19.50) |
| greedy, deepthought's prompt | **678, 7706, 300, 11406, 341, 13997, 13, then the end of the turn** - "The capital of France is Paris." - llama.cpp-xylo's ids (d26bab5 here, 978f60c at deepthought's) |
| greedy, medium, 48 tokens | the same 5 tokens as the reference ("The history of the bicycle"), then its near tie (position 5: gap 0.097) - "began in 1817 when German Baron Karl von Drais introduced the \"Laufmaschine\"" there, "traces a fascinating evolution ... It began in 1817 when German Baron Karl von Drais invented the \"Laufmaschine\"" here |
| the reference's greedy tokens teacher-forced (`--score-ids`, 8-row decode passes) | medium: the likeliest token the reference's at 46 of 48 (95.8%; the first miss at its 0.097 tie), perplexity 1.166; **doc2k (every row with a selection): 29 of 32 (90.6%)**, the first miss at its gap 0.376, perplexity 1.315 |
| verify rows (`spec-check`, 2-row passes, doc2k: 15 positions past the threshold) | **0 difference** in 28 of 28 rows (max \|diff\| 0) |
| a prompt's last token alone after the rest, against the whole prompt at once (free) | logits cosine 0.977 (short), 0.952 (doc2k) - the half GEMMs of prompt passes against decode's Q8_1 products through 72 layers, the size of the free-running drift above (3.1: 0.9933 on medium) |

deepthought's prompt with `--ignore-eos --max 8 --gen-out`: **[678, 7706, 300, 11406, 341, 13997, 13, 156895]**, the
reference's eight ids exactly (without `--ignore-eos` generation stops after the seventh, at `<|role_end|>`).

### Ling-3.1 unchanged

The 3.1 card's model through `llm serve` (both cards, pinned 24 GiB, greedy, thinking off, the prompt cache off) on main's
engine (8c75b08b's llm/ling3 and CLI built over the same kernel libraries: `dist/nextsycl-base`) and on this port's:
deepthought's capital question (7 tokens: "The capital of France is Paris."), the cartographer story (128) and the code
explanation after its 2,491-token prompt (64) - **the same text, byte for byte, all three** (md5 4804f8d3, 866749e7,
8179e77a).

## Speed and memory (2026-12-29)

All on hardac1, B65 (layers 0-27) + B70 (28-71) as 3.1's plan splits them, pinned 44 GiB (`NS_L3_PIN_GIB`), warm tier 8 GiB
asked (`NS_L3_CACHE_GIB`; it took 4.9-5.0 GiB - what MemAvailable allowed above its 8 GiB margin), read-ahead 8, 4,096-row
prompt passes (arena 3.00 GiB a card: 3.1's 2.69 and the indexer's 0.31), the expert profile
`reference/ling3/expert-profile-ling-3.3-flash-abliterated-iq2s.txt` (six decode runs of 600 tokens through `llm serve`:
code, prose, explanation, essay, refactor, summary; 32,739 experts) copied fresh for each run. pp = prompt processing,
tg = token generation (greedy, thinking off, `--ignore-eos`; 128 tokens, code and prose 256); prompts the 3.1 ladder's
(docs/ports/ling3.md). The load: ~27 s for the experts (VRAM 19.7 + 16.0 GiB, pinned 11 + 32 GiB: 79 of the 142.3 GiB
on the cards or pinned, 5 GiB warm, the rest read from the drive), 45-46 s in all.

| prompt | `llm generate` (a fresh process a rung) pp / tg | `llm serve`, two sessions of 64K (the card) pp / tg | experts on the cards in decode (B65 / B70, generate) |
|---|---:|---:|---|
| doc2k (2,826 tokens) | 122.7 / 8.10 tok/s | - | 97.5% / 96.6% |
| doc8k (10,434) | 166.2 / 7.86 tok/s | 159.6 / 9.48 tok/s | 97.5% / 96.4% |
| doc32k (37,767) | 190.6 / 7.84 tok/s | 187.6 / 8.09 tok/s | 97.4% / 96.3% |
| code (2,491) | 114.3 / 8.99 tok/s | 106.6 / 8.85 tok/s | 98.0% / 97.2% |
| prose (43) | 11.4 / 11.95 tok/s | 9.1 / 10.39 tok/s | 98.9% / 99.1% |
| prose and code at once (200 tokens each) | - | tg 3.09 + 4.87 tok/s | |

(The serve column's pp is the server's prompt_ms; its 64K sessions keep ~0.9 GiB fewer experts on the B70 than
`generate`'s one session of the prompt's length.) Against 3.1's round-3 ladder (pp 190-304, tg 11.5-15.8): the experts
are ~20% larger (IQ2 against IQ1_M: 142 GiB against 119, so 55% of them on the cards or pinned against 3.1's 70%), and
the KDA projections are Q8_0 (13.5 GB a token read from VRAM against Q5_K's 8.7). Decode's time per token (doc2k, 128
tokens): the host waits ~57 ms a token for the routers' read-backs (the layers' work on the cards) and ~50 ms for
expert reads (45 file experts a token, 65% of them read ahead); tg stays flat with context (7.8-8.1 from 2.8K to 38K:
the KDA state is fixed and the MLA attends to at most 2,051 cells a row).

Memory (the processes' VRAM from their DRM fdinfo every 50 ms, of 32,656 MiB a card; MemAvailable over the window):

| run | B65 peak | B70 peak | MemAvailable low |
|---|---:|---:|---:|
| `llm serve`, two 64K sessions, the 38K document, the 8K one, code, prose, then two at once (the card's settings) | 30,801 MiB (1.81 GiB free) | 30,915 MiB (1.70 GiB free) | 12.4 GiB |
| `llm generate`, the doc2k rung (the ladder's first; the tracker then followed one process a window) | 30,538 MiB | 30,540 MiB | 13.1 GiB (after the load) |
| the profile's serve run (pinned 40) | 30,462 MiB | 30,466 MiB | 16.6 GiB |

The card: ctx 65536 (two sessions), pinned 44, warm tier 8, vram_gib 30.2, ram_gib 46.

### The drafter's bound (docs/drafters.md, as for 3.1)

Verify passes of 1, 2 and 3 rows over 256 tokens of the model's own greedy prose (`generate --score`, `NS_SCORE_ROWS`,
the card's settings): **85.2, 134.4 and 177.5 ms a pass - T2 / T1 1.58, T3 / T1 2.08** (3.1: 1.52, 2.07). Each row past
the first touches ~8 x 68 experts of its own: about 45-50 ms more a row. inclusionAI's DSpark drafter
(`dspark-Ling-3.3-flash-Q4_K_M.gguf`, 3.7 GiB: architecture `dflash`, three MLA + MoE layers of 128 experts on the target's
hidden states at its last three MLA layers (`target_layers` 56, 64, 72), blocks of 5, a Markov head and a confidence head; MIT) reports acceptance
lengths with 5 drafts of 3.1-3.3 in chat and 4.1-4.7 on code and maths (its model card; Xylolabs measured 3.27 chat and
3.99 code on their IQ2_S). If its acceptance is the same at every position, those lengths mean a = 0.75 (chat) and
0.83 (code) a token. With one or two drafts a step (2- and 3-row verify passes: the widths measured), gain =
E / (T_k+1 / T1 + D / T1) - 1, E = (1 - a^(k+1)) / (1 - a):

| | one draft | two drafts |
|---|---:|---:|
| chat, a free draft pass | +11% | +11% |
| code, a free draft pass | +16% | +22% |
| chat, a draft pass of 0.15 T1 (~13 ms, assumed - not measured: three MoE layers and the 0.64 GiB head a block) | +1% | +4% |
| code, a draft pass of 0.15 T1 | +6% | +13% |

before the 3.7 GiB of VRAM its experts would take from the trunk's (or their reads from the drive) and any acceptance
the abliteration costs. Five drafts (6-row passes, extrapolated at 43-49 ms a row: ~3.5-3.9 T1, not measured): chat a
loss, code +3-14%. The engine verifies at most 2 rows today (its KDA snapshots). **Not built in this port** (below).

## What did not work, what is not done

- **The DSpark drafter** (phase 2): not ported. On this engine it would pay perhaps +6-13% on code and +1-4% on chat
  (the bound above, at the published acceptance lengths, two drafts a step), and it needs a new drafter engine (llama.cpp-xylo's `dspark.cpp`, `common/speculative.cpp`)
  plus 6-row verify passes in ling3. Its licence: MIT (the GGUF's `general.license`, inclusionAI/Ling-3.3-flash-dspark).
- **Vision** (phase 3, `mmproj-Ling-3.3-flash-F16.gguf`): not ported. Pictures take M-RoPE positions (height and width
  apart from time): the rows reordering here only holds for text (t = h = w), so a vision path needs the per-slot
  rotation in the MLA's and the indexer's kernels, besides the vision tower itself.
- The free-running drift is larger than 3.1's (logits 0.93-0.96 against llama.cpp-xylo, 3.1: 0.975-0.994): the 2-bit
  experts re-rounded without an importance matrix. Teacher-forced, every layer is within 1e-4.
- Thinking on and tool calls were checked once each through `llm serve` (not against the reference): "What is 17 * 23?
  Check your answer." at effort high - the reasoning apart (three checks, 391) and the answer 391; a `get_weather` tool
  - finish `tool_calls`, `{"city": "Paris", "unit": "c"}` (3.1's template, `nextsycl_tok::bailing_chat`; the file's own is
  the same text).
- Only the B65 + B70 pair was measured; the plan sizes everything from what the cards report, as for 3.1.
