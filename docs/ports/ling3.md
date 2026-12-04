# Ling-3.1-flash-1019 (bartowski IQ1_M): port notes

Engine: `llm/ling3` (arch `bailingmoe3`), its kernels `kernels/llm/ling3/`. Files: `bartowski/Ling-3.1-flash-1019-GGUF`,
`Ling-3.1-flash-1019-IQ1_M/` (4 shards, 145.1 GB) at `/var/mnt/4TBSSD/nextsycl-models/ling-3.1-flash-1019` on hardac1
(inclusionAI, MIT). Card: `model-cards/llm/ling-3.1-flash-1019-iq1m.yml` (not registered in production).

## The model (from the file's metadata and tensor table)

- `bailingmoe3`, 560B total / ~25B active ("512x18B"), 72 trunk layers + 1 MTP block (block 72; `block_count` 73,
  `nextn_predict_layers` 1), hidden 4096, 64 heads, vocabulary 157,184 (gpt2 BPE, pre `bailingmoe2`), context 262,144
  in the file (1M claimed with YaRN-free extrapolation by the model's makers; the engine plans what the cards hold).
- **Kimi Delta Attention** on 63 layers (all but 7, 15, ..., 71): q, k, v each a 4096 -> 8192 projection, a causal
  depthwise convolution of 4 taps and SiLU, q / k L2-normed per head (eps 1e-6 inside the root); the decay gate per
  channel `g = -5 * sigmoid(a_h * (f_a x + dt_bias))` (`f_a` full rank: no LoRA), beta `sigmoid(W_beta x)` a head; the
  delta-rule scan of glm5next's (state [64][128][128] a sequence); the output `rms_norm(o) * w * sigmoid(g_a x)`, then
  `W_o`. Identical in form to GLM-5.3's KDA (docs/glm5next.md), only the gate's sign convention differs (llama.cpp's
  graph multiplies by `ssm_a` as stored; the shared kernel takes `-A`: the engine negates it at load).
- **Gated MLA** on 9 layers: DeepSeek-V3's shapes (q rank 1,536 with its norm, latent 512 + 64 rotated, nope 128, value
  128, k_b / v_b per head), NORM RoPE (pairs of adjacent values) at base 6e6 on the 64, scale 1/sqrt(192); then a
  sigmoid gate a head (`attn_gate` [4096 -> 64], float32) on the value output before `W_o`.
- **FFN**: layers 0-3 dense SwiGLU of 10,240; layers 4-71 MoE: 512 experts of 1,280, top 8, sigmoid router (float32)
  with `exp_probs_b` to choose, **group-limited** (8 groups of 64; a group's score the sum of its best two biased
  values; picks from the best 4 groups), weights the unbiased probabilities renormalized x2.5; a shared expert of 1,280.
  SwiGLU clamp (llama.cpp's non-fused form: `min(silu(g), 10) * clamp(u, -10, 10)`) on the routed experts of layers
  65-71 and the shared expert of layers 64-71 (`swiglu_clamp_exp` / `_shexp`).
- Types (bartowski's "ident+crush" IQ1_M): experts gate IQ1_M (67 layers) / IQ3_XXS (1), up IQ1_M / IQ2_XS / IQ2_S /
  IQ3_XXS, down IQ1_M / IQ2_XS / IQ2_XXS / IQ3_XXS; KDA projections and attention outputs Q5_K; MLA q_a Q6_K, q_b
  Q5_K, kv_a Q8_0, k_b IQ4_NL, v_b Q8_0; shared experts Q6_K / Q8_0; embeddings and head Q8_0; norms, routers, beta,
  the MLA gate and the convolutions F32; the MTP block Q4_0. Routed experts ~135 GiB, the rest ~10 GiB.
- Chat template "Bailing V3" (`nextsycl_tok::bailing_chat`): `<role>SYSTEM</role>...detailed thinking on|off<|role_end|>`,
  `<role>HUMAN</role>` turns (the user-turn marker in `USER_TURNS`), assistant turns with their thinking kept
  (`preserved_thinking`), tool calls `<tool_call>NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n</tool_call>`
  (GLM's form, parsed by `glm_tool_calls`), tool results as one `<role>OBSERVATION</role>`. Low effort = thinking off.

## Reference

llama.cpp mainline (bailingmoe3 since PR 26608, 2026-08-17; the checkout 59b7165 of 2026-12-03 at
`~/src/llama.cpp-ling`), CPU only, `reference/ling3/l3-dump.sh` (the tool is `reference/inkling2/ink-dump.cpp`: one
pass's named tensors as float32, then greedy tokens with their top-1 / top-2 gaps), in a container capped at 28 GiB.

## Parity (2026-12-03, B65 + B70, `nextsycl llm check`, `generate --ids`, `generate --score`)

Two prompts in the model's own chat template (thinking off): `short` "What is the capital of France? Answer in one
sentence." (33 tokens) and `medium` "Write a short paragraph about the history of the bicycle." (32 tokens).

| check | result |
|---|---|
| teacher-forced (`NS_L3_FORCE`: each layer fed the reference's own input), medium | every `kda_out` cosine >= 0.99980, every `mla_out` >= 0.99990, every `l_out` >= 0.99995 (layer 71's dump has one row: llama.cpp prunes to the output rows there), result_norm 0.999987, **logits 0.999984** |
| free-running (each layer on its own output), short | layers 0-9 >= 0.9998, drifting to 0.97-0.99 by layer 50-70 (the IQ1_M weights against the CPU's Q8_K activations: noise, as the teacher-forced run shows); logits 0.9754, the same next token ("The", 26.12 against 18.96) |
| free-running, medium | logits 0.9941, the same next token |
| greedy, medium, 48 tokens against llama.cpp's | **the same 18 tokens up to the reference's own near tie** (position 18: "created" / "introduced", the reference's top-1 / top-2 gap 0.034); the text after it the same words again ("...Karl Drais introduced the \"draisine,\" a two-wheeled, pedal-less contraption that riders pushed along the ground with their feet. The design evolved through") |
| the reference's 48 tokens teacher-forced (`--score`) | the likeliest token the reference's at 44 of 48 (91.7%; the misses at its near ties, gaps 0.034, 0.265, 0.323...), perplexity 1.13 |
| short, greedy | "The capital of France is Paris." and the end of the turn - the same 8 tokens as llama.cpp |
| verify rows (`spec-check`, 2-row passes, 15 positions) | **0 difference** in 30 of 30 rows (the float32 products - router, beta, the MLA gate - go a row at a time at decode widths: oneMKL picks its kernel by the row count, which first left 2-row passes 8.3e-2 off) |
| a prompt's last token alone after the rest, against the whole prompt at once | logits cosine 0.9933 (medium; the half GEMM of prompt passes against the Q8_1 products of decode, through 72 layers) |

## Speed

All on hardac1, B65 (layers 0-27) + B70 (28-71), `llm generate --gpu 1,0 --effort low --temp 0 --ignore-eos`, each rung
a fresh process (the load, ~37 s, not counted), prompts from the repository's docs to length (`doc2k` 7,600
characters = 2,826 tokens, `doc8k` 30,000 = 10,434, `doc32k` 120,000 = 37,767) asked for a five-point summary, `code`
an 8,000-character Rust excerpt (2,491 tokens) to explain and test, `prose` a one-line story request (43 tokens).
pp = prompt processing, tg = token generation (128 tokens; code and prose 256). Placement from an expert profile of six
decode runs (code, prose, explanation, essay, refactor, summary; 1,500 tokens) copied fresh for each rung.

### Round 1: plain decode, the silo's fused experts (2026-12-03, 262570d)

Pinned 24 GiB (`NS_L3_PIN_GIB`), warm tier 8 GiB (`NS_L3_CACHE_GIB`); VRAM 23.8 + 21.1 GiB of experts. MemAvailable's
low over the ladder 34.8 GiB.

| prompt | pp | tg | experts on the cards (decode) |
|---|---:|---:|---|
| doc2k | 142 tok/s | 9.2 tok/s | 94% / 91% (B65 / B70) |
| doc8k | 188 tok/s | 8.7 tok/s | 93% / 90% |
| doc32k (37.8K) | 193 tok/s | 8.5 tok/s | 93% / 90% |
| code | 150 tok/s | 10.3 tok/s | 95% / 93% |
| prose | 15 tok/s (43 tokens) | 13.1 tok/s | 96% / 96% |

The profile first (no profile, the same prose-class prompts): tg 8.9 the first run, 11.7-12.7 as it filled.

Where a decode token goes (`NS_PROFILE=1`, prose, 64 tokens; each lap waits for the GPU, so the parts add up to more than
a token takes): KDA / MLA projections 27% (23.8 ms a token: 63 layers x 6 matrices of 8192 x 4096 in Q5_K = 8.7 GB at
~360 GB/s through the shared products), expert reads 42%, expert products 20%, router 3%, attention / scan 4%.

### Round 2: pinned 36 GiB, the copy of the qwen35 silo's products tried (2026-12-03)

A/B on prose and doc2k, 128 tokens, the same profile:

| change | prose tg | doc2k pp / tg |
|---|---:|---:|
| round 1 (pinned 24 GiB) | 12.2 | 141 / 8.7 |
| pinned 32 GiB | 13.5 | 158 / 10.3 |
| the silo's fused experts off (`NS_L3_FUSED=0`, pinned 24) | 10.9 (-11%) | |
| the decode products through a copy of the qwen35 silo's (minimaxm3's mm3q, renamed), pinned 24 | 9.3 (-24%) | 142 / 8.7 |

The copied products lost (on Ling's 8,192-row KDA matrices and 4,096-row outputs they ran slower than the shared
Q5_K kernel): removed, not kept behind a switch. The card takes pinned 36 GiB (`NS_L3_PIN_GIB`): MemAvailable's low
over the ladder below 18.1 GiB, above the box's 8 GiB floor with room for another job's memory.

The ladder at pinned 36 GiB, warm tier 8 GiB (VRAM 23.8 + 21.1 GiB, pinned 36 GiB of experts: ~83 of ~119 GiB):

| prompt | pp | tg |
|---|---:|---:|
| doc2k (2,826 tokens) | 165 tok/s | 11.0 tok/s |
| doc8k (10,434) | 217 tok/s | 10.5 tok/s |
| doc32k (37,767) | 214 tok/s | 10.1 tok/s |
| code (2,491) | 181 tok/s | 12.5 tok/s |
| prose (43) | 22 tok/s | 15.2 tok/s |

tg falls little with context: KDA's state is fixed, and the 9 MLA layers' caches are small (1,152 bytes a position a
layer). pp is the experts' reads: a 4,096-row pass touches nearly every expert of every layer, and the ~36 GiB off the
cards and out of the warm tier stream from the drive once a pass.

### The drafter's bound (the lead's method, docs/drafters.md)

The file carries its MTP block (block 72: an MLA layer, 512 experts in Q4_0, 4.4 GiB, and the shared head), and
vultr/Ling-3.1-flash-1019-GGUF an `mtp-*-Q8_0.gguf` (10 GB); AQ-MedAI/Ling-3.1-flash-DSpark a 2.3 GB DSpark drafter.
Before building any, the bound: verify passes of 1, 2 and 3 rows over the model's own 300 greedy tokens of prose
(`generate --score`, `NS_SCORE_ROWS`), pinned 36 GiB:

| rows a pass | ms a pass | T_k / T_1 | experts touched a pass (all layers) |
|---:|---:|---:|---:|
| 1 | 65.6 | 1.00 | 573 |
| 2 | 99.7 | 1.52 | 910 |
| 3 | 135.8 | 2.07 | 1,212 |

The draft pass D: one MLA layer, its MoE and the 0.64 GiB head - ~3-5 ms with its experts resident, but its 4.4 GiB of
experts do not fit beside the trunk's (VRAM is full), so from pinned memory or the drive ~10-18 ms. One draft a step:
gain = (1 + a) / (T2/T1 + D/T1) - 1. At D = 5 ms: +12.8% at a = 0.8, break-even a = 0.60; at D = 15 ms: +2.9% at
a = 0.8, break-even 0.75. The bound clears 10% only with the block's experts resident (taking 4.4 GiB of VRAM from the
trunk's experts, which costs file reads of its own) and acceptance near 0.8: **not built**.
