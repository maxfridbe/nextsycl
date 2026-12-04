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
| verify rows (`spec-check`, 2-row passes, 11 positions) | top-1 the same in 22 of 22 rows; max |diff| / max |ref| 8.3e-2 (not bit-exact: the float32 products - router, beta, the MLA gate - go through oneMKL, which picks its kernel by the row count; a drafter would need them row by row, as glm5next does) |
| a prompt's last token alone after the rest, against the whole prompt at once | logits cosine 0.9933 (medium; the half GEMM of prompt passes against the Q8_1 products of decode, through 72 layers) |
