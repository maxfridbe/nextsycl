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

Open: the check's last-layer taps (`ffn_moe_out-39`, `l_last-39`) compare at ~0 in both runs while `hc_mixed-39` and the
logits are 0.97: likely the reference's last-layer rows/taps differ (output-row pruning), not yet proved. `attn_output-N`
tap semantics were changed to the block output after the first run and not re-run.

## Speed (B70, one card, UD-Q4_K_XL, plain engine, no graphs / no silo)

| context | pp | tg | notes |
|---|---|---|---|
| 35-token prompt | 197.6 tok/s (tiny) | 40.9 tg (12 tokens, includes warm-up) | |
| 50,116 | 702 pp | ~21 tg (10 tokens) | KV 0.96 GiB |
| 203,867 (ctx 1,048,576) | 339 pp (600.9 s) | ~15 tg (10 tokens) | KV 20 GiB pinned host |

VRAM at the full 1,048,576 context: 23.96 GiB committed of 31.9 GiB (about 7.9 GiB free); host pinned 20 GiB, MemAvailable
stayed above 17 GiB. The B65 and the 2K / 8K / 32K rows are not yet measured.
