# Looped Qwen3.8-27B (sliderforthewin's adapter) on the qwen35 engine

`sliderforthewin/Looped-Qwen3.8-27B` (huggingface.co, MIT): a 240 MB adapter (62.85 M float32 parameters, 682 tensors)
that runs the frozen Qwen3.8-27B's layers 24..39 again, T passes in all, with a little learned glue between the
passes, plus a calibrated copy of the model's own MTP head. Not a new architecture: an option of the `qwen35` engine
(`llm/qwen35`, `NS_Q35_LOOP*`), over the GGUFs nextsycl already serves. This is an *attempt* (the user's word): this file
says what it is, how it was checked and whether it pays.

**Verdict (2026-11-30, B65):** it works and it is exact - T = 1 is the stock engine byte for byte, T = 2 / 3 match the
plugin's own code on the CPU to 3.5e-4 at the last layer, verify passes equal one-row decode, the prompt cache carries the
extra passes. It does not pay here: T = 3 costs 35 % of pp and 38 % of tg (96 layers a token), the calibrated MTP head
drafts worse than the GGUF MTP on our Q4_K_M target, and on a small greedy AIME / LiveCodeBench check the looped model did
not think less (T = 3 +9 % tokens, T = 2 2x); it fixed the one problem stock got wrong. Sampled as the authors measured
(temperature 1.0, top-p 0.95, top-k 20, 32K, 2 seeds x 9 problems, B70) it was no better: 15 of 18 right against stock's
16, thinking tokens +38-49 % on the problems all solve, up to 1.5x the decode time. The GPU probe shows the extra time is the
extra layers' own weights; the adapter's launches were trimmed (43ba112: its products 3.27 -> 1.70 ms a token), and the CPU
flame graphs show the host waiting on the GPU. Cards `qwen3.8-27b-q4-looped` / `-q8-looped` exist, unregistered.

Sources read (the code, not the READMEs' prose): github.com/jasontitus/loopedqwen at 7c8cecc -
`vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py` (the serving forward pass, its per-pass caches),
`layers.py` (the pre-folded modules), `loop_guards.py` (LoopCD-Hidden), `looped_qwen38.py` (the MLX training model the
plugin says it matches bit for bit), `speculative.py` (the MTP head and how it drafts); llama.cpp's
`conversion/qwen.py` (how the GGUF's DeltaNet heads are ordered - the adapter is in Hugging Face's order).

## Files (hardac1: `/var/mnt/4TBSSD/nextsycl-models/looped-qwen3.8-27b/`)

| file | bytes | what | SHA-256 (checked against the repo's SHA256SUMS) |
|---|---:|---|---|
| `v3.1/ckpt_200.safetensors` | 251,489,886 | v3.1 adapter (the vLLM plugin's default), `T_max` 4 | f2f8e31f...42fd1ec1f6 OK |
| `v3.1/ckpt_200.json` | 528 | its loop_config | 01e3d097...068d61fb OK |
| `ckpt_final.safetensors` | 251,489,982 | v3 adapter (step 250, RLVR stage 2), no `T_max` | 0983e9d8...918596 OK |
| `ckpt_final.json` | 543 | its loop_config | 6087606f...40370b OK |
| `model-mtp.safetensors` | 849,400,409 | the calibrated MTP head, 15 bfloat16 tensors | e058c248...2001fa5b77a OK |

(The README's table gives `v3.1/ckpt_200.json` a different hash, `...c93c2cde40e...06801fb`; SHA256SUMS and the file agree, the
README has a typo.) Both json files: `core_start 24, core_end 40, mode gated_workspace, mixer_rank 128, entry_rank 128,
lora_rank 16, lora_alpha 32, lora_targets routing_and_out, coda_lora_layers 12, per_pass_conditioning true, max_passes 8`
(the pass gates have 7 slots).

## The forward pass (T >= 2; T = 1 is the stock model, nothing of the adapter runs)

Hidden size H = 5,120; core layers C = 24..39 (12 DeltaNet + 4 full attention: 27, 31, 35, 39); coda = 40..63.

```text
x = layers 0..23 (embed ...)                          anchor = x
m0 = layers 24..39 on anchor                          (pass 0: the stock layers, no adapter, the stock caches)
for p = 1 .. T-1:                                     (p_idx = p-1, rem_idx = T-1-p; slots clamped, below)
    x = entry_p(anchor, m_{p-1})
    for each core layer i (24+i):  x = mix_{p,i}(x, m_{p-1});  x = layer_{24+i}(x) with the pass-p LoRAs, its pass-p caches
    m_p = x
x = LoopCD(m_{T-1}, m_ref)                            (when omega != 0; m_ref = m_{T-2} "prev", or m0 "first")
x = layers 40..63 on x, layers 40..51 with the coda LoRAs (only when T > 1)
logits = output(output_norm(x))
```

`x` is always the whole residual stream (vLLM's `hidden + residual`), as the engine keeps it.

- **entry** (`PreFoldedWorkspaceEntry`, float32): `ns = rms_norm(m_{p-1}) * norm_s` and `na = rms_norm(anchor) * norm_a` (eps
  1e-5, `StandardRMSNorm`), `s_hat = ns * rms(anchor) / rms(ns)` (rms with eps 1e-6 inside the root), `delta = ([ns | na] .
  entry_a^T) . entry_b^T` (entry_a [128, 2H], entry_b [H, 128]), `out = anchor + tanh(gs) * (s_hat - anchor) + gm * delta`
  with `gs = g_state_base + g_state_pass[pi] + g_state_rem[ri]`, `gm` likewise from `g_mix_*`.
- **mix** (`PreFoldedCrossPassMixer`, one per core layer, shared by the passes but for its gates): `u = rms_norm(m_{p-1}) *
  norm_i` (eps 1e-5), `delta = (u . mix_a^T) . mix_b^T` (rank 128), `out = x + dk * x + g * delta`, `g = gamma + gamma_pass[pi]
  + gamma_rem[ri]`, `dk = delta_kappa + dkappa_pass[pi] + dkappa_rem[ri]`. `u` is the previous pass's output, the same for
  the 16 layers of a pass; each layer has its own norm weight, so each its own `u`.
- **LoRA** (rank 16, alpha 32: scale 2), added to a projection's output: `y += (x . A^T) . (B * gate * scale)^T` with `gate = 1
  + pass_delta[pi] + rem_delta[ri]` [16] for the core passes, 1 for the coda. `x` is that projection's own input. Targets
  ("routing_and_out"): DeltaNet `in_proj_qkv` (all of q, k, v - not z), `in_proj_b`, `in_proj_a`, `out_proj`; full attention
  `q_proj` (all 12,288 rows: each head's query and its gate), `k_proj`, `v_proj`, `o_proj`; the MLP's `up_proj` and
  `down_proj` (not gate). Every target is a whole matrix of the engine (its `qkv`, `beta`, `alpha`, `out`, `q`, `k`, `v`, `o`,
  `up`, `down`): no slices.
- **pass slots**: `pi = clamp(p-1, 0, cap)`, `ri = clamp(T-1-p, 0, cap)`, `cap = min(slots-1, T_max-2)` when the json has
  `T_max` (v3.1: 4, so cap 2), else `slots-1` (6). The gates are folded once at load per pass (`tanh` of gs included), as the
  plugin does.
- **LoopCD-Hidden** (arXiv 2610.02185; the plugin's default: T >= 3, omega 0.15, ref "prev", rms match on; omega 0 for T < 3
  unless set): `h = m + omega (m - m_ref)`, then `h *= rms(m) / rms(h)` (eps 1e-6). No cache, no extra products. The plugin's
  default applies it to every token (no `<think>` ids configured: `VLLM_LOOPED_THINKING=1` is the batch-wide switch); so do
  we. The outlier guard and the Riccati damper are off by default there and not ported.

### The DeltaNet heads' order

llama.cpp stores the value heads tiled (`[k0 v0, k1 v0, ..., k15 v0, k0 v1, ...]`) where Hugging Face groups them by key
head (`[k0: v0 v1 v2, k1: ...]`; 16 key heads, 48 value heads, 3 per key head) - `_LinearAttentionVReorderBase` in
`conversion/qwen.py`. GGUF head `j * 16 + k` is HF head `k * 3 + j`. The adapter is in HF's order, so at load the engine
permutes: the value rows of `in_proj_qkv`'s B (rows 4,096.. in heads of 128; the q / k rows stay), the rows of
`in_proj_b` / `in_proj_a`'s B (heads of 1), and the columns of `out_proj`'s A (heads of 128). Full attention, the MLP and
the norms need nothing.

## Caches and state per pass

Each extra pass runs the core layers with **their own caches** (the plugin gives every extra pass's layers their own vLLM
prefix, so vLLM allocates a KV cache and a DeltaNet conv / recurrent state per pass): pass p's attention at a position
attends to pass p's keys of the earlier positions, and pass p's recurrence carries pass p's state. Pass 0 uses the stock
caches. So a session holds, beside the stock model's:

| per extra pass | size | 2K | 8K | 40K |
|---|---|---:|---:|---:|
| 4 full-attention layers' K and V (4 kv heads of 256, half) | 16 KiB a position | 32 MiB | 128 MiB | 640 MiB |
| 12 DeltaNet layers' state (48 x 128 x 128 float32) + conv (3 x 10,240 float32) | 37.4 MiB | 37.4 MiB | 37.4 MiB | 37.4 MiB |

(the stock model: 64 KiB a position + 150 MiB.) T = 3 adds two such sets: +25 % KV each pass. The verify snapshots for
drafts (engine-wide, not per session) grow by `drafts x 37.4 MiB` a pass. The adapter itself is float32 on the card.

## Plan

1. `llm/qwen35/src/looped.rs`: settings (`NS_Q35_LOOP` = T, `NS_Q35_LOOP_ADAPTER` = the safetensors, its json beside it,
   `NS_Q35_LOOP_OMEGA`, `NS_Q35_LOOP_CD_REF`), the folding and the head reorder as pure host code with unit tests, the
   upload. `NS_Q35_LOOP_MTP` = the calibrated head.
2. engine.rs: a pass walks a schedule (layers 0..39, then 24..39 again per extra pass, then 40..63) instead of the layers;
   the LoRAs are optional arguments of `full` / `linear` / the FFN; sessions, snapshots, rollback, copy, save / restore
   carry the extra passes' states. One session a pass (`steps_together` false), no graphs, MTP only (EAGLE / DSpine read
   layers the loop changes). The core layers must sit on one GPU (a split is planned around them).
3. Silo kernels (`kernels/llm/qwen35/silo/loop.cpp`): the entry's combine, the mixer's update, LoopCD - row-wise float32.
   The products are oneMKL's `ns_gemm` (rank 16 / 128) and the shared `ns_rms_norm`; no shared kernel changes.
4. Checks: T = 1 against the stock engine (the same code path: bytes); T = 2 / 3 against a CPU reference
   (`reference/looped-qwen38/`) that runs layers 24..63 + the adapter from our dumped layer-23 state with weights
   dequantized from the Q8_0 GGUF (one layer at a time), per pass and at the output, through `nextsycl llm check`.
5. Speed on the B65 (pp and tg at 2K / 8K / 40K), the calibrated MTP's acceptance, a small thinking-token comparison.

## Prompt caching (CONTRIBUTING rule 1)

Looping changes nothing about what a checkpoint is for: a position's state is still all the caches the next token reads,
now including the extra passes' K / V and DeltaNet states, so `save` / `restore` / `copy_session` carry them (after the
stock layers' buffers) and a mounted prefix continues exactly. The cache fingerprint names the loop (T, the adapter file,
omega, ref) and the MTP head, so a checkpoint made under one setting is never mounted under another (T = 1 keeps the
stock fingerprint: it is the stock model). A checkpoint costs the table above more bytes.

## What was built

- `llm/qwen35/src/looped.rs`: the settings (`NS_Q35_LOOP`, `_ADAPTER`, `_OMEGA`, `_CD_REF`, `_MTP`, `NS_Q35_MTP_CHAIN`), the
  checkpoint's json, the per-pass folding (`tanh(g_state)`, the mixers' gamma / delta_kappa, the LoRAs' `B * gate * alpha/r`),
  the value-head reorder, the schedule, the upload (float32, 0.26 GiB for T = 3: A once, B once a pass), unit tests for each.
- `engine.rs`: a pass walks `schedule` - (layer, pass) pairs: 0..39, 24..39 per extra pass, 40..63; before an extra pass the
  entry, before each of its layers the mixer; the LoRAs are an optional argument of `full` / `linear` / the FFN; LoopCD after the
  last pass. Sessions hold `loops` (an extra pass's 16 layer states), and the snapshots, rollback, copy, reset, save / restore
  carry them. Looped: one conversation a pass (`steps_together` false, `forward_batch` one by one), no graphs, MTP only.
- `kernels/llm/qwen35/silo/loop.cpp`: `ns_q35_loop_entry`, `_mix`, `_cd` (row-wise float32) and `_gemv`, the adapter's products
  for decode and verify rows: each output summed in one order whatever the rows, so a verify pass equals one-row passes (with
  oneMKL there, `spec-check` showed 1.25e-2 between a 4-row verify and one-row decode; with `_gemv`, 0). Prompt chunks use
  oneMKL's `ns_gemm`. No shared kernel changed.
- The calibrated MTP head: `model-mtp.safetensors` read as Qwen3.8's own MTP layer, its matrices made Q8_0 on the host (as the
  DSpine draft's), its norms with the MLX offset rule (`+1` when the mean is under 0.5), the model's own embedding and head; it
  reads the hidden state *before* the output norm (`looped_qwen38.py`: `mtp_hidden_state_mode = "pre_norm"`) and a chained
  draft reads that same state again (`speculative.py: _draft_with_mtp`), where llama.cpp's MTP reads the normed state and chains
  on its own output.

## Parity

All on the B65 (GPU 1), Q8_0 GGUF, the 17-token prompt of the stock check (`/var/mnt/2TBSSD/qwen38-27b/dump-q8`), v3.1 adapter.

- **T = 1 is the stock engine**: the stock binary (1db46da) and this one, Q4_K_M, a 2,187-token prompt and 128 greedy tokens
  with MTP: the prompt's logits byte for byte the same (md5 44f9a2cf...), the same text, the same drafts (86 of 106), with
  `NS_Q35_LOOP=1` set or unset. The stock layer check against llama.cpp is unchanged (l_out-0..62 cos >= 0.99993).
- **T = 2 and T = 3 against the CPU reference** (`reference/looped-qwen38/ref.py`: the plugin's own `PreFoldedWorkspaceEntry`,
  `PreFoldedCrossPassMixer`, `fold_lora_pair`, `outlier_guarded_loopcd_hidden`; transformers-style Qwen3.5 layers in HF's head
  order; the engine's own layer-23 state as the anchor), `nextsycl llm check` on every tap:

  | | T = 2 (omega 0) | T = 3 (omega 0.15, prev) |
  |---|---|---|
  | pass 0, l_out-24..39 | rel err 8.2e-5 .. 2.5e-4 | the same |
  | each entry (`loopP-entry`) | 5.0e-6 | 3.9e-6, 4.6e-6 |
  | extra passes, `loopP-l_out-24..39` | 8.1e-5 .. 2.6e-4 | up to 2.6e-4 |
  | `loop-cd` | - | 2.9e-4 |
  | coda l_out-40..63 | 2.5e-4 .. 3.4e-4 | up to 3.5e-4 |
  | next token | " climbed" = reference | " climbed" = reference |

  (cosine 1.000000 everywhere.) The adapter moves the stream far more than that: T = 2's layer 63 against the stock model's is
  6.5e-2 apart, its extra pass's output 8.9e-2 from pass 0's. And the check sees a wrong head order: the reference with the
  DeltaNet LoRAs left in the GGUF's order (`LQ_SCRAMBLE_HEADS=1`) is 1.1e-2 from the right one at layer 63 - 30x the engine's
  error.
- **Verify rows**: `nextsycl llm spec-check` (4-row verify passes against one-row decode, 24 steps) at T = 3: max |diff| 0,
  top-1 the same in 84 of 84 rows (as the stock engine). Rollback through the extra passes' snapshots is exact (MTP and plain
  greedy text agree: below).

## Speed (B65, GPU 1)

Q4_K_M (`Qwen3.8-27B-UD-Q4_K_M.gguf`), one session, `nextsycl llm generate --prompt-file P --max 256 --ignore-eos` (greedy),
prompts of 2,187 / 7,940 / 39,973 tokens (bench/v1's document, repeated), one run each (single runs on this card vary up
to ~10 %). pp = the prompt's tokens / its time (load not counted), tg = the 256 generated tokens / their time; acceptance =
drafts accepted of drafted (3 drafts a step). Script: the build copy's `work/bench.sh`, results `work/bench1/`.

| | pp 2K | pp 8K | pp 40K | tg 2K | tg 8K | tg 40K | accepted 2K / 8K / 40K |
|---|---:|---:|---:|---:|---:|---:|---|
| stock (T = 1), no MTP | 743 | 831 | 491 | 17.8 | 16.1 | 13.2 | - |
| stock, GGUF MTP | 845 | 816 | 474 | 37.9 | 32.7 | 28.4 | 83 / 83 / 85 % |
| stock, calibrated MTP | 840 | 814 | 473 | 24.9 | 22.5 | 18.0 | 56 / 54 / 53 % |
| T = 2, no MTP | 667 | 649 | 388 | 13.6 | 12.6 | 10.3 | - |
| T = 2, GGUF MTP | 658 | 638 | 376 | 28.5 | 27.3 | 24.4 | 84 / 85 / 86 % |
| T = 2, calibrated MTP | 657 | 637 | 376 | 20.8 | 18.4 | 15.8 | 58 / 55 / 56 % |
| T = 3 + LoopCD, no MTP | 551 | 535 | 321 | 11.2 | 10.6 | 8.5 | - |
| T = 3 + LoopCD, GGUF MTP | 544 | 528 | 313 | 23.4 | 24.9 | 19.4 | 82 / 87 / 83 % |
| T = 3 + LoopCD, calibrated MTP | 545 | 528 | 313 | 18.0 | 16.0 | 13.1 | 58 / 56 / 56 % |

(The first stock run, no MTP at 2K, read the model cold: its pp 743 against 845 warm.) The greedy text is the same with no
MTP, the GGUF MTP and the calibrated one at each T (md5 of the 256 tokens, 2K and 8K): drafts and rollback through the extra
passes are exact.

- **The cost is the layers**: T = 2 runs 80 layers a token, T = 3 96 (+25 % / +50 %), and the speeds follow: pp -22 % / -35 %
  against the stock model with MTP at 2K, 8K and 40K alike; tg -24 % / -37 % without MTP at 2K, -25 % / -38 % with the GGUF MTP
  (whose acceptance the loop leaves at 82-87 %). The adapter's own work (rank-16 / 128 products, the row steps) is small beside 16 more layers of weights.
- **The calibrated MTP head loses to the GGUF's on this engine**: 53-58 % of its drafts accepted against 82-87 %, at every T,
  so tg 18.0 against 23.4 at T = 3, 2K. Its claim (3.57 accepted a round) was on MLX with bfloat16 weights; here the target is
  Q4_K_M, the head Q8_0, and it reads the pre-norm state as its code says (diagnostics below).

### The calibrated MTP head against the GGUF's

T = 2, Q4_K_M, the 2K prompt, 256 greedy tokens (`work/mtpdiag.sh`, B65):

| head | drafts a step | input / chain | accepted | tg |
|---|---:|---|---:|---:|
| GGUF MTP (Q4_0, its own Q3_K head) | 1 | normed / - | 122 of 134 (91 %) | 21.2 |
| calibrated (Q8_0, the model's head) | 1 | pre-norm / - | 119 of 137 (87 %) | 19.8 |
| calibrated | 1 | normed (`NS_Q35_MTP_INPUT=normed`) / - | 120 of 135 (89 %) | 20.5 |
| GGUF MTP | 3 | normed / its own output | 177 of 210 (84 %) | 28.5 |
| calibrated | 3 | pre-norm / the target's state again (their `_draft_with_mtp`, the default) | 146 of 250 (58 %) | 20.8 |
| calibrated | 3 | pre-norm / its own output (`NS_Q35_MTP_CHAIN=own`) | 165 of 229 (72 %) | 24.9 |

So the head itself works (its first draft is as good as the GGUF head's: 87-89 % against 91 %, and the pre-norm / normed
input makes little difference), and what costs it is the chain: re-reading the target's last state for drafts 2 and 3 (what
`speculative.py` does unless the head is "widened") is a poor guess at positions it was not trained for, and even chained
on its own output it trails the GGUF head. The adapter's 3.57 accepted a round were measured on MLX against the bfloat16 /
8-bit model; against our Q4_K_M target the GGUF MTP is the better draft at every T, so the cards use it.

## Prompt caching on the box

A T = 3 server of the build copy (127.0.0.1:8199, Q4_K_M, B65), three chat turns (`work/cache.sh`): the third turn's request
`224 prompt tokens (168 reused from cache, 56 fed)`, and its answer byte for byte the same as with the cache off
(`--prompt-cache-mib 0`: md5 06dd3490... both). (The second turn reused nothing because the 33-token first prompt was too
short to be checkpointed - the server's rule, not the loop's.)

## Memory

Loaded on the B65 (`llm check`, Q8_0): 25.6 GiB with the adapter (0.26 GiB of it, float32). A session adds, per extra pass,
16 KiB a position of half K / V (4 full-attention layers) and 37.4 MiB of DeltaNet state; with MTP the verify snapshots grow by
3 x 37.4 MiB a pass (engine-wide). For one session:

| | stock | T = 2 | T = 3 |
|---|---:|---:|---:|
| KV, 2K | 128 MiB | 160 MiB | 192 MiB |
| KV, 8K | 512 MiB | 640 MiB | 768 MiB |
| KV, 40K | 2.5 GiB | 3.1 GiB | 3.75 GiB |
| DeltaNet states | 150 MiB | 187 MiB | 224 MiB |
| snapshots (3 drafts) | 0.44 GiB | 0.55 GiB | 0.66 GiB |
| adapter | - | 0.25 GiB (A once, B once a pass) | 0.26 GiB |

A checkpoint (prompt cache) of a position grows the same way: +25 % of its KV bytes and +37.4 MiB a pass.

## Thinking tokens and answers (a small check, not a benchmark)

Q4_K_M on the B65 with the GGUF MTP, greedy (`generate`'s default: temperature 0), thinking on (the chat template opens
`<think>`), up to 16,384 tokens, v3.1 adapter; eight AIME 2024 / 2025 problems with known answers and one LiveCodeBench-style
program (exactly-k-distinct subarrays, n up to 2 x 10^5), judged against a brute force on 200 random cases plus a 2 x 10^5
case for time. Tokens = everything generated (thinking and answer). Script `work/quality.sh` / `quality2.sh`, outputs
`work/qual1/`, `work/qual2/`.

| problem (answer) | stock: tokens, answer | T = 2: tokens, answer | T = 3 + LoopCD: tokens, answer |
|---|---|---|---|
| AIME 24 I-1 Aya's walk (204) | 1,225 204 | 1,559 204 | 1,280 204 |
| AIME 24 I-2 log_x(y^x) (25) | 2,030 25 | 1,319 25 | 1,368 25 |
| AIME 25 I-1 bases 17_b \| 97_b (70) | 630 70 | 1,029 70 | 1,055 70 |
| AIME 24 II-1 Aimeville (73) | 1,251 73 | 1,273 73 | 1,243 73 |
| LCB-style k-distinct subarrays | 1,045 right (200/200, 0.1 s) | 2,162 right | 2,021 right |
| AIME 24 I-4 lottery (116) | 999 116 | 1,192 116 | 1,176 116 |
| AIME 24 I-7 max Re (540) | 1,338 540 | 1,590 540 | 1,627 540 |
| AIME 24 II-4 2x3 digit grid (45) | 2,471 **55 (wrong)** | 12,599 45 | 2,218 45 |
| AIME 25 I-15 a^3+b^3+c^3 mod 3^7 (735) | 16,384, no answer (cap) | 16,384, no answer | 16,384, no answer |
| the eight answered, tokens in all | 10,989 (7 right) | 22,723 (8 right) | 11,988 (8 right) |
| time for the eight (s) | 270 | 665 | 419 |

What this shows, and what it does not: on our Q4_K_M target, greedy, the stock model already thinks briefly on these
problems (630-2,500 tokens, not the 20,000 of the adapter's 80K-budget sampled runs), and the loop does **not** cut thinking
tokens: T = 3 used 9 % more on the eight it answered, T = 2 twice as many (one problem took 12.6K). It did turn the one stock
miss into a right answer at both depths (the 2x3 grid: stock 55, looped 45), and nothing it had right went wrong. Nine
problems at temperature 0 are far too few to call accuracy either way; the claimed ~50 % fewer thinking tokens does not show
up here. Time per answer goes the other way: the extra layers make each token 25-38 % slower, so T = 3 took 1.55x the stock
time for these eight (419 s against 270).

## What is left

- **Sampling**: the adapter's numbers are temperature-1 runs with 80K budgets; ours are greedy with 16K. A fair test of the
  thinking-token claim is dozens of problems sampled several times each - not done.
- **Speed**: the extra passes are full layers; nothing cheaper exists without changing the model. Smaller wins: the 48
  adapter products a token (rank 16 / 128, one launch each) could be fused per layer; graphs stay off when looped.
- **Batching and drafts**: looped engines step one conversation at a time (`steps_together` false) and draft with MTP only
  (EAGLE / DSpine read layers the loop changes); a two-card split must keep layers 24-39 on one card (`NS_SPLIT` otherwise).
- **The calibrated MTP head**: kept as an option (`NS_Q35_LOOP_MTP`, `NS_Q35_MTP_CHAIN=own` is its better chain); the GGUF
  MTP is the default draft. The v3 checkpoint (`ckpt_final`, no `T_max`) loads the same way but was not checked separately.
- **Not ported**: the outlier guard and the Riccati damper (off by default in the plugin), `<think>`-span gating of LoopCD
  (the plugin applies it to every token by default; so does the engine), adaptive halting.
- The cards are not registered; serving one needs the user's word.

## Where the looped path's time goes (GPU probe, B65)

`NS_PROFILE=gpu NS_Q35_PROFILE=1`, Q4_K_M on the B65 (GPU 1), the 2K prompt + 256 greedy tokens (`work/prof.sh`; raw tables
`work/prof1/` before the fix below, `work/prof2/` after; groups summed by `work/groups.py`). Per generated token, device time;
GB/s against the probe's ceiling of 608 (`NS_PEAK_GBS`, the B70's GDDR6 - the B65 shows the same per-kernel rates here).
"Between kernels" is the device's idle time between kernels (launch gaps, plus the probe's ~2 us stamp a kernel).

Decode, no MTP (each token one pass):

| group | T = 1 | T = 3, before | T = 3, after |
|---|---:|---:|---:|
| base layers (64) | 47.7 ms, 310 GB/s | 48.0 ms, 308 GB/s | 47.7 ms, 310 GB/s |
| extra passes' layers (32) | - | 16.3 ms, 307 GB/s | 16.3 ms, 307 GB/s |
| adapter products (LoRA A / B, mixer, entry: rank 16 / 128) | - | 3.27 ms, 107 GB/s | 1.70 ms, 205 GB/s |
| adapter row steps (entry, mix, LoopCD, their RMS norms) | - | 0.61 ms | 0.12 ms |
| head | 2.39 ms, 437 GB/s | 2.39 ms | 2.39 ms |
| between kernels | 3.3-4.0 ms | 7.3 ms | 7.8 ms |
| device time a token | 54.1 ms | 78.0 ms | 75.9 ms |

With the GGUF MTP (3 drafts, ~4 rows a verify pass): T = 1 25.5 ms a generated token (base 20.2, MTP 3.2, head 1.0, gaps
1.1); T = 3 34.8 ms (base 19.8, extra passes 6.3, MTP 3.2, adapter products 1.32, row steps 0.04, head 1.0, gaps 3.1).
Prompt passes (2K): 1.17 ms a token at T = 1, 1.81 at T = 3 - 99.4 % kernels, the extra passes' layers 0.62 ms (the same
half GEMMs at 52-57 TFLOP/s as the base layers'), the adapter 0.006 ms.

- **The extra layers cost what their layers cost.** 16.3 ms for 32 layers against 47.7 ms for 64: the core layers 24-39 are
  among UD-Q4_K_M's lighter ones (more Q4_K / IQ4_XS, fewer Q5_K), so T = 3 adds 34 % of device time, not 50 %. Their
  products run at the same 307 GB/s as the base layers' (the shared silo kernels, untouched).
- **Beyond the layers** the loop lost 3.9 ms a token to the adapter (5 % of T = 3's time) and 4 ms to launch gaps (2,820
  kernels a token against T = 1's 1,430 - the extra layers' own and ~680 of the adapter's). The adapter's products were the cheap part to fix: the mixers did a weighted RMS norm and a
  rank-128 product per layer on the same m_prev (16 of each a pass, 16-19 us each, latency-bound), and the silo gemv ran
  the down LoRA's 16 outputs of 17,408 as 16 work-groups of 256 lanes (25 us at 47 GB/s) and the 5,120 outputs of 128 a lane
  each (19 us). Now (43ba112) each layer's norm weight is folded into its mix_a rows at load, a pass does one unweighted
  RMS and one [2,048 x 5,120] product for its 16 mixers, and the gemv's work-group follows K (1,024 lanes from 4,096 values,
  32 below 256; still one order a K, so verify rows = one-row passes). Adapter products 3.27 -> 1.70 ms, row steps
  0.61 -> 0.12, device 78.0 -> 75.9 ms a token. Checked: T = 1 logits byte for byte the stock binary's again, the CPU
  reference at T = 3 unchanged (3.5e-4 at layer 63), spec-check 0 of 84.
- Unprofiled tg on the B65 after the fix (`work/bench2/`): T = 3 no MTP 11.70 (11.22 before), 10.67 at 8K (10.55); with the
  GGUF MTP 25.2 (23.4), 24.4 at 8K (24.9; single runs vary ~5-10 %). The greedy text: the same with and without MTP; at 2K it
  changed once from before the fix (the folded norm rounds differently - a near-tie), at 8K not.
- What is left between kernels: ~4 ms a token at T = 3 (no MTP) above T = 1's: 2,760 kernels a token after the fix, ~615 of
  them the adapter's (mostly the LoRAs' A and B products, two a LoRA, about ten LoRAs a layer over 44 layers). Fusing each layer's LoRA B products into its base product's output, or SYCL graphs for
  looped passes (graphs are off for every pass today: no faster on the stock model), are the next steps; not done.

## Sampled, as the adapter's authors measured (B70)

The same nine problems, Qwen3.8's official thinking sampling - temperature 1.0, top-p 0.95, top-k 20 (`llm generate --top-k`,
2fa2da3) -, thinking on, up to 32,768 tokens, two seeds (11, 22) a problem and configuration: 54 runs on the **B70 (GPU 0)**,
Q4_K_M, the GGUF MTP, v3.1 adapter (stock and looped on the same card; the build from before the launch fix above - same
math). Thinking tokens = generated tokens x the text's share before `</think>` (the tokenizer's count was not at hand); all 54
closed their thinking except the capped ones. Generation time is the decode time summed (loads and prompts not counted).
Script `work/sample.sh`, outputs `work/samp70/`, table `work/analyze.py`, the program judged by `work/judge5.py`.

| | stock (T = 1) | T = 2 | T = 3 + LoopCD |
|---|---:|---:|---:|
| right, of 18 | 16 | 15 | 15 |
| mean generated tokens (18 runs) | 4,940 | 4,736 | 5,474 |
| mean thinking tokens (18 runs) | 4,525 | 4,143 | 4,958 |
| mean thinking tokens, without AIME 25 I-15 (16 runs) | 994 | 1,376 | 1,481 |
| runs at the 32K cap | 2 | 1 | 2 |
| generation time, 18 runs | 33.3 min | 34.7 min | 49.2 min |

- Misses: all three missed AIME 25 I-15 (735) twice - stock and T = 3 ran to the cap both times, T = 2 answered 147 once and
  hit the cap once. Both looped depths wrote a wrong program for the k-distinct subarrays with seed 22 (153-159 of 200
  cases); stock's two were right. The 2x3 grid that greedy stock got wrong, every configuration got right sampled
  (2,548-10,277 tokens).
- The greedy runs (above, B65) and these agree: on the problems all three solve, the looped model thinks **more**, not less
  (thinking tokens +38 % at T = 2, +49 % at T = 3 sampled; generated tokens +107 % / +9 % greedy). Only counting the runs that hit the cap does T = 2 come out
  8 % under stock - one capped run fewer, not shorter thinking.

**Verdict on the ~50 % claim**: it does not hold on this setup. With their sampling and a 32K budget the looped Qwen3.8-27B
used as many or more thinking tokens than the stock model, was no more accurate (15 of 18 against 16), and took up to 1.5x
the decode time. The adapter's numbers come from 80K budgets, bfloat16 / 8-bit weights and 30-500 problems a suite; our
Q4_K_M target, 32K and 9 problems x 2 are a small sample, but nothing in it points toward halving.

## CPU flame graphs (B70)

`perf` is not on hardac1's host and `sudo` is not used; `perf_event_paranoid` is 2, which lets a user profile their own
processes in user and kernel mode without kernel symbols. Fedora 44's `perf` runs in its own rootless container
(`localhost/lq-perf`, `--pid=host`, seccomp unconfined) beside the engine's container - the same rootless user namespace,
so `perf record -p` on the engine's process is allowed (a host process is not: "No such process"). `work/perfwatch.sh`
finds this build copy's engine container on the card, records 40 s from 40 s into the run at 499 Hz with call graphs, and
renders Brendan Gregg's FlameGraph by thread (`stackcollapse-perf.pl --tid`, `flamegraph.pl`) plus a flat report.

The pair (`work/flamepair.sh`): the same sampled decode (AIME 25 I-15, temperature 1.0, top-p 0.95, top-k 20, seed 33, the
GGUF MTP, the build after the launch fix) on the B70, stock against T = 3 + LoopCD:

- `docs/ports/looped-qwen38/flame-pair-T1.svg`, `flame-pair-T1.report.txt` (stock, tg 41.4 over the run)
- `docs/ports/looped-qwen38/flame-pair-T3.svg`, `flame-pair-T3.report.txt` (T = 3)
- earlier, in the sampled runs: `work/flame-T1-fp.svg` (stock, frame pointers), `work/flame-T3.svg` (T = 3, DWARF unwinding)

What they show: about 80 % of the engine process's CPU samples are in the kernel (the GPU driver's ioctl / wait paths -
`[k]`, no names under kptr_restrict) and most of the rest in the Level Zero driver and SYCL runtime threads; the engine's own
Rust code is 1.4-2.5 % (its largest piece is the host sampler's partial sort of the vocabulary for top-k). Stock and T = 3
look the same: the host thread spends its time submitting kernels and waiting for the GPU, so the looped path is not
CPU-bound - its cost is the GPU time in the probe tables above. (The oneAPI libraries inside the run image carry no symbols
the perf container can read, so most user-space frames show as addresses; the split by kernel / DSO is what is reliable.)
GPU probe tables: `docs/ports/looped-qwen38/probe-before-T3-nomtp.txt`, `probe-after-*.txt` (B65).
