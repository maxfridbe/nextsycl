# Looped Qwen3.8-27B (sliderforthewin's adapter) on the qwen35 engine

`sliderforthewin/Looped-Qwen3.8-27B` (huggingface.co, MIT): a 240 MB adapter (62.85 M float32 parameters, 682 tensors)
that runs the frozen Qwen3.8-27B's layers 24..39 again, T passes in all, with a little learned glue between the
passes, plus a calibrated copy of the model's own MTP head. Not a new architecture: an option of the `qwen35` engine
(`llm/qwen35`, `NS_Q35_LOOP*`), over the GGUFs nextsycl already serves. This is an *attempt* (the user's word): this file
says what it is, how it was checked and whether it pays.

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
