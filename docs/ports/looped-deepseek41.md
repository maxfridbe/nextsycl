# Looped DeepSeek-V4.1-Flash (sliderforthewin's adapter) on the deepseek41 engine

`sliderforthewin/Looped-DeepSeek-V4.1-Flash` (huggingface.co, MIT, revision d5e365f0): a 33M-parameter adapter (121 MB
float32) that runs the frozen DeepSeek-V4.1-Flash-1017's layers 24..35 again, T passes in all. Not a new architecture: an
option of the `deepseek41` engine (`NS_DS41_LOOP*`), over the Unsloth GGUFs nextsycl serves. The same author and design
as Looped Qwen3.8-27B ([looped-qwen38.md](looped-qwen38.md)), which was exact here but did not pay.

Sources read: the repo's `vllm_loop/dsv41_loop/math_ops.py` (entry_apply, loop_cd, lora_delta, the loaders),
`plugin.py` (run_looped_layers: the schedule, the per-pass caches, which LoRAs are on when), `DESIGN.md`, `loop.json`.

## Files (hardac1: `/var/mnt/4TBSSD/nextsycl-models/looped-deepseek-v4.1-flash/`)

The repo root = checkpoint `v41-000060` (the README's recommended one; `checkpoints/` holds four more, not fetched):

| file | bytes | what |
|---|---:|---|
| `loop.json` | 1,615 | core [24, 36), passes 3 (entries p1, p2), hidden 5120, hc 4, entry rank 128, LoRA rank 16 scale 2.0, delta_rms_match false, control false |
| `entry.safetensors` | 16,056,988 | per extra-pass slot: `a` [10240, 128], `b` [128, 5120], `gs` / `gm` [4, 5120] (float32) |
| `core/adapter.safetensors` | 94,214,156 | layers 24-35: wq_a, wkv, wq_b, wo_a (8 groups), wo_b, shared expert w1 / w3 / w2; `lora_a` [in, 16], `lora_b` [16, out] |
| `coda/adapter.safetensors` | 15,702,312 | layers 36, 37: the same eight sites |

SHA-256 of each checked against the repo's SHA256SUMS (all OK).

## The forward pass (T >= 2; T = 1 is the stock model and nothing of the adapter is loaded)

```text
x = layers 0..23                                  anchor = x (the 4 streams and the carried FFN mix, "pre_lag")
s0 = layers 24..35 on anchor                      (pass 0: stock, no LoRA, the stock raw-key rings)
for p = 1 .. T-1:
    x = entry_{min(p, 2)}(anchor, s_{p-1}) per (token, stream) row; its carried mix = the anchor's
    s_p = layers 24..35 on x with the core LoRAs, pass p's own raw-key rings, the indexer re-run at 24 / 28 / 32
x = LoopCD(s_{T-1}, s_{T-2} ("prev") or s_0 ("first"), omega)   (omega 0: none); the carried mix = s_{T-1}'s
x = layers 36..39 with the coda LoRAs (36, 37)
```

- **entry** (float32): `ns = s / rms(s)`, `na = a / rms(a)` (rms with eps 1e-6 inside the root, per row of 5,120),
  `s_hat = ns * rms(a) / rms(ns)`, `delta = ([ns | na] . A) . B`, `out = a + tanh(gs) * (s_hat - a) + gm * delta`
  (`gs`, `gm` per stream and element; delta rms-matched and `tanh(gm)` when `delta_rms_match`).
- **LoRA**: `y += 2.0 * (x . A) . B` on the projection's output, its own input: `wq_a` / `wkv` (before their norms), `wq_b`
  (the normed q LoRA, before rope), `wo_a` per group (the group's de-rotated heads), `wo_b`, the shared expert's gate / up
  (before SwiGLU) and down.
- **The caches**: layers 21..39 read layer 20's compressed keys and indexer keys, which the passes do not change; each
  core layer writes only its own 128-key window, so an extra pass needs only its own raw-key rings (12 layers x (T - 1)).
  The candidate source (20) is before the core: its blocks stand for every pass.

## What was built

- `llm/deepseek41/src/looped.rs`: the settings (`NS_DS41_LOOP` = T, `NS_DS41_LOOP_DIR` = the folder or its loop.json,
  `NS_DS41_LOOP_OMEGA` (default 0), `NS_DS41_LOOP_CD_REF` prev / first, `NS_DS41_LOOP_NO_LORA`), loop.json, the schedule, the
  upload (A transposed, `tanh(gs)` folded; float32 on the layer's GPU, ~120 MiB), unit tests.
- `engine.rs`: `run_layers` walks the schedule when its run holds the core (the load refuses a split inside 24..35; the
  default two-card split is at 24, so the core and coda are on the B65); the anchor and LoopCD's reference kept whole;
  `attention` / `moe` take the pass (its raw ring, its LoRAs). Sessions hold the extra rings (`Att::loops`); save /
  restore / copy carry them after each layer's own (a T = 1 checkpoint is unchanged). The cache fingerprint names the loop.
- `kernels/llm/deepseek41/silo/loop.cpp`: `ns_ds41_lr_down` / `_lr_up` (a LoRA's two products, each output summed in one
  order whatever the rows: verify rows equal one-row passes), `_loop_pair` / `_loop_combine` (the entry), `_loop_cd`.
- Card `deepseek-v4.1-flash-iq2xxs-looped` (T = 3, omega 0.3, prev; 32K context; prompt chunks of 4,096 because a pass
  keeps whole copies of a chunk's streams), not registered.

## Checks and speed

See "Sanity" below (filled from the run).
