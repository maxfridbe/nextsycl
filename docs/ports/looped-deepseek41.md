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

## Sanity (2026-12-05, B70 + B65, IQ2_XXS, greedy; `ds41s-work/p5.sh`, `p9.sh`)

| run | prompt | pp | tg | text |
|---|---|---:|---:|---|
| stock (no `NS_DS41_LOOP`) | story, 20 tokens | - | 15.36 | md5 39e9241a |
| `NS_DS41_LOOP=1` (+ the adapter's folder) | story | - | 15.27 | **md5 39e9241a: the stock text** |
| T = 3, LoopCD 0.3 prev | story | - | 10.16 | a coherent story, another opening ("Elias was the keeper of the Saltrock Light, ...") |
| T = 2, omega 0 | story | - | - | coherent ("Elias was the keeper of the Salt Rock Light, ...") |
| stock, this round's decode settings, chunks of 4,096 | the 3,249-token document ("say in one sentence what it is about") | 240.4 | 14.00 | a right one-sentence summary |
| T = 3 + LoopCD 0.3 | the same | 145.0 | 10.35 | a right one-sentence summary (worded differently) |
| T = 3 + LoopCD 0.3 | the document twice (6,494 tokens: two chunks, the two-card pipeline) | 146.0 | 9.32 | a right one-sentence summary |

- **T = 1 is the stock model bit for bit**: `settings()` returns nothing for T = 1, so not one step of the pass differs (the
  same text, md5 above).
- **Cost**: T = 3 runs 64 layers a token instead of 40 and routes the core's experts three times (decode VRAM hits 58K -> 99K
  over 256 tokens), so pp -40% and tg -26% on the 3K document, tg -34% on the short story. On this streamed model the extra
  passes' experts mostly hit VRAM (their layers were just read), which is why tg drops less than the layer count rises.
- **Not checked**: no CPU reference of the plugin's math was run (the Qwen3.8 port's `reference/looped-qwen38` has no
  DeepSeek counterpart yet), so T >= 2 is checked only by coherent text and by construction; no evaluation of whether it
  solves more or thinks less on the 2-bit quant (the authors' gains are on the MXFP4 / full-precision model). Verify
  passes (the DSpark drafter, off by default) were not run with the loop; the LoRA products sum each output in one order
  whatever the rows, as the Qwen3.8 port's `_gemv` does.
- One difference from the plugin: `wo_a`'s LoRA reads the attention output after the engine's fp8 activation simulation
  (the plugin's input is the unquantized bf16), a small change to the LoRA's input only.

## A short eval (2026-12-06): stock against T = 3 + LoopCD 0.3

Not LiveCodeBench (its harness runs the answers' code against hidden tests; not set up here): 24 problems with one integer
answer each, scored automatically - 12 easier (counting, divisibility, a recursion to trace, derangements) and 12 harder
(divisor sums, tilings, a 49-step loop to trace, two-pair poker hands, x^2 + xy + y^2 = 91), every answer computed in
Python. Prompts `ds41s-work/prompts/ev/ev01-24.txt` (+ `answers.txt`, `score.py`), runner `ev.sh` / `evdrive*.sh`. Both
arms: the exact IQ2_XXS card's settings, chunks of 4,096, 32K context, **greedy**, effort medium (thinking, budget 50),
at most 4,096 tokens (a problem not finished by then fails), a fresh process a problem, the round-3 build (`dist-f5`).
The answer is the last `ANSWER: n` after `</think>`.

| arm | solved | generated tokens | tg (all problems) | wall in decode |
|---|---:|---:|---:|---:|
| stock | 22 / 24 | 26,900 | 21.0 | 1,279 s |
| T = 3, LoopCD 0.3 prev | **23 / 24** | 22,804 (-15%) | 12.4 (-41%) | 1,842 s (+44%) |

- Both arms got every answer they finished right. Both ran past 4,096 tokens on the sum over k^2 + k + 41 being prime
  (ev05, checking primes one by one); the stock arm also on ev23 (binary representations with more 1s than 0s, 4,096
  tokens), which the loop finished right in 3,316. That one problem is the whole difference.
- Tokens a problem otherwise were close (both thought briefly at effort medium: 184-3,684 tokens), the loop's lower on the
  longer ones (ev14 1,858 against 3,684; ev21 1,278 against 1,766; ev16 912 against 1,246) and about equal on the rest
  (ev19, the 49-step trace: 2,713 against 2,690; ev24 1,237 against 1,104) - the direction of the
  authors' "fewer thinking tokens", on a tiny sample.
- **Plainly: on this set the loop does not pay.** One problem in 24, one greedy sample each, is within what any change of
  the sampled path would give; and the loop's fewer tokens do not make up for its speed (tg -41%: 64 layers a token
  instead of 40 and the core's experts routed three times), so each answer took ~44% longer. A real test of the authors'
  claim needs their setting - LiveCodeBench Med+Hard with its test harness, temperature 1.0, 32K tokens, several seeds -
  ~20 h of both cards per arm at these speeds.

## How to turn it on

The card `deepseek-v4.1-flash-iq2xxs-looped` (not registered) sets `NS_DS41_LOOP=3`, `NS_DS41_LOOP_DIR={loop_json}`,
`NS_DS41_LOOP_OMEGA=0.3`, `NS_DS41_LOOP_CD_REF=prev` and prompt chunks of 4,096 on the exact IQ2_XXS files. By hand:
`NS_DS41_LOOP=3 NS_DS41_LOOP_DIR=/var/mnt/4TBSSD/nextsycl-models/looped-deepseek-v4.1-flash NS_DS41_LOOP_OMEGA=0.3
nextsycl llm generate <IQ2_XXS shard 1> ...`. `NS_DS41_LOOP=2` with omega 0 is the README's lower-latency recipe.
