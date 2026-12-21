# KV-cache quantization: TurboQuant

The user's directive (2026-12-20): the LLM engines' KV caches as TurboQuant, on by default wherever it passes the
quality gate below. Phase 1 (this document's first version): the shared host side (`crates/kvquant`), the switch, the
gate, NemoChonk (`llm/nemochonk`, docs/ports/nemochonk.md "KV quantization"), and a survey that plans phase 2 (the
other engines).

## What TurboQuant is

Zandieh, Daliri, Hadian, Mirrokni, "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate" (Google
Research, arXiv 2504.19874, ICLR 2026). Written from the paper; no code copied (none of the public reference code is in
the repository, and nothing GPL was read for it).

- **Rotate** each vector `x` of `d` values: `y = H D x / sqrt(d)` - `D` a fixed random sign a coordinate, `H` the
  Walsh-Hadamard matrix (a randomized Hadamard transform: the paper's random rotation in O(d log d), orthogonal, so
  `q . k = (H D q) . (H D k)`). After it every coordinate of `y / |y|` follows the same known law, that of one
  coordinate of a uniform point on the unit sphere: density proportional to `(1 - z^2 / d)^((d - 3) / 2)` for
  `z = sqrt(d) y_i / |y|` (close to a standard normal at d = 128 / 256).
- **Quantize each coordinate on its own** with that law's **Lloyd-Max codebook** of `b` bits (`nextsycl_kvquant::codebook`:
  Lloyd's algorithm on the exact density; its expected error per unit vector 0.117 / 0.0345 / 0.0095 at 2 / 3 / 4 bits,
  the paper's numbers - a unit test checks them). Each row keeps one float32, the least-squares scale
  `s = <y, c> / <c, c>` of its centroids `c` (`y ~ s c`; at least as good as the paper's norm, the round-trip test checks
  the error stays at the codebook's).
- **Not used: TurboQuant_prod** (b - 1 bits + a 1-bit QJL sketch of the residual, the paper's unbiased inner-product
  estimator). Measured on NemoChonk's own keys and queries (1,000 tokens of a real pass, the 8 attention layers, every
  37th row x 16 heads; `cargo run -p nextsycl-kvquant --example kvsim -- <taps>`), at the same bits the sketch's variance,
  passed through the softmax, costs far more than its bias saves:

  | bits (keys; values TurboQuant_mse at the same bits) | KL(exact \|\| quantized) of the attention weights, mse | prod (QJL) | the attention output's relative error, mse | prod |
  |---:|---:|---:|---:|---:|
  | 2 | 0.148 | 0.509 | 0.268 | 0.402 |
  | 3 | 0.038 | 0.191 | 0.137 | 0.247 |
  | 4 | 0.0099 | 0.057 | 0.066 | 0.121 |

- **Attention never rotates a cached vector back.** A row's queries are rotated once by the keys' rotation and scored
  against `s c` in the rotated space; the values' weighted sum is made in the values' rotated space and rotated back
  once a row (and head). So a kernel's change is only where it reads a cached row: codes and a scale instead of halves.

## The switch: `NS_KV_QUANT`

One variable for every engine (docs/environment.md), read only through `nextsycl_kvquant::from_env(default)`:

| value | caches |
|---|---|
| `off` (`0`, `none`, `exact`) | the engine's exact caches, bit for bit as without the crate - over any default |
| `tq<N>` | keys and values at N bits a coordinate (N 2, 3, 4) |
| `k<N>v<M>` | keys N, values M bits |
| `...i<L>` | also an engine's auxiliary keys (a DSA indexer's) at L bits; without it they stay exact |
| unset, empty, `default` | the engine's default: exact, or the bits its gate passed (`DEFAULT_KV_QUANT` in its engine) |

A card may set the variable in its `env` (its own default). The engine's option is `kv-quant` (`--opt-kv-quant`), and
the prompt cache's fingerprint names the bits (a checkpoint of other caches is never mounted).

## The layout (every engine's silo kernels read the same)

A row of `d` values at `b` bits: `d b / 8` bytes of codes, then the float32 scale - `row_bytes(d, b) = d b / 8 + 4`
(256 values: 132 / 100 / 68 bytes at 4 / 3 / 2 bits against 512 as half; 128 values: 68 / 52 / 36 against 256). The codes
in groups of 16 coordinates, a group's 16 b-bit codes little-endian (coordinate e at bit e b) as `b` 2-byte words, so a
work-item decodes 16 values from one aligned load; rows are 4-byte multiples (copies as words). A role's **table** (what
a kernel reads, float32): the `d` signs, 16 centroids (padded with the last), 16 bounds (padded with +inf)
(`nextsycl_kvquant::table`). The signs come from fixed seeds per role (keys, values, indexer keys): a checkpoint's codes
stay readable by the next build.

## How an engine adopts it

1. Depend on `nextsycl-kvquant`; at load `let kvq = nextsycl_kvquant::from_env(DEFAULT_KV_QUANT)?` with
   `DEFAULT_KV_QUANT: Option<&str> = None` until the gate passes; refuse a mode its kernels do not take with a reason.
2. Size every cache from the row bytes (`row_bytes`), not from a half's 2 bytes: memory plans, tiers, stages,
   checkpoints (`save` / `restore` check each buffer's length against the rows), copies.
3. Kernels in the engine's **silo** (rule 6; never the shared kernels, never `kernels/strata`): a store (rotate, code,
   scale: one work-group a row, the transform in local memory), a rotation of the queries and back of the outputs, and
   copies of the engine's own attention / indexer kernels whose only change is the staging of a cached row. Upload the
   tables per GPU at load.
4. Keep `off` on the old code path unchanged (the greedy ids identical to the build before, checked), name the bits in
   `cache_fingerprint`, declare the `kv-quant` option (`env: "NS_KV_QUANT"`).
5. Run the gate on each card and split it serves; set `DEFAULT_KV_QUANT` to the smallest bits that pass on all of them
   (or let a card set its own), and write the numbers in the port notes' "## KV quantization" section - the
   architecture test (`the_kv_quant_switch_is_one_and_off_is_exact`) checks the option, the reader and that section.

NemoChonk is the worked example: `llm/nemochonk/src/engine.rs` (`attention_tq`, `attend_staged_tq`, `KvRows`),
`kernels/llm/nemochonk/silo/tq.cpp`.

## The gate

**Since 2026-12-20 the gate is relative to each card's noise floor** (`nextsycl_kvquant::gate`). The first gate's
absolute thresholds (written before its run, below) sat under NemoChonk's own rounding noise; the user accepted this
revision ("yes accept", 2026-12-20) after that run, and it is what decides defaults now.

A quantized cache passes on a card when, **against the exact cache (`NS_KV_QUANT=off`) on the same card and layer
split** (a layer moved between cards changes greedy text at near ties by itself: compare at the same split), every one of
these holds:

| check | how | passes when |
|---|---|---|
| the noise floor | `kv-gate.sh noise`: the **exact** caches run another way - on the other card (one-card models), or one layer moved across the split (`NS_SPLIT`, two-card models) - against the same exact run: rounding alone | (the reference each width is held to) |
| next-token distributions | two held-out texts never trained on: the repository's docs (`corpus.ids`: tables and numbers, high entropy) and its source code (`code-*.ids`: Rust and SYCL, low entropy); `llm generate --ids <the first N - 256 tokens> --score-ids <the next 256> --score-max 256`, the exact run's logits `--dump`ed, the quantized and noise runs `--ref` them; at **4K, 32K and 128K** of context | at each length of each text: mean KL(exact \|\| quantized) <= **1.25x the noise run's**, top-1 the same >= **the noise run's - 2 points** |
| greedy text | `llm audit --prompts` (code: a prime checker; story: the lighthouse keeper) 256 tokens with the exact caches; the quantized run `--follow`s it, `llm audit-report` says where each prompt's greedy text would part and the exact run's top-1 / top-2 gap there | each prompt the same for >= **64** tokens, or it parts at a near tie (the exact run's gap < **0.25**) |
| needles | `needle7.py` (three vaults at 10 / 50 / 90 % of one document) at ~128K and ~256K; on a 700K card at ~700K | 3 of 3 at each |
| tools, pictures | a tool call through /v1/chat/completions; a picture (the chart: its four values) | both right |
| prompt caching | a second turn's `reused` | > 0 (directive 1) |

**The first gate** (2026-12-20, written before its run, superseded the same day; `gate::FIRST_*`): the docs text alone,
at each length mean KL <= 0.02, top-1 >= 95%, perplexity <= the exact's + 1%; the other checks as above.

The smallest width that passes on a card is that card's default (the card's `env: NS_KV_QUANT`; the engine's
`DEFAULT_KV_QUANT` only when every card of the engine passes the same width). Every number is reported, failures included.

The tooling: `nextsycl llm generate --score-ids ... --dump / --ref` (KL, top-1, perplexity), `nextsycl llm audit` /
`audit-report` (greedy-match length and the margin there), `tooling/kv-gate.sh` (`gate`: the whole gate for one card;
`noise`: the exact caches run another way against the same exact run), `crates/kvquant/examples/kvsim.rs` (a CPU
pre-screen on a pass's taps: mse against prod, centring) and `kvcheck.rs` (a GPU attention output against the CPU
reference of the same caches: the kernels' check).

### What the gate found (NemoChonk, 2026-12-20)

No width passed it on any card (docs/ports/nemochonk.md "KV quantization" has every number).

- **The first gate** failed everywhere - and so did the **exact** caches run with nothing changed but the rounding (the
  B65 instead of the B70: KL 0.055 / 0.330 / 0.274, top-1 93 / 82 / 88% at 4K / 32K / 128K on the docs). On that text
  (tables and numbers, perplexity 22-856) the thresholds sat below the model's own rounding noise.
- **The revision** (proposed after those numbers; **the user accepted it the same day**, and it is the gate above):
  each card's noise floor with `kv-gate.sh noise`, a width held to 1.25x its KL and 2 points of its top-1, a low-entropy
  text (the repository's source code) beside the docs. Under it the IQ2_XXS card passed tq8 on the docs but not on the
  code (4K a little over; at 32K one position lost completely - a bifurcation of the model's recurrent state that a
  0.5% attention error tips, deterministic and not monotone in the bits); the Q4_K_M card passed nothing. Every card
  stays exact.

## The survey: every served LLM engine (phase 2's plan)

Read from the code on 2026-12-20 (no engine but nemochonk changed); bytes a token of context summed over the layers
with a cache, keys + values (or the latent) + indexer keys. TurboQuant at ~b bits: a row of `d` values becomes
`d b / 8 + 4` bytes - at 8 bits ~2x smaller than half, at 6 ~2.6x, at 4 ~3.9x (NemoChonk's gate: no width passed there,
8 bits came closest; see "What NemoChonk taught" below). "Fixed" is a session's state that
does not grow with the context (recurrent states, sliding-window rings) - never TurboQuant's.

| engine | cards (ctx) | cache kind | bytes / token now | fixed a session | its attention kernels | TurboQuant applies to | expected gain | effort | risks |
|---|---|---|---:|---|---|---|---|---|---|
| deepseek2 | R1 IQ1_S (32768) | MLA latent 512 + rope 64, half, 61 layers | 70,272 | - | `kernels/llm/deepseek2/ds2.cpp` (ling3 calls it too) | the latent's 512 | 32K: 2.1 -> ~1.0 GiB at 8 bits; decode is expert-bound | S-M | the rope part stays half; a shared kernel (ling3): a silo copy |
| deepseek4 | V4-Flash 131072; 256K (262144,32768); 0731 | a 128-token raw ring half [512]; compressed blocks half [512] (ratio 4: 21 layers, ratio 128: 20); indexer keys half [128] on the ratio-4 layers | 6,880 | ring ~186 MB | `deepseek4/silo/{attn,idx,ds4}.cpp` | compressed blocks (+ indexer keys) | 256K: 1.7 GiB -> ~0.9: small | M | a key is also the value; top-k picks sensitive |
| deepseek41 | 17 cards, mostly 131072 | the same scheme, 4 key / value sources | 3,200 | ring 89 MB | `deepseek41/silo` | compressed blocks | 128K: 0.4 GiB: negligible | M | keys already fp8 / fp4-simulated by the model: a second quantization |
| glm5next | 65536 .. 1M | 11 MLA layers (+ MTP): latent 512 as Q8 rows (544 B; NS_KV=f16: 1,024); 34 KDA layers recurrent; indexer pooled keys f32 [128] a 4 tokens | 8,064 (Q8) | KDA ~150 MB | `glm5next/glm.cpp` (its generic parts are shared: a silo copy) | latent, pooled keys | at 8 bits ~= its Q8; below 8 bits up to ~2.4x (1M: 7.9 -> ~3.3 GiB) - only if a lower width passes | M | already Q8; sparse decode reads 2,048 cells: capacity, not bandwidth |
| inkling2 | q4kxl 262144,32768; q8kxl 131072,32768 | GQA 8 x 128 half, 8 full-attention slots (+ 40 window-1024 rings); no positions | 32,768 | rings ~503 MB | `inkling2/ink.cpp` + `silo/{attn,pattn}.cpp` | keys, values of the 8 full slots | 256K: 8 -> ~4 GiB at 8 bits (~2 GiB at 4): q8kxl could reach 256K; long-context tg | M | keys L2-clipped after a short conv (cached post-conv) |
| ling3 | 1019 IQ1_M 32768 (card only) | 9 MLA layers latent 512 + rope 64 half; 63 KDA | 10,368 | KDA 565 MB | calls deepseek2's MLA kernel | latent | negligible | M | needs its own copy of the MLA kernel |
| minimaxm3 | 10 cards, 32768 | GQA 4 x 128 half, 60 layers; indexer keys half [128] on 57 | 137,472 | the drafter's ring | `minimaxm3/mm3.cpp` + `silo/{attn,attnx}.cpp` | keys, values, indexer keys | 32K x 2 sessions: 8.4 -> ~4.2 GiB at 8 bits: VRAM for ~experts | M-L | block-sparse: decode reads ~2,176 cells (no bandwidth gain) |
| mistrallarge4 | IQ1_M (-fast) 32768 | MLA latent 576 half (54 layers; 9 share layer 35's); indexer keys half [128] on 44 | 82,688 | - | `mistrallarge4/ml4.cpp`, `silo/fuse.cpp` | latent's 512, indexer keys | 32K: 2.5 -> ~1.3 GiB; expert-bound | M | rope 64 stays half; its reference already Hadamard-rotates the indexer |
| museglimmer | 20 cards, 49152 .. 1,048,576 | GQA 2 x 128 half: 13 full layers (no positions) + 39 window-2048 rings | 13,312 | rings 102-160 MB | `museglimmer/silo/attn.cpp`, `mg.cpp` | keys, values of the 13 full layers | 1M: 13 -> ~6.5 GiB at 8 bits; the Q6 / Q8 cards' contexts | M | the drafter and vision paths share the layout |
| nemotronh | 3 cards, 32768 | 8 attention layers (+ MTP) GQA 2 x 128 half; 40 Mamba-2 | 9,216 | 172 MB | `nemotronh/silo/attn.cpp` | keys, values | negligible | S-M | - |
| qwen35 | 12 cards, 16384 .. 262144 | GQA 4 x 256 as half / Q8_0 / Q4_0 (`NS_Q35_KV`, `KvTy` form codes; optional Hadamard `NS_Q35_KV_ROT`); 16 full layers (+ MTP); 48 DeltaNet | half 65,536; Q8 34,816; Q4 18,432 | ~0.16 GiB | `qwen35/silo/attn.cpp` (form code `kt`) | keys, values | at 8 bits ~= its Q8_0 in bytes; the form-code plumbing makes it the easiest pilot of a lower width | S-M | its Q8 decode is already slower than half at 43K (38.9 / 43.0 tg) |
| qwen4 (qwen4exp.fused) | 35B-A3B q4kxl 1048576,32768 | 10 QSA layers (+ MTP): keys, values half 2 x 256; pooled indexer keys half [128] a 4 cells; two tiers (VRAM, pinned host) | 23,232 | GDN ~0.07 GiB | `qwen4/silo/{attn,xattn,dcache,stage,idx}.cpp` | keys, values, pooled keys | 1M: 21.6 -> ~11 GiB at 8 bits; a larger VRAM tier, half the PCIe bytes a token | L | every tiered / staged kernel reads halves |
| qwen4exp | 6 cards 131072,32768 | the user's Strata state: keys, values int8 with a half scale a 64, 2 x 256; pooled indexer f32 | ~11,840 (10 QSA layers, inferred) | GDN | `kernels/strata` via `qwen4exp/qwen.cpp` - **must not be touched** | (keys, values) | little: already 8-bit | L | a TurboQuant path would need its own copy in `kernels/llm/qwen4exp/silo/` and a new state layout: flagged, not planned |
| ricursive | Ripple-65B q4km 32768 | GQA 8 x 128 half: 16 global layers (no positions) + 64 window-1024 rings | 65,536 | rings ~0.8 GiB | `ricursive/rc.cpp`, `silo/attn.cpp` | keys, values of the 16 global layers | 32K: 2 -> ~1 GiB; 128K on two cards | M | (check it is still served) |
| llama (Janus-Pro LM) | janus-pro-7b q4km 4096 | MHA 32 x 128 half, 30 layers | 491,520 | - | `llama/llama.cpp` | keys, values | 4K: not worth it | S | - |

(From a read-only sweep of each engine's `session` / `save` and kernels; the registry on hardac1 was not read for it.
The qwen4 port notes' `NS_Q4_KV=q8` has no code path behind it any more - a stale line.)

**What NemoChonk taught** (docs/ports/nemochonk.md "KV quantization"): the paper's "quality-neutral at 3.5 bits" did not
hold for this model under this gate. At 4 bits the next-token distributions moved 2-4x more than rounding moves them, at
6 bits up to ~1.3x, at 8 bits about as much as rounding on the docs - but on low-entropy text even 8 bits lost a
position the exact cache was certain of (the model's recurrent layers amplify a 0.5% attention error into a different
prediction). Keys and values both count (keys at 4 with values at 6 was as bad as both at 4). The DSA indexer's keys
must stay exact (quantized, the top-2,048 picks change: 8-bit keys and values with 4-bit indexer keys was worse than
with exact ones at every length). For phase 2: run each engine's gate with its noise floor and both texts; expect 8 bits
(2x) to be the width worth trying first, look at the worst row (`max` in the KL line) as well as the mean, and keep any
selection keys (indexers) exact. Models without recurrent layers may well be less sensitive - that is what phase 2
measures.

**Phase 2's order** (the gain for the work, the widths NemoChonk suggests):

1. **inkling2** - the largest bandwidth-bound cache a token (32 KiB), one GPU, plain GQA without positions: 256K on
   the q8kxl card, cheaper long sessions on the q4kxl.
2. **museglimmer** - 13 KiB a token and 1M-context cards; capacity limits the Q6 / Q8 cards; its own silo.
3. **minimaxm3** - the most bytes a token (134 KiB): ~4 GiB back for experts at 32K x 2; three attention kernels.
4. **qwen35** - the form-code plumbing exists (one more code); its Q8_0 is already ~8 bits, so it pays only if 6
   bits passes there; a cheap pilot of the lower widths.
5. **ricursive** (if still served), then **mistrallarge4** and **glm5next** (already Q8; latents), then **qwen4** (the
   largest long-context win - all of its tiered kernels - last of the real candidates).
6. **Not worth it**: deepseek2, deepseek4, deepseek41, ling3, nemotronh (small caches or few attention layers),
   qwen4exp (Strata, untouchable, already int8), llama (4K).
