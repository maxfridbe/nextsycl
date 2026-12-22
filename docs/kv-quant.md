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

### What the gate found (phase 2a: Inkling-2-Mini, Muse Glimmer 1.5; 2026-12-20/21)

Every number in docs/ports/inkling2.md and docs/ports/muse-glimmer-1.5.md ("KV quantization").

- **inkling2: the default is now tq6 with one slot exact** (`DEFAULT_KV_QUANT = Some("tq6")`, `DEFAULT_KV_EXACT = &[5]`):
  14.9 KiB a token of context against 32 (2.14x). With all eight full-attention slots quantized, tq8 failed narrowly on
  both cards (the source code at 4K / 32K: 1.1-1.3x the noise run's KL). Quantizing one slot at a time showed why: slot
  5 - the first full-attention layer, before the model's loop - alone moves the distributions as much as all eight;
  the loop's later slots hardly count. With slot 5 kept exact (the engine's `NS_INK2_KV_EXACT`), tq8 and tq6 pass on
  UD-Q4_K_XL and UD-Q8_K_XL at every length of both texts; tq4 does not. Cost (UD-Q4_K_XL on the B70, paired, n = 4):
  pp -1.0 / -2.7 / -5.0 / -6.5% and tg -0.8 / -1.6 / -2.6 / -2.4% at 4K / 32K / 128K / 256K (the decode of every cached
  row a tile reads). Gain: the Q4 card fits 512K + 32K (was 256K + 32K), the Q8 card 256K + 32K (was 128K + 32K: a new
  card, not registered); needles 3 of 3 at 250K, a tool call and prompt-cache reuse right through a test server.
- **museglimmer: no width passes; the user made tq8 the default anyway (2026-12-21: noise floor 0, tq8 KL 0.0002-0.0016).** Its exact caches are bit-reproducible across the two cards
  (the other card's noise run is KL 0), and the rounding-only runs left (prompt chunks of 1,024, the scored text through
  the prompt path) are KL ~0.0002-0.0003 - while *any* change to its caches, even one of thirteen layers at 8 bits,
  lands at ~0.0003. tq8 (0.0002-0.0006 on INT4, up to 0.0016 on Q6_K / Q8_0) passes the first gate 40x over but not the
  noise-relative one; the user's call whether a bit-reproducible model should be held to it. With tq8 the INT4 card
  would fit its trained 1M + 32K with the drafter (was 928K + 32K), Q6_K + drafter 768K + 32K (was 448K), Q8_0 + drafter
  128K + 16K (was 48K); cost pp -0.6 / -2.2 / -6.5%, tg -0.1 / -0.7 / -2.8% at 4K / 32K / 128K; tool call, picture,
  prompt-cache reuse and drafts right.
- **Per-layer widths** are the new tool: an engine may keep a slot exact (`NS_INK2_KV_EXACT`, `NS_MG_KV_EXACT`; the
  prompt cache's fingerprint names them). Measure each attention layer alone (`sens.sh` / `sensm.sh` in the work dir:
  one layer quantized, the rest exact) before concluding that a width fails: a model whose early layer feeds a long
  stack (Inkling's loop) concentrates its sensitivity there.
- **Kernels**: read a row's codes with aligned 4-byte loads. The first 6-bit decode read 2-byte words: pp -21% at 32K and
  -41% at 128K; two aligned words and a shift brought it to tq8's speed. 8 bits is slower than 4 or 6 at long context
  (B70 128K: tq8 pp -7.8% / tg -5% against tq4's -0.8% / -1.2%): its 256-entry codebook in local memory. And a decode
  attention that rotates its queries and partial sums in every work-group pays for it once a split (64 keys): rotate the
  queries once before and the merged rows once after.
- **Noise floors**: check that the noise run is not zero (Muse's two cards agree bit for bit); a one-card model's other
  rounding-only runs are other prompt chunks and the prompt path against the decode path (`NS_SCORE_ROWS=32`).

### Toward 4 bits (the user's request, 2026-12-21: "why not optimize for 4 bit")

Target: ~4 bits a coordinate on average with tq8's quality (top-1 98-100%, KL <= ~0.001, the greedy texts the same,
drafts unchanged). Tried in the order asked, each measured.

**First on the CPU, on real rows** (`crates/kvquant/examples/kvsim2.rs`: a 2,000-token pass's queries, keys and values
of every full-attention layer tapped with `NS_TAP_SAVE` - the docs and the source code - each sampled row attending
causally to all keys before it; the attention weights' KL (exact || quantized) and the output's relative error; bits a
coordinate with every scale and side value counted; no sink or bias in the CPU attention). Means over the 13 layers
(Muse INT4) and the 8 slots (Inkling Q4):

| scheme | bits | Muse docs KL / out err | Muse code | Inkling docs | Inkling code |
|---|---:|---|---|---|---|
| tq8 | 8.25 | 0.00022 / 0.0065 | 0.00022 / 0.0064 | 0.00014 / 0.0058 | 0.00013 / 0.0058 |
| tq6 | 6.25 | 0.0035 / 0.026 | 0.0035 / 0.025 | 0.0021 / 0.023 | 0.0021 / 0.023 |
| tq5 | 5.25 | 0.0136 / 0.053 | 0.0136 / 0.051 | - | - |
| tq4 | 4.25 | 0.050 / 0.102 | 0.051 / 0.098 | 0.031 / 0.090 | 0.031 / 0.091 |
| (3) k6v4 | 5.25 | 0.0035 / 0.052 | 0.0035 / 0.050 | 0.0021 / 0.053 | 0.0021 / 0.054 |
| (3) k5v4 | 4.75 | 0.0136 / 0.067 | 0.0136 / 0.065 | 0.0082 / 0.064 | 0.0081 / 0.064 |
| (3) k4v6 | 5.25 | 0.050 / 0.088 | 0.051 / 0.085 | 0.031 / 0.072 | 0.031 / 0.072 |
| (3) k4v5 | 4.75 | 0.050 / 0.091 | 0.051 / 0.088 | - | - |
| (3) k8v4 | 6.25 | 0.00022 / 0.046 | 0.00022 / 0.044 | 0.00014 / 0.049 | 0.00013 / 0.050 |
| (2) keys centred, tq4 | 4.25 | 0.0245 / 0.079 | 0.0262 / 0.078 | 0.0187 / 0.078 | 0.0207 / 0.081 |
| (2) keys and values centred, tq4 | 4.25 | 0.0245 / 0.078 | 0.0262 / 0.076 | 0.0187 / 0.073 | 0.0207 / 0.075 |
| (2) centred, tq5 | 5.25 | 0.0064 / 0.039 | 0.0070 / 0.039 | 0.0049 / 0.037 | 0.0055 / 0.039 |
| (2)+(3) centred, k5v4 | 4.75 | 0.0064 / 0.054 | 0.0070 / 0.054 | - | - |
| (1) 4 outlier channels a head as half (calibrated), tq4 | 4.75 | 0.041 / 0.091 | 0.041 / 0.090 | 0.025 / 0.082 | 0.026 / 0.082 |
| (1) 8 calibrated, tq4 | 5.25 | 0.036 / 0.086 | 0.035 / 0.081 | 0.022 / 0.076 | 0.023 / 0.077 |
| (1) 16 calibrated, tq4 | 6.25 | 0.027 / 0.076 | 0.028 / 0.074 | 0.018 / 0.069 | 0.018 / 0.068 |
| (1) each row's own 8 largest, tq4 | 5.69 | 0.030 / 0.073 | 0.030 / 0.072 | 0.018 / 0.068 | 0.019 / 0.068 |
| (1) each row's own 16, tq4 | 7.12 | 0.020 / 0.060 | 0.020 / 0.058 | - | - |
| (1)+(2) centred, 8 calibrated, tq4 | 5.25 | 0.019 / 0.068 | 0.021 / 0.068 | 0.016 / 0.067 | 0.018 / 0.070 |
| (1)+(2) centred, each row's 8, tq4 | 5.69 | 0.013 / 0.054 | 0.014 / 0.053 | - | - |
| (1)+(2) centred, 8 calibrated, tq3 | 4.25 | 0.070 / 0.131 | 0.077 / 0.131 | 0.058 / 0.129 | 0.066 / 0.135 |

What it says: the codebook's error falls 4x a bit (the paper's 4^-b), so 8 bits to 4 is ~256x the squared error - the
weights' KL 0.0002 -> 0.05. Every trick buys less than one bit: centring the keys halves the keys' KL at the same bits
(Muse's normed keys carry a large common direction; Inkling's clipped ones less); the outlier split buys less than its
own bits cost (after the random rotation no channel stands out - that is the rotation's purpose; 8 half channels a head
cost a bit a coordinate and cut the KL by ~30%), so at equal bits plain widths win; the asymmetric pairs show the keys
set the weights' KL and the values the output's error. Nothing near 4 bits comes within 10x of tq8 on these rows; the
best ~4.75-bit scheme (centred keys at 5 bits, values at 4) sits between tq6 and tq5.

**Then end to end, the gate's way** (Muse INT4-Q4_K, the B70 against the gate's exact runs - this model's two cards
agree bit for bit; KL mean / top-1 the same; greedy code; story as in the gate tables). Key centring needed a kernel
change (`ns_mg_tq_store` takes each key head's mean; `NS_MG_KV_CENTER=FILE`, the means of a calibration pass over held-out
tokens 200,000-202,000 of both texts, `tooling/kv-center.py`; exact for this model's attention, which has no sink):

| scheme | bits | KiB a token | docs 4K | 32K | 128K | code 4K | 32K | 128K | greedy |
|---|---:|---:|---|---|---|---|---|---|---|
| tq8 (the reference) | 8.25 | 6.70 | 0.00052 / 98.8 | 0.00034 / 99.2 | 0.00027 / 99.2 | 0.00064 / 98.4 | 0.00025 / 100 | 0.00024 / 99.6 | all; 118 (0.081) |
| tq6 | 6.25 | 5.08 | 0.00113 / 98.8 | 0.00079 / 99.6 | 0.00049 / 99.2 | 0.00157 / 98.8 | 0.00053 / 99.6 | 0.00064 / 100 | all; 118 (0.081) |
| tq5 | 5.25 | 4.27 | 0.00273 / 96.9 | 0.00225 / 98.4 | 0.00128 / 97.7 | 0.00380 / 97.7 | 0.00154 / 98.8 | 0.00247 / 98.4 | all; 154 (0.075) |
| (3) k6v4 | 5.25 | 4.27 | 0.00263 / 96.5 | 0.00187 / 98.0 | 0.00122 / 98.4 | 0.00283 / 98.0 | 0.00143 / 99.2 | 0.00155 / 99.2 | all; 204 (0.164) |
| (3) k5v4 | 4.75 | 3.86 | 0.00354 / 96.9 | 0.00295 / 98.8 | 0.00194 / 97.7 | 0.00441 / 98.0 | 0.00231 / 99.6 | 0.00362 / 98.4 | all; 88 (0.037) |
| (3) k4v6 | 5.25 | 4.27 | 0.00620 / 96.1 | 0.00523 / 96.9 | 0.00351 / 98.4 | 0.00634 / 96.5 | 0.00395 / 97.3 | 0.00548 / 96.5 | 20 (0.288); 24 (0.242) |
| tq4 | 4.25 | 3.45 | 0.00641 / 96.5 | 0.00669 / 97.7 | 0.00352 / 97.7 | 0.00885 / 95.7 | 0.00449 / 98.4 | 0.00619 / 94.9 | 20 (0.288); 24 (0.242) |
| (2) keys centred, tq4 | 4.25 | 3.45 | 0.00574 / 96.9 | 0.00551 / 97.7 | 0.00355 / 97.3 | 0.00689 / 97.7 | 0.00264 / 98.8 | 0.00890 / 96.9 | 155 (0.252); 20 (0.193) |
| (2)+(3) keys centred, k5v4 | 4.75 | 3.86 | 0.00361 / 97.3 | 0.00251 / 98.4 | 0.00199 / 97.7 | 0.00385 / 97.3 | 0.00210 / 99.6 | 0.00268 / 98.8 | all; 36 (0.187) |
| (2) keys centred, tq5 | 5.25 | 4.27 | 0.00223 / 98.8 | 0.00187 / 99.2 | 0.00158 / 97.7 | 0.00367 / 96.9 | 0.00152 / 99.6 | 0.00432 / 98.0 | all; 37 (0.049) |

(4) **Per-layer widths** (`sensm.sh`: tq4 on one full layer, the twelve others exact; docs 4K, KL / top-1): layer 3
0.00106 / 98.0, 7 0.00135 / 98.8, 11 0.00137 / 98.0, 15 0.00153 / 98.0, 19 0.00110 / 98.0, 23 0.00060 / 98.4, 27
0.00076 / 98.8, 31 0.00052 / 99.2, 35 0.00058 / 99.2, 39 0.00057 / 98.8, 43 0.00050 / 98.8, 47 0.00087 / 99.2 (51 not
reached; all thirteen 0.00641 / 96.5). One layer at 4 bits already costs about what all thirteen at 8 bits do, the early
layers twice that: there is no small set of layers whose widening rescues a 4-bit average (e.g. the five early layers at
8 bits and the rest at 4 would average 5.8 bits, and the other eight alone already sum to several times tq8's KL).
Inkling likewise: its sensitivity sits in slot 5, but with slot 5 exact tq4 still fails (above), and the sim shows every
slot's 4-bit error alike.

**Inkling** (UD-Q4_K_XL on the B70, slot 5 exact as in the default; KL mean / top-1; against the gate's bounds there):

| scheme | bits (seven slots) | KiB a token | docs 4K | 32K | 128K | code 4K | 32K | 128K | gate |
|---|---:|---:|---|---|---|---|---|---|---|
| tq6 (the default) | 6.25 | 14.94 | 0.00307 / 96.9 | 0.00197 / 98.8 | 0.00512 / 96.5 | 0.00414 / 98.8 | 0.00080 / 100 | 0.00559 / 98.0 | passes |
| k6v4 | 5.25 | 13.19 | 0.00413 / 96.9 | 0.00331 / 98.4 | 0.00792 / 96.5 | 0.00501 / 98.0 | 0.00154 / 100 | 0.00858 / 97.7 | fails (docs 32K, 128K) |
| k5v4 | 4.75 | 12.31 | 0.00446 / 96.1 | 0.00396 / 98.4 | 0.00830 / 96.5 | 0.00836 / 96.9 | 0.00204 / 99.6 | 0.00824 / 97.7 | fails (4 cells) |
| tq4 | 4.25 | 11.44 | 0.00702 / 96.9 | 0.00650 / 97.7 | 0.01273 / 95.3 | 0.00833 / 97.3 | 0.00383 / 99.6 | 0.01248 / 96.9 | fails |

(With slot 5 at 16 bits the per-token saving below 6 bits is small anyway: 32 -> 14.9 KiB at tq6, -> 11.4 at tq4.)

**Cost** (Muse INT4 on the B70, `spd.sh`, n = 2 rounds, pp / tg against exact):

| scheme | KiB a token | pp 32K | tg 32K | pp 128K | tg 128K |
|---|---:|---|---|---|---|
| exact (off) | 13.00 | 1,248 | 24.98 | 769 | 20.70 |
| tq8 | 6.70 | -1.8% [-3.8, +0.3] | -0.3% [-0.6, -0.0] | -5.3% [-6.4, -4.2] | -2.3% [-2.3, -2.3] |
| tq5 | 4.27 | -4.8% [-5.9, -3.7] | -2.5% [-2.5, -2.5] | -12.4% [-13.5, -11.3] | -8.8% [-9.1, -8.5] |
| k6v4 | 4.27 | -1.1% [-2.0, -0.3] | +0.2% [-0.1, +0.4] | -2.9% [-4.1, -1.7] | -1.2% [-1.2, -1.2] |
| k5v4 | 3.86 | -3.3% [-4.8, -1.7] | -1.2% [-1.5, -1.0] | -7.5% [-8.6, -6.3] | -5.1% [-5.1, -5.1] |
| tq4 | 3.45 | -0.7% [-2.2, +0.8] | +0.8% [+0.5, +1.0] | -1.6% [-3.0, -0.2] | -0.6% [-0.6, -0.6] |

(Key centring adds one subtraction a coordinate to the store, nothing to the attention; not timed. 5 bits reads its codes a byte at a time - odd
widths have no aligned word load - which is what makes tq5 and k5v4 the slow ones; 4 and 6 bits read whole words.)

**Verdict.** No ~4-bit scheme reaches tq8's quality on either model: at 4.25-4.75 bits the next-token KL is 7-14x
tq8's (0.0035-0.0089 against 0.0002-0.0006), top-1 96-98% against 98-100%, and the story's greedy text parts early
(20-36 tokens; tq8 keeps 118). The best measured near-4-bit point is k5v4 (4.75 bits, 3.86 KiB a token - 1.7x smaller
than tq8) at about tq5's quality; key centring, the outlier split and per-layer widths each buy less than one bit of
the 4^-b codebook error, and none changes that. What a 4-bit average would need is a better-than-scalar quantizer
(vector / lattice codes, or a learned rotation), not these tricks. Nothing here is made a default; the kernels for
asymmetric widths and the centring switch stay for further work.

### What the gate found (phase 2b: GLM-5.3, glm5next; 2026-12-21)

Every number in docs/ports/glm53-reap50.md ("KV quantization"); the work dir's `gate3.sh` scored each width against
**production's caches (q8 latents)** and against **fp16 latents** (`NS_KV=f16`), each with its own noise run (one layer
moved across the two-card split).

- **GLM caches one latent of 512 a token and MLA layer (no rotary part): the key and the value at once**, so it has one
  rotation (queries rotated in, the weighted latents rotated back). Production keeps it as q8 rows (544 bytes); tq8 is
  516, tq6 388, tq4 260. The indexer's pooled keys (float32 [128] a pool of 4: 128 bytes a token) and the KDA states are
  beside it.
- **Nothing can pass the noise-relative gate against production, because production's own q8 cache fails it**: q8
  latents against fp16 latents are KL 0.012-0.13 (REAP-50 IQ3_M: 0.0232 / 0.0138 / 0.134 docs, 0.0215 / 0.0124 / 0.0124
  code at 4K / 32K / 128K) while the rounding noise (a layer moved) is 0.0006-0.003. Any perturbation of the latents
  around 0.5% - q8's own error, tq8's - moves the distributions by about that much: later layers' indexers then pick
  other pools. tq8 against fp16 is no further than q8 is (0.0204 / 0.0118 / 0.116, 0.0256 / 0.0127 / 0.0119), tq6 about
  as far (0.0267 / 0.0146 / 0.118, 0.0257 / 0.0175 / 0.0117), tq5 and tq4 clearly further (tq4 0.041 / 0.026 / 0.165,
  0.081 / 0.027 / 0.026; the story's greedy text parts at its first token, where the reference was sure).
- **The user's decision (2026-12-21, after the speed and memory numbers): production's q8 latents stay the default**
  (`DEFAULT_KV_QUANT = None` in `llm/glm5next/src/engine.rs`; `NS_KV_QUANT=tq8` is the option). An earlier "8 bit is
  fine" made tq8 the default before its 4% saving and pp 1-2% cost were measured. It saves little memory (516 against 544 bytes a latent): the decision is
  about the form, not capacity - tq6 (1.40x) is what a smaller default would be, at about q8's distance from fp16.
- The uncensored IQ2 file shows the same: q8 against fp16 0.0148 / 0.0066 / 0.071 (docs), 0.0096 / 0.0062 / 0.0046 (code);
  tq8 0.0143 / 0.0065 / 0.127, 0.0093 / 0.0053 / 0.0044 (its 128K docs cell is a few rows' doing: max KL 6-10 in every
  run there).
- **Per layer** (one MLA layer quantized, the rest q8): the error sits in the first layers - layer 3 alone at tq8 moves
  the distributions as much as all eleven (0.0201 against 0.0204), layer 43 alone at tq4 by 0.0005. So mixed widths
  could give the late layers 4 bits nearly free, but no set of layers kept exact brings the rest under the noise.
- **The indexer's pooled keys** quantized alone (8 or 4 bits, the latents q8) move the distributions as much as the
  latents (0.019-0.023): the top-512 pool picks change. Kept exact float32 (as on NemoChonk).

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
| glm5next | 65536 .. 1M | 11 MLA layers (+ MTP): latent 512 (no rotary part: key and value at once); 34 KDA layers recurrent; indexer pooled keys f32 [128] a 4 tokens | 8,064 (q8) | KDA ~150 MB | `glm5next/glm.cpp` (shared: the silo has its copies) | latent | **done (phase 2b): option only, default production q8 by the user (2026-12-21) - nothing passes the noise-relative gate against production (q8 latents are themselves KL 0.012-0.13 from fp16, noise ~0.001); tq8 is as close to fp16 as q8; 7,728 B a token (1.04x)** | M | already Q8; sparse decode reads 2,048 cells: capacity, not bandwidth |
| inkling2 | q4kxl 262144,32768; q8kxl 131072,32768 | GQA 8 x 128 half, 8 full-attention slots (+ 40 window-1024 rings); no positions | 32,768 | rings ~503 MB | `inkling2/ink.cpp` + `silo/{attn,pattn}.cpp` | keys, values of the 8 full slots | **done (phase 2a): default tq6 with slot 5 exact, 15,296 B a token (2.14x); passes on both cards** | M | keys L2-clipped after a short conv (cached post-conv) |
| ling3 | 1019 IQ1_M 32768 (card only) | 9 MLA layers latent 512 + rope 64 half; 63 KDA | 10,368 | KDA 565 MB | calls deepseek2's MLA kernel | latent | negligible | M | needs its own copy of the MLA kernel |
| minimaxm3 | 10 cards, 32768 | GQA 4 x 128 half, 60 layers; indexer keys half [128] on 57 | 137,472 | the drafter's ring | `minimaxm3/mm3.cpp` + `silo/{attn,attnx}.cpp` | keys, values, indexer keys | 32K x 2 sessions: 8.4 -> ~4.2 GiB at 8 bits: VRAM for ~experts | M-L | block-sparse: decode reads ~2,176 cells (no bandwidth gain) |
| mistrallarge4 | IQ1_M (-fast) 32768 | MLA latent 576 half (54 layers; 9 share layer 35's); indexer keys half [128] on 44 | 82,688 | - | `mistrallarge4/ml4.cpp`, `silo/fuse.cpp` | latent's 512, indexer keys | 32K: 2.5 -> ~1.3 GiB; expert-bound | M | rope 64 stays half; its reference already Hadamard-rotates the indexer |
| museglimmer | 20 cards, 128K .. 1,048,576 (2026-12-22: INT4 + drafter 1M + 32K, Q6_K + drafter 768K, Q6_K plain 1M, Q8_0 + drafter 128K + 32K, Q8_0 plain 160K; all needles 3 of 3 at the full length, 2.1-7.2 GiB VRAM free at peak) | GQA 2 x 128 half: 13 full layers (no positions) + 39 window-2048 rings | 13,312 | rings 102-160 MB | `museglimmer/silo/attn.cpp`, `mg.cpp` | keys, values of the 13 full layers | **done (phase 2a): built; default tq8 by the user (2026-12-21) - nothing passes the noise-relative gate (its noise floor is ~0; tq8 KL 0.0002-0.0016)** | M | the drafter and vision paths share the layout |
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
