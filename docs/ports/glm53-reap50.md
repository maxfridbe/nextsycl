# GLM-5.3-Flash REAP-50 (llm/glm5next)

patrickbdevaney's REAP-pruned GGUFs of zai-org/GLM-5.3-Flash (`patrickbdevaney/GLM-5.3-Flash-REAP50-GGUF` @ cc7c2b5e,
MIT): the same architecture as the uncensored IQ2 file the box already serves (`glm5-next`: 45 layers, 34 KDA and 11 MLA
with the DSA indexer, mHC, 3 dense layers, one MTP block), with half of each MoE layer's routed experts removed by REAP
(144 of 288 kept; 8 active, 1 shared, expert FFN 2,048). The files come from the publisher's llama.cpp fork (branch
`glm5_next`; its patch and bundle sit beside the GGUFs - read, not run); stock llama.cpp does not load them. The engine
is the existing one (`llm/glm5next`) with a small delta, and the engine's first silo. Cards:
`model-cards/llm/glm-5.3-flash-reap50-*.yml`.

## What differs from the files the engine read before

From the headers (read with `python3 -I`, the first 40 MB of each file) and the fork's patch:

| | llama.cpp (PR 27773) / ds4 files | the REAP-50 files |
|---|---|---|
| routed experts | 288 | 144 (`expert_count`; the router, its bias and the expert tensors are 144 wide) |
| hyper-connection tensors | `hc_attn_fn.weight` ... | `hc_attn_fn` ... (no `.weight`) |
| indexer pool | `indexer_compressor_{ape,gate}.weight` / `indexer.pool_*` | `indexer.kpool_{ape,gate}`, no pool-size key (4: the `ape`'s rows) |
| hc metadata | `hyper_connection.{count,sinkhorn_iterations,epsilon}` | `attention.hc.{mult,sinkhorn_iters,eps}` |
| KDA gate floor | `linear_attention.gate_lower_bound` / `kda.gate_lower_bound` | `ssm.gate_lower_bound` |
| the MTP block | ds4: `trunk_block_count`; llama.cpp: none | counted in `block_count` (46 = 45 + `nextn_predict_layers` 1) |
| KDA decay `ssm_a` | -exp(A_log) (llama.cpp) / A_log (ds4) | exp(A_log) (the fork's graph: `bound * sigmoid(exp(A_log) (w + dt_bias))`; the file's values are 1.4-8.2, all positive) |
| stop tokens | | the header lists one EOS (154820, `<|endoftext|>`); `<|user|>` and `<|observation|>` stop too - nextsycl_tok already adds them for GLM |

`Scheme::Fork` (llm/glm5next/src/model.rs) maps the roles onto these names; the decay's form is `Scheme::a_form`, applied
once at load. `nextsycl llm info` on the IQ3_M file: every tensor present with the shape the runtime needs, none left
over.

Tensor types (bytes of tensors):

| file | size | routed experts (gate / up / down) | attention, shared, dense | head | embedding |
|---|---:|---|---|---|---|
| IQ3_M | 67.17 GiB | IQ3_S / IQ3_S / IQ3_S (2 layers Q4_K) | IQ3_S, Q4_K, IQ4_NL (KDA f_b / g_b) | Q6_K | IQ3_S |
| Q3_K_M | 73.36 GiB | Q3_K / Q3_K / Q4_K | Q3_K, Q4_K, Q5_K, Q4_0 | Q6_K | Q3_K |
| IQ4_XS | 81.99 GiB | IQ4_XS | IQ4_XS, IQ4_NL | Q6_K | IQ4_XS |
| Q4_K_S | 87.09 GiB | Q4_K / Q4_K / Q4_K (2 layers Q5_K) | Q4_K, Q5_K, Q5_0 | Q6_K | Q4_K |
| Q4_K_M | 92.50 GiB | Q4_K / Q4_K / Q4_K or Q6_K (19 layers) | Q4_K, Q6_K, Q5_0 | Q6_K | Q4_K |

## The silo (kernels/llm/glm5next/silo, dist/silo/libnextsycl-glm5next.so)

The engine's shared kernels read what the IQ2 file stores; the silo adds what these files need and nothing else
(`silo.h`; each op says what it covers, the engine keeps the shared kernel for the rest):

- `dequant.cpp`: Q4_0, Q5_0, IQ4_NL, IQ3_S, IQ4_XS into float32 (the load's MLA k_b / v_b and MTP eh_proj, a token's
  embedding row, small prompt products) and Q6_K into half (prompt chunks' half GEMMs) - ggml's `dequantize_row_*`
  arithmetic, a work-item a block.
- `moe.cpp`: a layer's routed experts at decode widths for the pairs the shared grouped kernels (Strata's
  `native_expert_grouped`) do not take - IQ3_S or Q4_K gate | up with IQ3_S or Q6_K down (the IQ3_M and Q4_K_M files).
  `ns_moe_grouped`'s contract (blob, table, phases), ggml's `vec_dot_*_q8_1`, a 16-lane sub-group a row: a row's sums
  in an order fixed by the kernel alone, so verify rows equal one-token rows. `NS_SILO_MOE=0` turns it off (each
  expert's products one at a time through the shared mmvq: the check below).

The Q3_K_M, IQ4_XS and Q4_K_S files run on the shared kernels for everything but their small dequant types. Q4_K_S was
measured (the ladder doc: 8% lower perplexity, ~30% slower decode than IQ3_M) and taken off hardac1 2026-11-13; its card
is gone (the file is archived off the box).

## Why decode was slow, and the fix (2026-11-13)

Nearly every IQ3_M matrix is IQ3_S: attention, shared expert, dense FFN and routed experts. The shared IQ3_S decode
kernel (Strata's `vec_dot_iq3_s_q8_1`, ggml's CUDA mmvq) gathers its grid from global memory. The uncensored IQ2 file
hid this: its attention is Q4_K / Q8_0. Rates of one matrix (`nextsycl llm kernels`; "cold" cycles 512 MB of copies,
as a token's pass reads each matrix once; the hot rate reruns one matrix out of L2 and overstates):

| matrix | kernel | B70 cold | B65 cold |
|---|---|---:|---:|
| attn_q IQ3_S 8192x4096 | shared mmvq | 111 GB/s | 61 GB/s |
| attn_q IQ3_S 8192x4096 | silo mmv.cpp | 324 GB/s | 180 GB/s |
| expert IQ3_S 2048x4096 | shared mmvq | 105 GB/s | 52 GB/s |
| expert IQ3_S 2048x4096 | silo mmv.cpp | 273 GB/s | 144 GB/s |
| attn_v Q4_K 8192x4096 | shared mmvq | 342 GB/s | 198 GB/s |

`mmv.cpp` (deepseek41's layout: a 32-lane sub-group a row, lane g decoding group g of each block, the grid in local
memory, float activations) takes every dense IQ3_S product at decode widths, `mm_many` included (KDA's six input
products, the shared expert, dense FFN, MLA - they had bypassed it). A column's sum is in a fixed order: spec-check
exact. moe.cpp's IQ3_S expert kernels were rewritten in the same layout, but in place they do not beat the shared
grouped gate | up (14.2 vs 15.5 ms a token), so the default stays: shared gate | up, the silo's down.

IQ3_M, `--gpu 1,0` (B65 layers 0-21, B70 22-44), temp 0, 256 tokens:

| run | before pp / tg | after pp / tg |
|---|---:|---:|
| short prompt, no MTP | - / 15.40 | - / 19.17 |
| 1K prompt, MTP | 350.9 / 18.28 | 338.1 / 20.68 |
| 8K prompt, MTP | 862.9 / 17.49 | 799.1 / 18.39 |
| code answer, MTP | - / 20.11 | - / 20.92 |

Perplexity (score.txt, 512 tokens) 46.92 -> 46.75. Per token (no MTP) the GPU time is about 52 ms: routed experts 20,
KDA 15 (input products 8.6), MLA 5.3, shared expert 2.9. What is left:

- the B65 reads about half the B70's rate, and the even split is still best: giving the B70 more layers pushes its
  experts to host memory (B65 16 / 18 / 20 / 22 layers: tg 16.70 / 18.33 / 18.97 / 19.17; the experts are about
  66 GB against about 41 GB of VRAM)
- the routed experts read about 165 GB/s in place against 273 (B70) / 144 (B65) for one matrix
- KDA's input products are six launches a layer; three are 64-128 rows (about 3 ms a token of launch cost)
- ssm_f_b / ssm_g_b are IQ4_NL at 56 GB/s (B70) through the shared kernel (about 0.7 ms a token)
- MTP gains little (+8% at 73% acceptance): a two-token verify pass reads up to 16 experts a layer, not 8

## Decode speed-up round (2026-12-09, plan: moe-speedup-review-2026-12-09.md section 5)

All new kernels are in the silo (`silo/kda.cpp`, a copy of the shared kernels' building blocks) and each is proved bit for
bit against the launches it replaces by `nextsycl llm kernels` (the "fusion proofs" block: real matrices of layer 0 / the
first MoE layer, random activations, 1..8 columns, both cards: all "bit-identical"). Greedy output of the prose and code
prompts (256 tokens, `--ignore-eos`, MTP on and off) and the 2K-token prompt (MTP) has the same md5 as the build before,
`spec-check` worst difference 0. Numbers are tg, `--gpu 1,0`, prose prompt, no MTP, 3 runs a row, B65 layers 0-21 +
B70 22-44.

**Step 0, measurement (kept as is: no code).** `NS_PROFILE=gpu NS_PROFILE_PART=i`, ms a token on each card:

| | B65 (22 layers) | B70 (23 layers) |
|---|---:|---:|
| routed experts (gate \| up / down) | 14.3 (6.5 / 5.4) | 23.4 (14.2 / 4.0) |
| KDA (input products / output / conv, norms, gates / scan) | 8.1 (5.4 / 1.8 / 0.55 / 0.40) | 5.4 (3.4 / 1.1 / 0.5 / -) |
| MLA | 2.5 | 2.6 |
| shared expert | 1.8 | 1.4 |
| hc pre | 1.1 | 1.0 |

**Corrected (second pass, below):** these per-card numbers include the 41-token prompt pass (one of the 129 rows
divided by) - about 10% too high for decode alone. Two conclusions drawn from them were wrong:
- *"The B65's KDA input products are bandwidth-bound."* 48 MB in ~300 us is ~160 GB/s, but the B65 reads a Q4_K
  matrix at 279 GB/s cold, and its IQ3_S kernel runs 197 GB/s with the matrix in L2 against 179 cold: the IQ3_S
  products are bound by the kernel's decode work (the B65/B70 rate ratio, 0.56, follows the cards' core counts, not
  their memory), not by DRAM.
- *"Router on the card saves under 0.1 ms."* `ROUTE_HOST_NS` timed only the host's pick. The card idles from the end of
  the router products through two blocking read-backs, the pick, `ensure` and the next submits: measured from device
  stamps (`MoE bubble`), 0.63 ms a token on the B65 and 1.72 on the B70 (decode alone) - 2.3 ms, 5% of a token. The
  second pass removes it by reordering, not by moving the router.

Baseline tg (this build before the round): 20.52 / 20.51 / 20.60 (first batch), 20.80 / 21.00 / 20.51 (the batch beside
the A/B below); the box's other jobs move a run by about 0.25.

| step | kernel, hot (B70 / B65, one column) | tg, 3 runs | kept |
|---|---|---|---|
| 1 `NS_KDA_FB_FUSE` f_b + g_b in one launch with both quantizations (4 launches -> 1) | 10.2 -> 4.9 us / 13.5 -> 9.9 us | 20.95 / 21.02 / 21.04 | yes, default on |
| 2 `NS_KDA_MULTI` six input products in one launch from a table (+ one quantize for the Q4_K v) | 154 -> 146 us / 253 -> 248 us | 21.05 / 21.08 / 21.14 | yes, default on |
| 3 `NS_GLM_MOE_FUSEQ` gate \| up + SwiGLU + q8_1 in one launch (a work-group takes 32 rows of an expert, the entries' results in local memory) | 108 -> 127 us / 200 -> 204 us (slower hot) | 20.75 / 20.68 / 20.80 | no, default off (no gain over the baseline) |
| all three | | 20.92 / 21.01 / 21.04 (first batch), 20.97 / 21.14 / 21.06 (A/B) | |
| 3 down kernel `NS_GLM_MOE_KU` 1 / 4 (a sweep) | | 21.10, 20.82 / 21.01, 20.80 (default 2: 20.77) | no change (noise) |
| 3 down kernel `NS_GLM_MOE_RPG` 2 / 8 rows a work-group (new knob) | | 20.90, 20.87 / 20.89, 20.80 | no change (noise) |

Steps 1 and 2 together: about +1.5% (tg 20.8 -> 21.05) in this pass; re-measured on/off in the second pass (3 runs
each, interleaved): **+0.9%** (21.25 -> 21.44); either one alone is within noise. The launches are cheaper than
estimated (the products' cost is decode work, see the correction above). Step 3's fusion is exact but not a win (its work-group tile of 32 rows
loses the persistent kernel's table reuse); kept as a switch. The plan's ~21 target is met only at its low end.
Step 5 (ping-pong KDA banks, ~0.2-0.3 ms and only on a rejected draft) was not started.

## Second pass (2026-12-09 evening): the router bubble, MTP drafting

Everything below is exact: greedy ids of the prose and code prompts (256 tokens, MTP on and off) and the 2K-token
prompt (MTP) have the same md5 as main's build (6244ad6d, its own silo: prose 602da042, code 713f5797, pp2k
fb28732b), `spec-check` worst difference 0 (46 rows). New kernels: none kept. tg is `--gpu 1,0`, 256 tokens,
3 runs a row, the variants interleaved in one batch (the box ran other agents' builds and a llama.cpp dump beside some
batches: a row with an outlier says so).

**Measuring decode alone.** `NS_PROFILE=gpu` sections divided by tokens include the prompt pass, so each profile is
now two runs (32 and 160 tokens) and the difference / 128. New sections: `MoE bubble (read-back, pick)` (device time
from the last work queued before the read-back to the next work queued after the pick: the card idle), `hc post`, and
`= layers' device span` (a part's whole layer loop on the device).

| ms a token, decode | B65 before | B65 after | B70 before | B70 after |
|---|---:|---:|---:|---:|
| MoE bubble | 0.63 | 0.00 | 1.72 | 0.08 |
| layers' device span | 27.6 | 27.0 | 25.0 | 25.0 |
| routed experts | 11.2 | 11.4 | 10.9 | 11.3 |
| KDA (input products) | 7.5 (4.3) | 7.7 | 4.7 | 4.8 |
| MLA / shared expert / hc pre | 2.3 / 1.6 / 0.9 | 2.3 / 1.5 / 0.9 | 2.5 / 1.2 / 0.9 | 2.6 / 1.2 / 0.9 |

(0.08 ms is the profile's resolution here: 0.01 s / 128.)

**Step 2a, `NS_MOE_SHARED_FIRST` (kept, default 1).** Decode puts the router's and the guess's logits in one buffer
(the guess from a 256-byte boundary), copies it in queue order into pinned host memory, queues the routing-free shared
expert behind the copy, and spins on the landing area (a sentinel; past 1 s it syncs the queue, which holds the copy).
The card computes the shared expert while the host waits and picks. Mode 2 (one blocking read, the old order) and 0
(main's two reads) stay for comparison. tg: main 20.92 / 20.71 / 20.93; mode 0 21.00 / 21.05 / 21.16; mode 2 21.08 /
21.32 / 21.30; **mode 1 21.54 / 21.52 / 21.51** (+2.2% over mode 0, +3.1% over main with the KDA fusions).

**Step 2b, router top-k on the card and device-side expert dispatch: dropped.** With the bubble at 0.00 / 0.08 ms a token
there is nothing left for them to hide, and a card top-k is not exact for free: the host's sigmoid uses libm's
`exp`, the card's differs in the last bit, so near-ties could pick other experts. A dispatch without any read-back
would only work for layers whose experts are all resident at queue time, which only the host knows (two B65 layers are
whole in VRAM; ~7 experts a token are swapped in).

**Graphs (the earlier rejection re-checked): not built.** The device work of both cards (sections, bubble excluded) is
~48 ms a token against a wall of ~46.5 ms at tg 21.5 (the profile's own stamps cost ~1-2 ms a card): the cards are
busy nearly the whole token now that the bubble is gone, and a span's unattributed time (span minus its sections, ~1.9
ms a card) is mostly the ~300 profiling stamps themselves. Graph replay could save at most ~1 ms a token.

**Argmax on the card: not built.** The head's logits read-back (620 KB, the GPU synced first) is 0.08 ms a token (host,
`~ head logits read-back`), plus a host argmax of ~0.05 ms: ~0.3% at most.

**IQ3_S decode-work variants (dropped, code removed).** Since the IQ3_S products are bound by decode work, two
exact variants of the weight decode (mmv.cpp, kda.cpp) were proved bit-identical in the harness (1..8 columns, attn_q,
an expert, the shared down, the six input products) and timed hot, one column, B65 / B70:

| decode | attn_q 8192x4096 | expert 2048x4096 | six input products |
|---|---:|---:|---:|
| byte grid x sign (current) | 73.0 / 38.0 us | 22.4 / 11.2 | 242 / 143 |
| float grid in local memory + sign-bit flip | 83.0 / 43.9 | 25.5 / 12.5 | 262 / 151 |
| byte grid + sign-bit flip | 72.7 / 38.1 | 22.4 / 11.3 | 242 / 143 |

The float grid's 16-byte local loads cost more than the conversions they save; the flip alone is what the compiler
already emits. tg with the float grid (mode 1): 21.27 / 21.17 / 21.13 against 21.54 / 21.52 / 21.51.

**Expert time without swaps.** `NS_FREE_MISSES=1` (wrong output: misses read resident slots; prefetches still copy):
tg 23.25 / 23.18 against ~21.5, so swap-ins still cost ~4 ms a token. Per card, decode, the expert kernels read gate | up
at ~195 GB/s and down at ~170 on the B70 (single-matrix rate 258 cold) and ~168 / ~116 on the B65 (144): the B70's
experts are well below its own one-matrix rate, so "the expert gap is mostly the card mix" holds only for the B65.

**Earlier fusions re-verified** (mode 1, 3 runs each, interleaved): both on 21.47 / 21.35 / 21.50; f_b+g_b off 21.54 /
21.24 / 21.35; six-input off 21.39 / 21.41 / 21.41; both off 21.18 / 21.26 / 21.31; `NS_GLM_MOE_FUSEQ=1` 21.42 / 21.20 /
21.46. Kept as they are (both on, FUSEQ off).

### MTP

MTP was slower than no MTP on prose: main 18.06 (MTP) against 20.88 (none). The draft block's drafts are accepted 74
of 182 on the prose prompt (41%), 96 of 159 on code (60%), 61 of 66 on the 2K prompt; a rejected draft costs a two-row
verify pass (up to 16 experts a layer: the B70's routed experts ~16.5 ms a token with MTP against ~11.3 without, profile) plus the
draft (~3 ms a step). `NS_MTP_HID=normed` does not change it (76 of 180, 99 of 156).

**Draft head part, `NS_MTP_VOCAB` (kept, default 65536).** The draft block's head on ids [0, 65536) (GLM's BPE ranks)
plus the 60 control tokens (65,596 of 154,880 rows); a session with more than 10% of its committed tokens outside it
drafts with the whole head (qwen4's rule). A draft call 3.44 -> 3.02 ms (-12%, device), acceptance 74 of 182 -> 75 of
181 (prose), ids identical. tg (prose MTP; the box was busy for runs 2): 18.43 / 14.13* / 18.67 -> 18.92 / 15.95* / 18.83.

**Draft policy, `NS_MTP_STOP=P,Q` (greedy) and `NS_DRAFTS` up to 3.** A draft is kept while the draft block's top-1
p >= P and the running product of (0.25 + 0.75 p) >= Q; else no further draft (none: a plain one-token pass). First
with the suggested 0.88,0.70:

| prose, tg (drafts accepted) | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| MTP, 1 draft, no stop (head part) | 18.92 (75/181) | 15.95* | 18.83 |
| `NS_DRAFTS=2`, no stop | 14.98 (84/245) | 14.96 | 14.94 |
| 1 draft + stop | 20.57 (21/25) | 20.39 | 20.51 |
| `NS_DRAFTS=2` + stop | 20.25 (21/26) | 20.39 | 20.39 |
| `NS_DRAFTS=3` + stop | 20.25 (21/26) | 20.46 | 20.30 |

Code: no stop ~21.8 (97/158), 1 draft + stop **22.69** (66 of 69), `NS_DRAFTS=2` no stop 18.48 (115/219).
The stop takes most of the verify cost away, but on prose each step still runs the draft block (3 ms) to learn its p:
no-MTP (~21.5) stays ahead there. **`NS_MTP_GATE=G`** skips the draft when the main model's own top-1 p on the token just
committed is below G, and then the draft block only writes its cache: `NS_MTP_CACHE_ONLY` (default 1) makes every
head-less draft-block pass (prompt passes included) stop after its attention - nothing reads its FFN half.

The final build (all of the above; head part on, gate off), 3 runs, interleaved with main's build (same batch):

| tg (drafts accepted) | prose | code |
|---|---|---|
| main, no MTP | 20.83 / 20.85 / 20.77 | 20.98 / 21.04 / 21.15 |
| this branch, no MTP | 21.39 / 21.53 / 21.34 | 21.77 / 21.80 / 21.74 |
| MTP, every draft kept | 18.59 / 18.79 / 18.84 (75/181) | 21.85 / 21.01 / 21.79 (97/158) |
| MTP + stop 0.88,0.70 | 20.59 / 20.56 / 20.66 (21/25) | 22.85 / 22.74 / 22.89 (66/69) |
| + `NS_MTP_GATE=0.5` | 20.61 / 20.44 / 20.55 (18/22) | 22.70 / 22.55 / 22.78 (65/67) |
| + `NS_MTP_GATE=0.8` | 20.76 / 20.67 / 20.80 (13/15) | 22.48 / 22.51 / 22.39 (52/54) |
| `NS_DRAFTS=2` + gate 0.5 + stop | 20.49 / 19.98 / 20.48 (18/23) | 23.00 / 22.84 / 22.77 (72/74) |

The gate is within noise (prose +0.7% at 0.8, code -1.6%): kept as a switch, default off. Two drafts with the stop do not
beat one. The 2K document (128 tokens, MTP) then showed the stop's cost where drafts are good: main 19.85 / 20.00 /
20.02 (61/66), no stop 19.72 / 11.95* / 19.69 (58/69), stop 0.88,0.70 18.92 / 14.89* / 18.87 (32/32; * the box busy),
whole head + stop 19.01 / 18.85 / 18.95 (35/35). A sweep of the thresholds (2 runs each):

| `NS_MTP_STOP` | prose | code | 2K document |
|---|---|---|---|
| 0,0 (every draft) | 18.45 / 18.52 (75/181) | 21.57 / 21.51 (97/158) | 19.77 / 19.65 (58/69) |
| 0.5,0.5 | 20.32 / 20.61 (56/90) | 22.38 / 22.41 (87/121) | 19.63 / 19.65 (49/54) |
| **0.7,0.6 (default)** | **20.70 / 20.65 (41/59)** | **23.16 / 23.09 (80/90)** | **19.53 / 19.50 (44/46)** |
| 0.88,0.70 | 20.47 / 20.58 (21/25) | 22.70 / 22.88 (66/69) | 18.88 / 18.88 (32/32) |

**Kept: `NS_MTP_STOP=0.7,0.6` by default** - with MTP, prose +12% and code +7% against keeping every draft, the 2K
document -1%. On prose, MTP with the stop (20.7) is still below no MTP (21.4): the draft block's ~3 ms a step to learn
p is not repaid at 41-69% acceptance. The 2K document loses 3 accepted drafts to the head part (61/66 whole head on
main against 58/69); its tg with the stop is the same either way (19.01 / 18.85 / 18.95 whole, 18.92 / 18.87 part).

**Rollback banks (plan step 5): not built.** A rejected draft copies the KDA states back (~4 MB a layer, 17 layers a
card). The B70's copies overlap the B65's next layers; the B65's ~0.3 ms runs per rejection, ~0.05 ms a token at the
measured rates. **Expert down tiling:** the earlier KU / RPG sweeps were noise and the down kernel is decode-work-bound
like the dense ones; not pursued.

## KV quantization (TurboQuant, phase 2b, 2026-12-21)

The user's directive (docs/kv-quant.md): TurboQuant KV caches, the default where they pass the noise-relative gate;
of phase 2's remaining engines the user wanted this one (2026-12-21: "only one i care about from next phase is glm"),
pushed toward the smallest width that holds. Every GLM-5.3 file the box serves runs on this engine (`llm/glm5next`):
the REAP-50 IQ3_M cards and the uncensored IQ2 cards.

**What GLM caches.** Per MLA layer (3, 7, ..., 43, and the MTP block's, 45) one latent `c` of 512 a token - no rotary
part (`rope_dimension_count` 0, docs/glm5next.md) - which is the key (scored against the absorbed query
`q~ = k_b . q`) and the value (`u = sum p c`, then `v_b`) at once. Production keeps it as q8 rows (an fp16 scale a 32,
int8 values: 544 bytes; `NS_KV=f16`: 1,024). Beside it the DSA indexer's pooled keys, float32 [128] a pool of 4 tokens
(128 bytes a token), and the 34 KDA layers' recurrent states (fixed size: not a cache). 12 latent caches: 8,064 bytes a
token of context with q8 latents (6,528 latent + 1,536 pooled keys).

**What was built** (`llm/glm5next/src/engine.rs` `Lat` / `KvPlan` / `lat_row` / `put_latents` / `attend` /
`gather_lat` / `tq_rotate`; `kernels/llm/glm5next/silo/tq.cpp`; the host side `crates/kvquant`):
- `NS_KV_QUANT=tq<N>` (N 2-6 or 8): every latent cache as TurboQuant rows of 512 (`d N / 8 + 4` bytes: 516 / 388 / 324
  / 260 at 8 / 6 / 5 / 4 bits) with ONE rotation R (the keys' role): attention scores and sums in the rotated space
  (`q~ . c = (R q~) . (R c)`, `u = R^T sum p (R c)`), and R is folded into the layer's weights at load - `k_b` becomes
  `R k_b` (the absorbed queries come out rotated) and `v_b` becomes `v_b R^T` (it reads the rotated weighted latents) -
  so nothing is rotated at run time (the first build rotated the queries and the sums: +2 s of a 128K prompt's 126).
  `k<N>v<M>` with N != M is refused: there is one vector.
- decode rows (1-8: decode, verify passes, scoring): `tq_attend`, a copy of the shared `mla_dec` (glm.cpp, untouched)
  whose only change is a cell's load - a lane's 32 coordinates are its N aligned 4-byte words of codes, the centroids
  from local memory, the row's scale applied once a dot product and once a weighted sum; prompt chunks: `tq_gather_h`
  decodes the selected cells to half for the existing GEMMs, a work-item 8 values from two aligned words with the
  centroids read from global memory (as `gather_q8_h` does the q8 rows; the first form - 32 values a work-item, the
  centroids staged in local memory - took a 128K prompt's gather from 7.7 to 15.6 s, this one 9.7 s);
- `NS_GLM_KV_LAYERS=L=off|tq<N>,...`: per-layer widths over it (the sensitivity runs; `off` keeps a layer's q8 rows);
- `...i<L>`: the indexer's pooled keys passed through a 128-wide TurboQuant row's round trip as they are pooled (still
  float32 - a quality probe; no memory is saved by it);
- sessions, `copy_session`, checkpoints (`restore` checks each latent buffer against its rows), the batch decode
  (`mla_batch`), attention capture, the MTP block's cache; the prompt cache's fingerprint names the form (`kv=q8+tq6`;
  exact caches keep `kv=q8`, so production's checkpoints still mount);
- `NS_KV_QUANT=off` (and unset: `DEFAULT_KV_QUANT = None`) is the old path: the same calls in the same order.

### The gate (REAP-50 IQ3_M, `--gpu 0,1` as served: B70 layers 0-21, B65 22-44; no MTP)

`tooling`-style runs in the work dir (`gate3.sh`, the gate of docs/kv-quant.md with two references): every width
scored against **production's caches (q8 latents, `NS_KV_QUANT=off`)** and against **fp16 latents (`NS_KV=f16`)**, each
reference with its own noise run (the exact caches with one layer moved across the split, `NS_SPLIT=21`: rounding
alone). The exact runs are deterministic (the q8 run again: KL 0, top-1 100%). KL mean / top-1 the same (%), 256 scored
tokens after 4K / 32K / 128K of the repository's docs and of its source code:

| run | against | docs 4K | docs 32K | docs 128K | code 4K | code 32K | code 128K |
|---|---|---|---|---|---|---|---|
| noise (split 21) | q8 | 0.00201 / 98.4 | 0.00112 / 97.7 | 0.00100 / 100 | 0.00320 / 98.4 | 0.00075 / 98.8 | 0.00077 / 98.4 |
| fp16 latents | q8 | 0.02319 / 90.6 | 0.01378 / 93.8 | 0.13363 / 96.1 | 0.02146 / 93.4 | 0.01243 / 96.1 | 0.01236 / 96.1 |
| tq8 | q8 | 0.02037 / 95.7 | 0.01254 / 94.5 | 0.09146 / 95.3 | 0.01992 / 94.5 | 0.01616 / 95.3 | 0.01226 / 96.1 |
| tq6 | q8 | 0.02563 / 94.1 | 0.01544 / 91.0 | 0.09623 / 96.1 | 0.01933 / 94.5 | 0.01686 / 94.1 | 0.01156 / 96.1 |
| tq5 | q8 | 0.02988 / 89.8 | 0.01956 / 90.6 | 0.17340 / 95.7 | 0.03613 / 92.2 | 0.01973 / 94.9 | 0.01345 / 94.1 |
| tq4 | q8 | 0.04168 / 88.7 | 0.02833 / 90.2 | 0.12565 / 94.5 | 0.05501 / 92.6 | 0.02522 / 92.2 | 0.02113 / 94.9 |
| noise (fp16, split 21) | fp16 | 0.00143 / 98.0 | 0.00106 / 98.4 | 0.00222 / 99.2 | 0.00115 / 98.4 | 0.00069 / 99.2 | 0.00061 / 99.2 |
| **q8 (production, off)** | fp16 | 0.02282 / 90.6 | 0.01383 / 93.8 | 0.11544 / 96.1 | 0.02150 / 93.4 | 0.01217 / 96.1 | 0.01152 / 96.1 |
| tq8 | fp16 | 0.02041 / 92.2 | 0.01179 / 97.7 | 0.11631 / 94.1 | 0.02556 / 92.2 | 0.01273 / 95.7 | 0.01188 / 96.9 |
| tq6 | fp16 | 0.02673 / 92.6 | 0.01460 / 93.0 | 0.11770 / 96.5 | 0.02574 / 94.5 | 0.01752 / 93.4 | 0.01168 / 95.3 |
| tq5 | fp16 | 0.03350 / 88.3 | 0.01989 / 95.3 | 0.11380 / 94.5 | 0.04983 / 92.2 | 0.01876 / 93.8 | 0.01740 / 95.7 |
| tq4 | fp16 | 0.04099 / 91.0 | 0.02644 / 93.0 | 0.16532 / 95.7 | 0.08059 / 89.5 | 0.02695 / 92.6 | 0.02616 / 92.6 |

Greedy text (code prompt; story prompt) against the q8 record, 256 tokens: noise 165 (margin 0.090); 34 (0.053) - f16
6 (0.113); 44 (0.752) - tq8 4 (0.067); 22 (0.109) - tq6 67; 34 (0.053) - tq5 6 (0.113); 0 (0.789) - tq4 4 (0.067); 0
(0.789). (A part at a near tie - margin < 0.25 - passes; tq5 and tq4 lose the story at its first token, where the
reference was sure.)

**Verdict.** Against production's q8 latents nothing passes - not even fp16 latents: q8 itself is KL 0.012-0.12 from
fp16, 10-100x the rounding noise. Read relative to production instead (against fp16, a width no further than 1.25x q8's
own KL and 2 points of its top-1 - a reading proposed here, not the accepted gate): **tq8 passes every cell**, tq6 fails
one (code 32K: 0.0175 against 0.0152), tq5 and tq4 most. **The user's decision (2026-12-21, after the speed and memory
numbers): production's q8 latents stay the default** (`DEFAULT_KV_QUANT = None`); tq8 is an option (`NS_KV_QUANT=tq8`):
4% less memory, pp 1-2% slower.

**Each layer alone** (`sens.sh`: one MLA layer quantized, the other ten q8; 4K, KL / top-1 against q8): the sensitivity
sits in the first MLA layers - layer 3 alone at tq8 moves the distributions as much as all eleven - and falls off along
the stack; the last layers take even 4 bits almost for free.

| layer | 3 | 7 | 11 | 15 | 19 | 23 | 27 | 31 | 35 | 39 | 43 | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tq8 docs | 0.0201 | 0.0143 | 0.0126 | 0.0085 | 0.0048 | 0.0018 | 0.0008 | 0.0003 | 0.0003 | 0.0001 | 0.0001 | 0.0204 |
| tq8 code | 0.0222 | 0.0171 | 0.0137 | 0.0082 | 0.0047 | 0.0015 | 0.0007 | 0.0003 | 0.0001 | 0.0001 | 0.0000 | 0.0199 |
| tq4 docs | 0.0299 | 0.0273 | 0.0244 | 0.0193 | 0.0137 | 0.0063 | 0.0025 | 0.0014 | 0.0009 | 0.0010 | 0.0005 | 0.0417 |
| tq4 code | 0.0252 | 0.0213 | 0.0264 | 0.0265 | 0.0112 | 0.0043 | 0.0021 | 0.0014 | 0.0007 | 0.0008 | 0.0005 | 0.0550 |

So no small set of layers carries the error the way Inkling's slot 5 did: every early layer alone is already ~10x the
noise (0.002), and keeping them exact while quantizing the late ones saves little (the latents are 5 of 11 layers'
worth there). Mixed widths would buy memory, not quality: e.g. layers 27-43 and the MTP block at tq4 with the rest at
tq8 averages 388 bytes (tq6's) at about tq8's KL plus ~0.006.

**The indexer's pooled keys** (`NS_KV_QUANT=tq8i8` / `tq8i4` with every latent layer `off`: only the pooled keys through
a TurboQuant row's round trip): KL 0.0188 / 0.0209 (8 bits, docs / code) and 0.0229 / 0.0213 (4 bits) - as much as
quantizing the latents, since the top-512 pool picks change (NemoChonk's finding). They stay exact float32 (128 bytes a
token); a compressed store would also need its own scoring kernel.

### The gate (uncensored IQ2, `--gpu 0,1`; the same runs)

After the user's decision the 128K docs row and the code rows were run for tq8 (and q8 against fp16) only.

| run | against | docs 4K | docs 32K | docs 128K | code 4K | code 32K | code 128K |
|---|---|---|---|---|---|---|---|
| noise (split 21) | q8 | 0.00139 / 99.2 | 0.00096 / 97.7 | 0.01151 / 98.4 | 0.00078 / 98.8 | 0.00075 / 99.6 | 0.00067 / 98.8 |
| fp16 latents | q8 | 0.01465 / 94.1 | 0.00660 / 95.3 | 0.11838 / 93.8 | 0.00980 / 94.9 | 0.00629 / 98.0 | 0.00469 / 98.4 |
| tq8 | q8 | 0.01421 / 94.1 | 0.00663 / 97.3 | 0.19564 / 95.3 | 0.01204 / 94.1 | 0.00682 / 97.7 | 0.00398 / 97.7 |
| tq6 | q8 | 0.01623 / 92.2 | 0.00877 / 93.8 | - | - | - | - |
| tq5 | q8 | 0.01856 / 92.2 | 0.00916 / 94.9 | - | - | - | - |
| tq4 | q8 | 0.02769 / 91.0 | 0.01461 / 93.4 | - | - | - | - |
| noise (fp16, split 21) | fp16 | 0.00103 / 98.0 | 0.00093 / 98.8 | 0.00543 / 98.4 | 0.00080 / 98.4 | 0.00068 / 99.6 | 0.00054 / 99.2 |
| **q8 (production, off)** | fp16 | 0.01476 / 94.1 | 0.00657 / 95.3 | 0.07064 / 93.8 | 0.00955 / 94.9 | 0.00616 / 98.0 | 0.00459 / 98.4 |
| tq8 | fp16 | 0.01429 / 92.6 | 0.00648 / 97.3 | 0.12688 / 96.1 | 0.00926 / 95.3 | 0.00530 / 98.4 | 0.00441 / 98.4 |
| tq6 | fp16 | 0.01525 / 93.8 | 0.00872 / 96.9 | - | - | - | - |
| tq5 | fp16 | 0.01968 / 93.4 | 0.00910 / 95.3 | - | - | - | - |
| tq4 | fp16 | 0.02722 / 91.8 | 0.01374 / 95.3 | - | - | - | - |

Greedy (code; story) against the q8 record: noise 95 (0.715); 93 (0.198) - f16 0 (0.100); 106 (0.173) - tq8 0 (0.100);
56 (0.870). The same picture as REAP: tq8 is as far from fp16 as q8 is in five of six cells; the 128K docs cell is
dominated by a few rows (max KL 6-10 for every run there, the noise run 0.0115 mean) and has tq8 at 1.8x q8's KL. The
story's greedy text with tq8 parts from q8's at token 56 where q8 was sure (margin 0.87) - a strict greedy failure,
as the fp16 latents' own record also parts at its first token (a near tie).

### Exactness, drafts

- `NS_KV_QUANT=off` against main's build (5e431600, the deployed dist), REAP-50 IQ3_M `--gpu 0,1`: greedy text of the
  prose and code prompts (256 tokens, MTP on and off) and of the 4K docs prompt (128 tokens, MTP) the same md5
  (a5437fbd, 66225161, 2689ddc2), drafts accepted the same (55 of 66, 105 of 110, 16 of 17), the audit records (2
  prompts, 232 + 256 tokens) followed exactly (100%). Every exact run is deterministic (the q8 scoring run again: KL 0).
- tq8 (the default) with MTP: drafts 47 of 60 (prose), 109 of 112 (code), 13 of 13 (4K docs) - about q8's rate - and the
  drafted text is the same as tq8's greedy text without drafts (md5 4a4b4639, 90677a61): the verify rows read the
  caches as one-token passes do.

### Memory (the load plan's reserve for a 1M + 32K card, both GPUs)

12 latent caches and the pooled keys: 8,064 bytes a token of context with q8 latents, 7,728 with tq8 (-4%), 4,656 with
tq4. REAP-50 IQ3_M at `--ctx 1048576,32768`: held for the sessions 3.38 + 4.74 GiB (q8), 3.24 + 4.54 (tq8: +33 experts in
VRAM of 3,240), 1.95 + 2.74 (tq4: +312). The uncensored IQ2 file loads and serves at 512K + 32K and at 1M + 32K with
either cache (q8: 3.38 + 4.74 GiB held, experts 2,631 + 2,299 in VRAM; tq8 3.24 + 4.54, 2,652 + 2,328): its cards
stopped at 256K for want of a test, not of memory. tq8 buys no new context - it is the form the user chose.

### Speed (tq8 against production's q8 latents, paired; pp = prompt, tg = generation, tok/s)

`llm generate --ids <docs and code> --max 128 --ignore-eos`, MTP on (as served), `--gpu 0,1`, pinned mirror 30 GiB,
each round each length each cache in turn, n = 4, the mean paired change with its 95% t interval. With MTP the tg
change follows the drafts the two texts happen to take (accepted drafts a run, q8 / tq8: 9 / 14 at 4K, 31 / 30 at 32K,
38 / 32 at 128K, 13 / 17 at 256K - the same every round); the no-MTP rows below are the caches' own cost.

REAP-50 IQ3_M:

| context | q8 pp | q8 tg | tq8 pp | tq8 tg | pp change | tg change |
|---:|---:|---:|---:|---:|---|---|
| 4K | 753.1 | 17.38 | 748.1 | 16.73 | -0.7% [-4.0, +2.6] | -3.8% [-4.6, -2.9] |
| 32K | 1,108.8 | 19.17 | 1,093.0 | 18.83 | -1.1% [-2.1, -0.2] | -2.1% [-3.5, -0.7] |
| 128K | 1,078.4 | 17.12 | 1,060.2 | 16.09 | -1.8% [-2.0, -1.5] | -6.0% [-6.6, -5.5] |
| 256K | 925.8 | 14.88 | 913.5 | 15.10 | -1.3% [-1.5, -1.0] | +1.4% [+0.8, +2.1] |

## Copy drafts (2026-12-26)

The qwen4 engine's echo (docs/ports/qwen4-35b-a3b.md round 11; after the museglimmer engine's, itself after Sneo's Muse Glimmer
work, MIT) beside the draft block: when the answer repeats the conversation, the continuation of the earlier copy is a draft that
costs no draft-block pass. Measured on the uncensored IQ2 card (`glm-5.3-flash-uncensored`, as registered: `--gpu 0,1`, 64K;
MTP on, 1 draft, the stop 0.7,0.6). Build copy, scripts and work dir as deepseek41's copy drafts (docs/ports/deepseek41-1214.md):
`/var/mnt/4TBSSD/g4-work/glm/` (`gen.sh`, `s1.sh`), `bench/` (`srv.sh glm`, `ab.sh`). pp = prompt tokens / s, tg = generated
tokens / s; greedy, `--effort low` / `reasoning_effort` low.

### Step 1: the prize

The card as it is (07f53d5b, `llm generate`, greedy, effort low, MTP as served), the copy analysis of its texts (`prize.py`, as
deepseek41's), and the engine's own prompt lookup (`NS_NGRAM=4`: the 3-gram's earlier follower, 4 drafts, 5-row passes with
snapshots) on the edit:

| task | prompt | generated | copy >= 8 / 16 / 32 | in runs >= 8 / 16 / 32 | tg (MTP drafts kept) |
|---|---|---|---|---|---|
| edit (900) | 819 | 808 | 93.4% / 88.5% / 78.6% | 790 / 790 / 790 | 18.56 (399 / 403); `NS_NGRAM=4` 18.55 (602 / 642 lookups kept) |
| code (Python, 256) | 71 | 256 | 0.8% / 0 / 0 | 16 / 0 / 0 | 20.58 (101 / 112) |
| chat (200) | 99 | 200 | 0 | 0 | 23.10 (77 / 90) |
| long (10.7K question, 256) | 10,707 | 256 | 37.5% / 9.0% / 0 | 169 / 98 / 0 | 19.21 (100 / 105), pp 804 |

The echo's first guess over these texts with the true prefix: 2-token matches 33 of 74 right, 3 32 of 48, 4-5 53 of 72, 6-11 91 of
122 (75%), 12-23 97 of 100, 24+ 672 of 678.

**What a verify pass costs** (the edit, this build's `NS_GLM_ECHO_FIX=N`, a step's wall time from `NS_GLM_STEPLOG`, medians):

| rows | 1 (plain) | 2 (MTP: + the draft block's pass) | 2 (copy) | 4 (copy) | 8 (copy, wide) | 16 |
|---|---|---|---|---|---|---|
| ms a step | 62-65 | 95-100 | 99.3 | 193.5 | 355.9 | not built (~10.9 one-row passes by the slope) |
| against one row | 1 | 1.5 | 1.57 | 3.07 | 5.7 | |
| tokens kept a step | 1 | 2.0 | 1.99 | 3.93 | 7.66 | |
| ms a token | 63 | 47-50 | 51.2 | 49.8 | 47.1 | |
| run tg (808 tokens) | | 18.56 (as served) | 19.06 | 19.89 | 20.95 | |

A row costs ~0.66 of a one-row pass here (each row's 8 of 288 experts a layer, most of the 12,096 off the cards), more than on
deepseek41, and the draft block's two-row step already keeps two tokens at 1.5 one-row times: a copy step
of 8 rows keeps a token for 0.74 one-row times against MTP's 0.77. The prize is the edit's MTP steps that run slower than their
median (the drive-bound first tokens, the edit's points) and the passes saved: this build's first planner (deepseek41's shape and
margins) 21.29 (+14.7%). The engine's
own lookup (`NS_NGRAM`, 3-gram, 4 drafts) gains nothing (18.55): its 5-row passes cost 3.7 one-row times for 4.7 tokens and it
drafts wherever a 3-gram repeats. 16 rows: ~10.9 for up to 16 tokens, ~0.68 a token at best against 8 rows' 0.74 - not built.

### What changed

| change | file | switch | numerics |
|---|---|---|---|
| copy drafts: the decoder indexes its conversation (the server's `set_context`; with the draft block loaded), the qwen4 engine's echo (`echo.rs`) | `echo.rs`, engine `Decoder` | `NS_GLM_ECHO` (default 1) | none |
| the planner (deepseek41's, `copy.rs`): per step, planned at the end of the step before so the draft block makes no draft for a copy step (its pending rows go into its cache at the next pass's start, as after a two-request batch); the measured shape above; the rate it must beat the draft block's steps (verify + its draft pass); a 1.4 margin until the echo has been right 16 times in the conversation (counted on every step), none after; a first guess 0.8+ likely; at most 3 guesses + 2 a right one so far | `copy.rs`, engine `plan_copy`, `step` | `NS_GLM_ECHO_ROWS` (8), `NS_GLM_ECHO_FIX`, `NS_GLM_STEPLOG` | none |
| wide verify passes: past the sessions' KDA snapshots (`max_drafts()`, 1 as served), a pass of up to 8 rows keeps each KDA layer's state and convolutions' last inputs before it (in the first snapshot slot) and its convolution inputs and scan inputs (q, k, v, the decay factors, beta: ~1.8 MB a layer a session at 8 rows, in the load plan's reserve); a rollback to row k puts the state back and scans rows 0..k-1 again with the same kernel (`ns_kda_scan` is sequential over rows: the state after row k-1 the pass's), the convolutions' last inputs from the inputs before the pass and the kept rows | engine `WideKda`, `run_layers`, `rollback_wide` | - | bit for bit (spec-check) |
| the indexer ring (8 slots, slot pos % 8) after a wide pass: a row 8 past an earlier position takes its slot, so a rollback to fewer than 3 rows would have lost the next pool's first keys (the "3+-row verify passes drifted" of the ring's own comment, at 6-8 rows) - the ring before the pass is kept and the slots of the positions before the pass put back | engine `Wide::Mla`, `rollback_wide` | - | fixes what 6-8-row passes would break |
| `max_verify` is 8 with copy drafts (spec-check `--rows 2..8`) | lib | - | - |

### Speed: the baseline against this build (server, interleaved)

`bench/srv.sh glm`: a test server of the card's registered env (`llm serve ... --gpu 0,1 --ctx 65536 --parallel 2`, MTP on, a
fresh copy of its expert profile), the tasks at t0 with `reasoning_effort` low (as deepseek41's bench: edit900, edit, code, chat,
long = a 10.7K-token document question, doc8k = a 14.3K-token summary, rscode, prose). Rounds 1 (baseline first) and 2 (this
build first) with a 1.15 margin once the echo is proven, tg:

| task | baseline | this build | gain | drafts kept / made (MTP + copies) |
|---|---|---|---|---|
| edit900 | 18.50 / 18.46 | 19.59 / 19.85 | +6.7% | 533 / 536, 563 / 566 |
| edit (256) | 19.48 / 19.48 | 19.55 / 19.51 | +0.3% | 130 / 130 (no copy step) |
| code | 21.94 / 21.89 | 22.11 / 21.84 | +0.3% | 120 / 125 |
| chat | 21.83 / 22.12 | 22.35 / 22.08 | +1.1% | 71 / 87 |
| long | 20.13 / 20.00 | 20.27 / 20.16 | +0.7% | 102 / 106 |
| doc8k | 19.86 / 19.78 | 19.96 / 19.81 | +0.3% | 101 / 120 |
| rscode | 21.04 / 21.12 | 21.25 / 21.09 | +0.4% | 131 / 136 |
| prose | 21.59 / 21.65 | 21.82 / 21.61 | +0.4% | 74 / 89 |

Only the edit takes copy steps (every other task's drafts are the baseline's MTP drafts, the same counts); the others' +0.3-1.1%
is round 1's order (the second server of a round a little faster: round 2 alone is within 0.3%). pp unchanged (long 842 / 842
against 859 / 841). The REAP-50 IQ3_M card (`glm-5.3-flash-reap50-iq3m`, one round, baseline first): edit900 22.98 -> 24.30
(+5.7%), code 24.06 -> 24.20, chat 21.58 -> 21.77; the texts the same.

The margin then went (ea5f678b: none once the echo is proven - the first planner, which priced copies lower, had taken +14.7% on
the edit). Rounds 3 (this build first) and 4 (baseline first), the final build, tg:

| task | baseline | **this build** | gain | drafts kept / made (MTP + copies) |
|---|---|---|---|---|
| **edit900** | 18.45 / 18.45 | **20.68 / 20.82** | **+12.5%** | 679 / 686 |
| **edit (256)** | 19.47 / 19.49 | **21.43 / 21.53** | **+10.3%** | 211 / 212 |
| code | 21.88 / 21.91 | 21.73 / 21.93 | -0.3% | 120 / 125, 119 / 125 |
| chat | 22.11 / 22.14 | 22.02 / 22.21 | 0.0% | 71 / 87 |
| long | 20.08 / 20.06 | 20.20 / 20.37 | +1.1% | 105 / 109, 106 / 110 |
| prose | 21.95 / 22.02 | 21.84 / 22.04 | -0.2% | 74 / 89 |

pp unchanged (long 767-850 both, the spread of the first server after a load). The texts: 6 of 6 the baseline's bytes in both
rounds.

### Exactness

- **`nextsycl llm spec-check --rows R`** (the edit prompt, 40 tokens): R = 8 (wide passes, the rollback's scan again) and 2 (the
  snapshot path) - **0 rows with any difference** (264 / 78 rows, worst max|diff| / max|ref| 0.00e0).
- **Greedy texts**: `llm generate` of the edit at fixed 2 / 4 / 8-row copy passes and under the planner: the baseline's ids
  (md5 25797783). Every server round: every text the baseline's bytes (8 of 8 in rounds 1-2, 6 of 6 in rounds 3-4, 3 of 3 on
  the REAP-50 card).
- At a temperature the draft block keeps its speculative sampling (its draft drawn from its own distribution, kept with
  min(1, p / q)); a copy guess is a point draft, kept when the sampler's draw for its row is the guess. Both are exact in
  distribution, but they spend the sampler's draws differently, so a seeded text at a temperature is another sample than the
  baseline's (as MTP's already is against plain decoding).

### What is left

- A row costs ~0.66 of a one-row pass (each row brings its own 8 of 288 routed experts): the draft block's 2-row
  step is almost as good per token as an 8-row copy step, so copies win only on long sure runs. Cheaper wide rows (the experts
  a pass's rows share read once, guessed ahead for every row) would make 16-row passes worth building.
- The engine's own prompt lookup (`NS_NGRAM`, off by default) is now beside the echo and loses to it everywhere measured (it
  drafts on any repeated 3-gram, 5-row passes at most); it could go.
- Not measured: the REAP-50 cards' long contexts (256K-1M: the wide room is per session, ~60 MB at 8 rows), `NS_DRAFTS=2|3`
  (the snapshots then cover 3-4 rows and wide passes start later), TurboQuant latents with copies (the verify rows read the
  caches as one-token passes do, as with MTP).

## Stand-ins (2026-12-27)

The deepseek41 engine's expert stand-ins (docs/ports/deepseek41-1214.md, Stand-ins: LocalMaxxer's DeepSeek "Turbo" idea, MIT,
our own format, fitter and rule) tried on this engine at the user's word ("try glm too"). Here an expert that is not on a card
sits in pinned host memory (no file tier with the cards' memory: the IQ2 file's 12,096 experts are 6,109 in VRAM and 5,987 in
pinned memory at 64K, 6.75 MiB each; the REAP file's 6,048 of 10.31 MiB: 4,291 on the cards and 1,757 in pinned memory at 64K),
and a decode pass that routes to one copies it up first.

Code: copies of deepseek41's `standin.rs` and `standin_fit.rs` in `llm/glm5next/src/` (the same file format, sketch, rule and
capture blocks; the fitter's shares are an expert's weight over its row's weights' sum, its layers and expert count come from
the capture: GLM's first three layers are dense), `sti.rs` (the switches, the choice, the stand-ins' sum), and a few lines in
`engine.rs`'s `moe` (decode only, not the MTP block's layer: the cold experts are taken out of the layer's routing before
`ensure`, so they are never copied; the stand-ins' sum is added to the output through the combine kernel with one entry a row;
the next layer's prefetch skips guesses under the cold bar; the capture). No kernel changed.

Switches (docs/environment.md): `NS_GLM_STANDIN=zero` leaves a cold expert out - the plain baseline, as the -fast card does on
DeepSeek - and `NS_GLM_STANDIN=FILE` adds its sketch instead; `NS_GLM_STANDIN_SKIP` (0.2) the share bar, `_PRIO`, `_PUFF`,
`_MAX_LEFT`, `_RANKS`, `_AHEAD_BAR` (0.75), and the capture `NS_GLM_STI_CAPTURE`. Unset, none of it runs (proof below).

### Step 1: how many experts are off the cards, and what they cost

`llm generate` of each card as served (its registry file, env, GPUs and context; a fresh copy of its expert profile), the chat
prompt, 256 tokens greedy, `--no-mtp --ignore-eos` (one token a pass, so the passes compare); "off-card uses" = decode's
swaps from host memory plus the prefetched experts it then used, a token; "no copies" = the same run with `NS_FREE_MISSES=1
NS_PREFETCH=0` (a measurement switch: a miss reads a resident slot's weights, wrong output) - the most any treatment of the
off-card experts could give:

| card (GPUs, context) | experts in pinned memory | off-card uses a token (of 336) | tg | tg with no copies | decode time on them |
|---|---|---|---|---|---|
| glm-5.3-flash-uncensored (0,1; 64K) | 5,987 of 12,096 | 20.9 (6.2%) | 20.19 | 24.80 (+22.8%) | 18.6% |
| glm-5.3-flash-uncensored-256k (1,0; 256K) | 6,193 | 26.9 (8.0%) | 19.51 | 25.23 (+29.3%) | 22.7% |
| glm-5.3-flash-reap50-iq3m (1,0; 64K) | 1,757 of 6,048 | 6.3 (1.9%) | 21.90 | 24.26 (+10.8%) | 9.7% |
| glm-5.3-flash-reap50-iq3m-1m (1,0; 1M) | 2,429 | 11.5 (3.4%) | 20.08 | 24.23 (+20.7%) | 17.1% |

(The -128k and -256k / -512k cards lie between their family's two rows; with the draft block on, as served, the same runs read
tg 23.11 / 21.43 / 27.75 / 23.63.)

Every card has off-card experts; the IQ2 cards the most (6-8% of a token's 336 routed uses cost 19-23% of decode), the REAP
64K card the fewest (1.9% of the uses, 10% of the time: even making every off-card expert free reaches only +10.8%, the
bar's edge). The work below is on the IQ2 64K card, `glm-5.3-flash-uncensored` (the largest share of the time it could win).

### The fit (the IQ2 card)

Capture: `llm audit` of the exact card (`NS_GLM_STI_CAPTURE`, `NS_PROMPT_F16_MIN=0` so prompt chunks take the grouped kernels
whose output rows are captured, `NS_PREFILL_CHUNK=2048`, `--mirror-gib 32` to hold the memory: placement only) on 44 calibration
prompts (`prompts/calib-a.jsonl` + `calib-b.jsonl`, the DeepSeek round's), 256 tokens a reply, the draft block on: 17,394 prompt
tokens and 11,121 generated ones, 84 GB (3.1 MB a token: x and eight expert rows at each of the 42 MoE layers). The fit as
DeepSeek's (rho 0.1, rank 8, held-out whole texts), the samples' shares by their row's weight sum; the experts have a median of
600-750 samples (more than DeepSeek's: 288 experts, 8 routed). Held-out error (1 = the zero row; DeepSeek's columns: the
all-share fit on six layers, and everything on the small shares the switch replaces):

| layer | all-share fit, all held out: mean / r4 | all-share fit, shares < 0.2: mean / r4 | small-share fit (< 0.25), shares < 0.2: mean / r1 / r2 / r4 / r8 | median samples (small shares) |
|---|---|---|---|---|
| 3 | 0.97 / 0.76 | 1.01 / 0.95 | 0.98 / 0.93 / 0.91 / 0.89 / 0.88 | 655 |
| 4 |  |  | 0.99 / 0.96 / 0.95 / 0.94 / 0.93 | 702 |
| 5 |  |  | 0.99 / 0.97 / 0.96 / 0.95 / 0.94 | 712 |
| 6 |  |  | 0.99 / 0.97 / 0.96 / 0.95 / 0.94 | 721 |
| 7 |  |  | 0.98 / 0.83 / 0.82 / 0.82 / 0.81 | 647 |
| 8 |  |  | 0.98 / 0.76 / 0.76 / 0.75 / 0.74 | 668 |
| 9 |  |  | 0.99 / 0.92 / 0.91 / 0.90 / 0.89 | 651 |
| 10 | 0.98 / 0.84 | 1.00 / 0.96 | 0.99 / 0.97 / 0.96 / 0.96 / 0.95 | 680 |
| 11 |  |  | 0.98 / 0.97 / 0.96 / 0.96 / 0.95 | 653 |
| 12 |  |  | 0.96 / 0.79 / 0.79 / 0.78 / 0.78 | 668 |
| 13 |  |  | 0.98 / 0.96 / 0.96 / 0.95 / 0.95 | 689 |
| 14 |  |  | 0.97 / 0.83 / 0.82 / 0.82 / 0.81 | 637 |
| 15 |  |  | 1.00 / 0.96 / 0.96 / 0.95 / 0.94 | 598 |
| 16 |  |  | 0.98 / 0.87 / 0.87 / 0.86 / 0.86 | 708 |
| 17 |  |  | 0.99 / 0.96 / 0.96 / 0.95 / 0.95 | 682 |
| 18 |  |  | 0.98 / 0.96 / 0.96 / 0.95 / 0.95 | 643 |
| 19 |  |  | 0.95 / 0.58 / 0.57 / 0.57 / 0.57 | 604 |
| 20 | 0.97 / 0.69 | 1.02 / 0.95 | 0.98 / 0.96 / 0.95 / 0.95 / 0.94 | 653 |
| 21 |  |  | 0.98 / 0.92 / 0.92 / 0.91 / 0.90 | 703 |
| 22 |  |  | 0.98 / 0.96 / 0.96 / 0.95 / 0.95 | 690 |
| 23 |  |  | 0.98 / 0.97 / 0.96 / 0.95 / 0.95 | 656 |
| 24 |  |  | 0.98 / 0.97 / 0.97 / 0.96 / 0.95 | 662 |
| 25 |  |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.96 | 724 |
| 26 |  |  | 0.99 / 0.95 / 0.94 / 0.94 / 0.93 | 702 |
| 27 |  |  | 0.99 / 0.99 / 0.98 / 0.98 / 0.97 | 723 |
| 28 |  |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.97 | 718 |
| 29 |  |  | 0.98 / 0.96 / 0.95 / 0.95 / 0.94 | 705 |
| 30 | 0.99 / 0.52 | 1.23 / 0.98 | 0.99 / 0.98 / 0.98 / 0.97 / 0.97 | 701 |
| 31 |  |  | 0.99 / 0.98 / 0.98 / 0.98 / 0.97 | 688 |
| 32 |  |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.97 | 736 |
| 33 |  |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.96 | 676 |
| 34 |  |  | 0.99 / 0.97 / 0.97 / 0.96 / 0.96 | 703 |
| 35 |  |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.97 | 663 |
| 36 |  |  | 0.99 / 0.98 / 0.98 / 0.98 / 0.97 | 693 |
| 37 |  |  | 0.99 / 0.95 / 0.95 / 0.94 / 0.94 | 698 |
| 38 |  |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.97 | 674 |
| 39 |  |  | 0.99 / 0.98 / 0.98 / 0.97 / 0.97 | 699 |
| 40 | 0.98 / 0.63 | 1.04 / 0.97 | 0.99 / 0.97 / 0.97 / 0.97 / 0.96 | 687 |
| 41 |  |  | 0.98 / 0.96 / 0.96 / 0.95 / 0.95 | 752 |
| 42 |  |  | 0.97 / 0.94 / 0.93 / 0.93 / 0.92 | 716 |
| 43 |  |  | 0.94 / 0.80 / 0.78 / 0.77 / 0.76 | 709 |
| 44 | 0.96 / 0.69 | 0.97 / 0.88 | 0.96 / 0.89 / 0.89 / 0.88 / 0.87 | 751 |

The same as DeepSeek: on all of an expert's uses a rank-4 sketch leaves 0.52-0.84 (six layers), on the small shares it replaces
0.88-0.98 for the all-share fit; fitted on the small shares themselves, 0.90 pooled (rank 4), 0.94-0.98 in 30 of the 42 MoE
layers, better only in layers 19 (0.57), 8, 43, 12 (0.75-0.78), 7, 14 (0.82), 16, 44, 3 (0.86-0.89). int8 costs nothing measurable. The file:
45 x 288 records (the three dense layers zero), rank 8, 905 MB; read at rank 4, 480 MB of host memory. CPU, 20 min (the second
attempt: the first, capped at 16 GB, was killed by the container's OOM - the fitter now reserves a layer's rows at once).

### Agreement and speed (llm audit)

Held-out prompts: DeepSeek's (`prompts/eval.jsonl`, 8 x 160 tokens; with GLM's own stops 1,203 positions on the IQ2 file, 1,280
on REAP's) and, for the IQ2 card's close calls, eight more (`prompts/eval2.jsonl`: a story, Sudoku validation, hash tables, a
guitar plan, a JavaScript deep merge, Spanish, a cistern problem, the water cycle; 1,280 positions). The reference each set's
greedy run of each family's exact card as served (registry env, GPUs and context, its expert profile, the draft block and copy
drafts on), every other run teacher-forced on it; the noise floor the exact card with the other GPU order. tg is the audit's own
(the tokens forced: the same text for every setting). "leave out" = `NS_GLM_STANDIN=zero`, "stand-ins" = the small-share fit at
rank 4, at the share bar named. Stand-ins against leaving out are compared position by position (McNemar: the positions only
one of the two gets wrong, and the two-sided binomial p of that split) - the paired test is what separates two close settings,
not the per-run spread (~+-8 positions).

**The IQ2 card** (`glm-5.3-flash-uncensored`, `--gpu 0,1`, 64K):

| setting | set 1: agreement (tg) | set 2: agreement (tg) |
|---|---|---|
| exact (the reference) | (21.22) | (21.48) |
| **noise floor** (`--gpu 1,0`) | **97.42%** (21.84) | |
| leave out at 0.1 | 96.26% (26.22) | 96.41% (25.93) |
| stand-ins at 0.1 | 96.09% (25.69) | 95.78% (25.62) |
| leave out at 0.2 | 93.77% (27.70) | 93.52% (27.92) |
| stand-ins at 0.2 | 94.26% (27.48) | 94.84% (27.73) |
| ... sketches used only under left 0.9 | 94.10% (28.21) | |
| ... rank 8 | 93.77% (27.59) | |
| leave out at 0.4 | 92.60% (27.86) | |
| stand-ins at 0.4 | 93.10% (28.17) | |
| leave out at 1.01 (every host expert) | 90.77% (28.31) | 91.33% (28.33) |
| stand-ins at 1.01 | 92.10% (27.92) | 90.78% (28.18) |

Paired, stand-ins against leaving out (positions only leave-out gets wrong / only stand-ins get wrong, both sets where both ran):
0.1: 32 / 42 (p 0.30, leaving out ahead); **0.2: 53 / 30 (p 0.015, stand-ins ahead, +0.9 points)**; 0.4: 35 / 29 (p 0.53, set 1);
1.01: 78 / 69 (p 0.51). (DeepSeek's, for comparison: -fast against stand-ins under left 0.9, 17 / 16, p 1.0; small-share fit at
rank 4, 18 / 24, p 0.44; the all-share fit, 15 / 30, p 0.036: worse than the zero row.)

**REAP** (the reference the 64K card's exact run; the 1M card's exact run reads the same numbers, 100%):

| setting | agreement | tg | against that card's exact tg |
|---|---|---|---|
| **noise floor** (64K, `--gpu 0,1`) | **94.77%** | 21.81 | |
| 64K: exact | | 22.23 | |
| 64K: leave out at 0.1 | 95.08% | 23.52 | +5.8% |
| 64K: leave out at 0.2 | 93.36% | 23.71 | +6.7% |
| 1M: exact | 100.00% | 19.85 | |
| 1M: leave out at 0.1 | 94.61% | 21.40 | +7.8% |
| 1M: leave out at 0.2 | 91.72% | 23.98 | +20.8% |

Under the switch copy drafts are off (as on DeepSeek), and REAP's exact runs used them (531 drafts kept against 354 with the
switch): its gains above are net of that loss.

**The long generation** (the IQ2 card, test servers as below, the orchard story of the DeepSeek round, max 3,000 tokens; per 400
words the unique-word ratio and the share of 5-grams seen earlier):

| setting | tokens | words | unique-word ratio | 5-gram repeats | per 400 words: first / last / worst | tg (drafts kept) |
|---|---|---|---|---|---|---|
| exact | 2,892 (its own end) | 2,296 | 0.341 | 0.004 | 0.57/0.00, 0.55/0.00, 0.55/0.00 | 21.06 |
| leave out at 0.2 | 3,000 (the limit) | 2,328 | 0.347 | 0.002 | 0.59/0.00, 0.58/0.00, 0.53/0.00 | 26.96 (947 / 1,142) |
| stand-ins at 0.2 | 3,000 (the limit) | 2,419 | 0.334 | 0.001 | 0.56/0.00, 0.53/0.00, 0.53/0.00 | 26.49 (915 / 1,142) |

No collapse either way.

### Switched off: the cards as they were

`NS_GLM_STANDIN` unset runs none of it (the choice, the stand-ins' sum and the prefetch filter are behind it; the capture
behind `NS_GLM_STI_CAPTURE`). Checked against the baseline build (main d4ad251b's `dist/nextsycl-stibase` +
`silo-stibase/libnextsycl-glm5next.so`; no kernel changed), every GLM card's registered env and context, test servers
(`bench/abglm.sh`: `llm serve --gpu all --parallel 2`), greedy at effort low, the draft block and copy drafts on as served:

| card | tasks | texts | tg baseline / this build (doc5k, code, chat, edit900) |
|---|---|---|---|
| glm-5.3-flash-uncensored | doc5k, code, chat, edit900 | the baseline's bytes on all four | 18.03 / 18.16, 22.27 / 22.53, 21.73 / 22.36, 20.75 / 20.77 |
| glm-5.3-flash-uncensored-128k | the same | the baseline's bytes | 17.55 / 17.55, 22.21 / 22.22, 21.74 / 21.69, 20.65 / 20.64 |
| glm-5.3-flash-uncensored-256k | the same | the baseline's bytes | 16.76 / 16.14, 21.49 / 21.46, 21.30 / 21.24, 19.59 / 19.96 |
| glm-5.3-flash-reap50-iq3m | the same | the baseline's bytes | 21.22 / 21.36, 24.38 / 24.62, 21.72 / 21.94, 27.28 / 27.09 |
| glm-5.3-flash-reap50-iq3m-256k | the same | the baseline's bytes | 20.91 / 20.89, 24.06 / 24.05, 21.47 / 21.44, 26.16 / 26.15 |
| glm-5.3-flash-reap50-iq3m-512k | the same | the baseline's bytes | 19.79 / 19.75, 22.91 / 22.65, 20.65 / 20.62, 23.98 / 23.99 |
| glm-5.3-flash-reap50-iq3m-1m | the same | the baseline's bytes | 17.78 / 17.85, 20.40 / 20.59, 18.55 / 18.70, 19.97 / 20.04 |

(One server a card and build, baseline first: the first server of a round reads a little low. doc5k is the 14.6K-character
summary prompt, ~4.5K GLM tokens.) `nextsycl llm spec-check` (this build, the edit prompt, 40 tokens): the IQ2 card and the REAP
64K card each at 2-row passes (the draft block's verify width) 0 of 78 rows differ and at 8-row passes (copy drafts' widest)
0 of 264 (worst max|diff| / max|ref| 0.00e0 in all four).

### Verdict, what was dropped, what is left

**Stand-ins do not work on GLM by the round's test** (beat leaving out at equal tg, beyond the noise): of the four bars, one
(0.2) favours them (+0.9 points, paired p 0.015 over 2,483 positions, at -0.8% tg for their ~1.5 ms a token of host work), two
show nothing (0.4, every host expert) and one leans the other way (0.1); with four tries a single p of 0.015 is not a result
(0.06 corrected), and the sketch's own numbers say why: a rank-k sketch of a small-share use leaves 94-98% of it (in norm) in
30 of the 42 MoE layers, so it cannot give back what leaving the expert out loses. Hence no A/B and no card (step 4 was "if it
works").

**Leaving cold experts out is worth a look on its own** (made into the -fast cards below, not registered):
on the IQ2 64K card a bar of 0.1 gives tg 26.22 / 25.93 against the exact card's 21.22 / 21.48 (+21-24%) at 96.26% / 96.41%
agreement (the noise floor 97.42%), 0.2 gives +30% at 93.5-93.8%; the copies up of host-memory experts and the prefetch of guesses that would be left out are
what it saves. On REAP 64K the room is small (+6.7% at 0.2: few experts are off the cards, and the switch turns copy drafts off,
which REAP's exact run used: 531 drafts kept against 354); REAP 1M: +7.8% at 0.1 (94.61%, the floor 94.77%), +20.8% at 0.2 (91.72%).

Dropped:
- **REAP stand-ins**: no capture or fit for the REAP file. The IQ2 card has the most to win and the sketch does not beat the
  zero row there; REAP's experts are the same kind (the same model pruned), and its cards have fewer experts off the cards.
- **Anchors, vital experts, warm reads, the one-layer-late correction**: not in the GLM copy (DeepSeek measured none of them
  better; a host-slot expert is always one copy away, so "warm" has no meaning here).
- **The A/B and a card file**: only if it works.
- **The long story** was run anyway (above): no collapse with either.

Left:
- Copy drafts were off under the switch in these measurements; the -fast cards below turn them back on in `zero` mode.
- The prompt pass is untouched (it reads host-slot experts in place); the switch is decode only.
- Reproduce: `/var/mnt/4TBSSD/sti-work` on hardac1 (`glmgen.sh`, `glmaud.sh`, `glmaudtab.sh` with `REF=`, `fit-glm.sh`,
  `glmspec.sh`, `bench/abglm.sh`), outputs in `glm/` (`gen/`, `aud/`, `fit/`, `spec/`), the capture `glm/cap-unc/` (84 GB,
  deletable), the fit `st/glm-unc-low-r8.bin` (905 MB).

### -fast cards (2026-12-27): cold experts left out

At the user's word ("make a -fast for glm too, see if 256k context possible"): two card files, not registered,
`model-cards/llm/glm-5.3-flash-uncensored-fast.yml` (64K, B70 first as the base card is served) and
`glm-5.3-flash-uncensored-256k-fast.yml` (256K + a 32K chat), each the base card with `NS_GLM_STANDIN=zero` and
`NS_GLM_STANDIN_SKIP=0.1`. Copy drafts now stay on in `zero` mode (`sti.rs`, `engine.rs`'s echo rows: which experts a pass
leaves out already depends on its rows and the placement, as with the draft block's verify rows; a stand-in FILE still turns
them off). With the switch unset nothing changed: the one changed line is `sti.is_none()` -> `sti.is_none_or(no file)`, and
unset both read `true`.

**Agreement** (the two held-out sets, 2,483 positions; the references the 64K exact card's runs - the 256K card's exact
numbers are the same, only its placement differs; the floor 97.42% on set 1):

| setting | set 1 | set 2 | both | audit tg (set 1 / 2) |
|---|---|---|---|---|
| 64K, bar 0.1 | 96.26% | 96.41% | **96.34%** | 26.21 / 25.93 (exact 21.22 / 21.48) |
| 64K, bar 0.15 | 95.10% | 95.16% | 95.13% | 27.73 / 27.51 |
| 256K, bar 0.1 | 95.26% | 95.86% | **95.57%** | 26.17 / 26.01 |

(The audit sets take no copy step - set 1's exact run took none either - so these hold with copy drafts on or off.) Bar 0.15
is ~6% faster than 0.1 for 1.2 points: a trade, not clearly better; the cards ship 0.1.

**Speed** (test servers, each card's registered env and GPUs - the 64K card B70 first as served, the 256K card B65 first -
`--parallel 2`, greedy at effort low; two interleaved rounds, round 1 exact / fast without copy drafts (`NS_GLM_ECHO=0`) /
fast with them, then 256K the same, round 2 the reverse; tg round 1 / round 2, pp of the 5K-token document):

| task | 64K exact | 64K fast, no copies | **64K fast** | 256K exact | 256K fast, no copies | **256K fast** |
|---|---|---|---|---|---|---|
| doc5k | 18.12 / 18.19, pp 621 | 22.87 / 22.91, pp 632 | **22.39 / 22.34**, pp 626 | 16.59 / 16.70, pp 618 | 22.08 / 21.14, pp 633 | **21.28 / 21.75**, pp 624 |
| code | 21.66 / 21.75 | 27.64 / 27.74 | **26.74 / 27.97** | 21.64 / 21.74 | 26.67 / 26.66 | **28.04 / 27.05** |
| chat | 21.79 / 21.88 | 26.60 / 26.71 | **26.45 / 27.22** | 21.56 / 21.58 | 26.49 / 26.91 | **26.80 / 27.11** |
| edit900 | 20.80 / 20.91 | 22.89 / 22.97 | **26.76 / 26.74** | 20.00 / 19.91 | 22.43 / 22.51 | **25.90 / 25.15** |
| gain over exact (means) | | +26 / +28 / +22 / +10% | **+23 / +26 / +23 / +28%** | | +30 / +23 / +24 / +13% | **+29 / +27 / +25 / +28%** |

Copy drafts win the edit (+17% / +14% over the same cards without them) and are within ~3% either way on the rest, so the cards
keep them. Their cost: with copy drafts on, a fast card's greedy text is not the same from run to run (code, chat and the edit
differed between the rounds; without copies every text repeated byte for byte) - the copy planner decides by measured times,
and a copy step's rows change which experts a pass leaves out. The exact cards' texts repeated byte for byte between the rounds (copies change no token there).
`NS_GLM_ECHO=0` on a fast card buys repeatable text for the edit's 14-17%.


**256K: possible.** `llm generate` of the 256K cards with the server's reserve (`--ctx 294920` = 262,144 + 32,768 + the
pool rows), a 171,396-token prompt (six port notes, the GLM REAP notes in the middle) asking for one table's numbers and a
summary:

| card | pp | tg after it (256 out) | the answer | off-card uses a decode token | left out |
|---|---|---|---|---|---|
| exact 256K | 1,034.0 | 17.17 | "111 GB/s; 324 GB/s" and a right summary | 40.2 (12% of 336) | - |
| 256K-fast | 1,034.8 | 20.20 (+17.6%) | the same numbers, a right summary | 26.7 | 5,027 (19.6 a token) |

The prompt reads the same (prompt passes are exact and untouched). Through both runs MemAvailable stayed at 11-12 GiB at the
least (from 57 at idle), and the cards held 31,883 / 31,783 of 32,768 MiB (B70 / B65) from load to the end - 0.86 / 0.96 GiB
free, under the 1.5 GiB rule (the plan since: VRAM kept free, below): the engine fills VRAM with expert slots (what is free less 3 GiB, then the prompt arena's memory lent
to experts) and the 256K session's cache comes out of what is left; the exact 256K card does the same (the -fast setting moves
no memory). The 64K cards keep ~2.6 GiB free. Off the cards at 256K: 26.9 routed uses a token at short context (8.0%, against 20.9 /
6.2% at 64K; step 1, one token a pass), 40.2 a generated token after the long prompt (the draft block on: its verify rows bring
their own experts) - where the -fast card leaves 19.6 a token out and still fetches 26.7.

**The long story** (the orchard story, max 3,000 tokens, the fast cards with copies): 64K-fast 3,000 tokens (the limit),
2,334 words, unique-word ratio 0.356, 5-gram repeats 0.000 (per 400 words 0.57 / 0.61 / 0.55 worst), tg 24.93; 256K-fast
3,000, 2,393 words, 0.327, 0.003 (0.55 / 0.57 / 0.51), tg 24.95 - against the exact card's 2,296 words, 0.341, 0.004: clean.

**Switched off.** The change reads the same with the switch unset (above), so only the base IQ2 card was rerun against the
baseline build: doc5k, code, chat and edit900 the baseline's bytes, tg 18.18 / 21.73 / 21.87 / 20.88 against 18.18 / 21.73 /
21.86 / 20.87; `spec-check` 0 of 78 rows at 2-row passes and 0 of 264 at 8 (0.00e0).

**The cards registered in the build copy only** (`~/src/nextsycl-sti/registry.json`, entries made from the card files; the
production registry, cards and units untouched): a test server of each from its entry - the 64K card (B70 first) chat tg 26.20,
code 26.92; the 256K card (B65 first) chat 24.97, code 26.55; the load log names the switch (`NS_GLM_STANDIN=zero: decode leaves out a host-memory expert under 0.1
...`).

Reproduce: `/var/mnt/4TBSSD/sti-work` on hardac1 - `jobs-gf1.txt` (audits), `jobs-gf2.txt` (the long prompt,
`prompts/long200k.txt`, with `memlog.sh`'s memory and VRAM log in `glm/fast/`), `jobs-gf3.txt` / `jobs-gf4.txt` (the two A/B
rounds), `jobs-gf5.txt` (stories), `jobs-gf6.txt` / `jobs-gf7.txt` (switched off, the build-copy registry servers);
`glmgen.sh` takes `CTXO=` for the server's reserve, `bench/srv.sh` takes the registry's GPUs (`REGFILE=`, `GPUO=`).

## VRAM kept free (2026-12-27)

The user's rule: every GLM card keeps at least 1.5 GiB of VRAM free per card (the xe driver has no out-of-memory path;
past the card an allocation goes to the spill path, the box's known hang).

### Where the cards stood (production a3b2bf3e)

The store was sized as what is free at load less 0.6 GiB + 352 KiB a prompt-chunk token, the arenas and the sessions'
latent caches. It left out the sessions' states (each KDA layer's state, its snapshot for the draft block's verify rows,
copy drafts' wide rows: 0.17 GiB a session on a card; and the draft block's hidden rows, 96 MiB a session on the last
part), and 0.6 GiB was all it kept. A full chunk's pass takes 1.73 GiB on each card (measured swing) and gives it back
after, so every card dips at every prompt chunk. Test servers of each registered card (the build copy's registry = a copy
of production's, `--parallel 2`, the root sampler's `/run/gpustat.json` every 3 s; free = 32,768 MiB less used):

| card (GPU order as registered) | after load B70 / B65 | low B70 / B65 | MemAvailable low | the prompt |
|---|---|---|---|---|
| uncensored 64K (0,1) | 2.44 / 2.25 | **0.75 / 0.55** | 12.2 | 58K tokens |
| uncensored-fast 64K (0,1) | 2.44 / 2.28 | **0.75 / 0.55** | 12.2 | 58K |
| uncensored-128k (0,1) | 2.48 / 2.32 | **0.74 / 0.55** | 11.2 | 116K |
| uncensored-256k (B65 first) | 2.25 / 2.45 | **0.54 / 0.73** | **7.4** | 171K, stopped at ~110 s of 166 (MemAvailable, below) |
| uncensored-256k-fast (B65 first) | 2.25 / 2.45 | **0.55 / 0.75** | 11.3 | 58K |
| reap50-iq3m 64K (B65 first) | 2.21 / 2.18 | **0.48 / 0.67** | 34.9 | 58K |
| reap50-iq3m-256k | 2.21 / 2.40 | **0.48 / 0.67** | 33.4 | 58K |
| reap50-iq3m-512k | 2.21 / 2.39 | **0.82 / 1.00** | 32.7 | one 5.6K chunk |
| reap50-iq3m-1m | 2.29 / 2.44 | **0.82 / 1.00** | 28.6 | one 5.6K chunk |

Every card under 1.5 GiB at its low point (the 256K cards' `llm generate` of the 171K prompt in the -fast round: 0.86 /
0.96, the same plan). The low does not grow with the context: the caches are held from load, the pass is per chunk.

**Host memory, not this fix:** the exact 256K card through its server with the 171K prompt took MemAvailable to 7.4 GiB
on production's code (43 GiB of pinned experts - the server's mirror is what is available less 14 GiB - and the prompt
cache filling with the long prompt's checkpoints); this round's memory watch (8 GiB) stopped it. `llm generate` (no prompt
cache) kept 11 GiB. The 256K uncensored cards' server needs a host-memory look of its own.

### The plan (llm/glm5next/src/engine.rs: `VramPlan`, `pass_bytes`, `session_bytes`)

The store is what Level Zero reports free when it is sized, less:

- **a prompt pass** at a full chunk (`pass_bytes`: the stream ring's three buffers of 4 streams x 4,096 and the six work
  buffers - 1.69 GiB at 6,144 rows; the measured swing 1.73),
- **the arenas** (the big one, lent to the store between prompt chunks, and the small one; as before),
- **the sessions** (`session_bytes`, as `Glm::session` allocates: per token each MLA layer's latent row and pooled keys,
  and whatever the context each KDA layer's state, conv windows, snapshots and copy drafts' rows, the draft block's
  hidden rows - for at least two sessions, as many as a server runs by default; the server gives its sessions' tokens
  as one sum),
- **the runtime** (`RUNTIME_SLACK`, 384 MiB: what the runtime takes after sizing that the plan does not name - kernel
  images, GEMM scratch; measured 0.07-0.19 GiB),
- **NS_GLM_FREE_GIB** (default 1.5) kept free at that peak.

The load logs the plan a GPU (`... GiB of VRAM free for the experts' plan: a prompt pass 1.69, the arenas 4.24, the sessions
0.75, the runtime 0.38, 1.50 kept free (NS_GLM_FREE_GIB) - the experts 18.94`). `NS_GLM_VRAM_TRACE=1` prints Level Zero's
free VRAM once each prompt pass's buffers are taken (the plan's peak). Unit tests: the store leaves the plan and the margin
free, a pass's bytes, a session's bytes on GLM-5.3's geometry.

### Proof

The new build's test servers (the same registry; the low points as the root sampler saw them and as the engine itself
reported them - Level Zero's free VRAM, which reads ~0.15 GiB under the sampler's), with the base build's experts in VRAM
beside:

| card, chunk | experts in VRAM B70 / B65 (base) | on the file | low B70 / B65 (sampler) | engine's low | MemAvailable low |
|---|---|---|---|---|---|
| uncensored 64K, 6,144 | 2,873 / 2,693 (3,059 / 2,908) | 289 | **1.96 / 1.96** | 1.81 | 9.8 |
| uncensored-fast 64K, 6,144 | 2,873 / 2,693 | 293 | **1.96 / 1.96** | 1.81 | 9.9 |
| uncensored 64K, 5,120 | 3,018 / 2,843 | 0 | **1.96 / 1.96** | 1.81 | 9.7 |
| uncensored 64K, 4,096 | 3,163 / 2,993 | 0 | **1.96 / 1.96** | 1.81 | 11.7 |
| uncensored-fast 64K, 5,120 | 3,018 / 2,843 | 0 | **1.99 / 1.99** | 1.84 | 11.3 |
| uncensored-256k, 5,120 | 2,734 / 2,940 (2,799 / 2,981) | 179 (71-79) | **1.96 / 1.96** | 1.81 | 9.8 |
| uncensored-256k-fast, 5,120 | 2,734 / 2,940 | 181 | **1.96 / 1.96** | 1.81 | 9.7 |
| uncensored-256k-fast, 5,120, `llm generate` of the 171K prompt | 2,734 / 2,940 | 0 (generate's pool is larger) | **2.27 / 2.19** | 2.11 / 2.04 | 10.9 |
| REAP-50 64K, 6,144 | 1,934 / 1,722 (2,074 / 1,844) | 0 | **1.84 / 1.84** | 1.69 | 30.5 |
| REAP-50 64K, 4,096 | 2,130 / 1,912 | 0 | **1.84 / 1.84** | 1.69 | 34.5 |
| REAP-50 1M + 32K, 6,144 | 1,520 / 1,427 (1,661 / 1,549) | 0 | **1.90 / 1.90** | 1.75 | 24.5 |

The 171K prompt on the 256K-fast card through the plan: read at pp 996 (the -fast round's 1,035 at 6,144 rows), then tg
19.85 (20.20), the answer right (the table's 111 / 324 GB/s and the summary). The engine's low sits at the margin plus
what the runtime slack did not need (0.31 GiB on the uncensored file, 0.19 on REAP-50) on every card and chunk, from the
first pass on - the plan holds whatever the context. Not run on the new build (the budget): the 128K card, REAP-50 256K
and 512K - the same plan, their sessions computed like the others'.

### What it costs

Placement does not change the arithmetic: every exact text byte for byte the base build's (uncensored 64K at 6,144 /
5,120 / 4,096 rows a chunk on code, chat, edit900 and the 5.6K prompt, doc5k at 6,144 and 5,120; REAP-50 64K at 6,144
on all five; uncensored-256k at 5,120 on all five; the 58K prompt at 6,144). A smaller chunk splits a longer prompt
differently - doc5k at 4,096 rows (two chunks) and the 58K prompt at 5,120 are other, equally exact, texts.

But fewer experts fit on the cards (~190 / ~215 slots a card on the uncensored 64K card), and the uncensored IQ2 file's
experts fill VRAM and the pinned pool to the brim already (the pool is the server's: what is available less 14 GiB): the
experts pushed off the cards land **on the file**, which every prompt chunk reads. Server, greedy, effort low (tg; pp of
the 5K document / the 5.6K prompt / the 58K prompt):

| uncensored 64K | file-only experts | doc5k | code | chat | edit900 | pp 5K / 5.6K / 58K |
|---|---|---|---|---|---|---|
| base (production) | 0 | 17.97 | 21.63 | 21.77 | 20.78 | 620 / 407 / 888 |
| plan, chunk 6,144 | 289 | 14.26 (-21%) | 20.29 (-6%) | 20.80 (-4%) | 18.42 (-11%) | **343 / 129 / 315** |
| plan, chunk 5,120 | 0 | 17.28 (-4%) | 20.95 (-3%) | 21.22 (-3%) | 19.50 (-6%) | 619 / 408 / 929 |
| plan, chunk 4,096 | 0 | 17.30 (-4%) | 21.31 (-1%) | 21.47 (-1%) | 19.94 (-4%) | 590 / 398 / 870 |

| REAP-50 IQ3_M 64K (pool has room) | file-only | doc5k | code | chat | edit900 | pp 5K / 5.6K / 58K |
|---|---|---|---|---|---|---|
| base | 0 | 21.17 | 24.46 | 21.69 | 27.22 | 728 / 384 / 1,054 |
| plan, chunk 6,144 | 0 | 20.09 (-5%) | 23.23 (-5%) | 20.76 (-4%) | 24.74 (-9%) | 723 / 383 / 1,205 |
| plan, chunk 4,096 | 0 | 21.03 (-1%) | 23.82 (-3%) | 21.18 (-2%) | 26.03 (-4%) | 758 / 394 / 1,146 |

| uncensored 256K (B65 first) | file-only | doc5k | code | chat | edit900 | pp 5K / 5.6K |
|---|---|---|---|---|---|---|
| base | 71-79 | 16.57 | 21.66 | 21.55 | 20.02 | 614 / 358 |
| plan, chunk 5,120 | 179 | 14.87 (-10%) | 20.59 (-5%) | 20.66 (-4%) | 18.49 (-8%) | 486 / 268 |

| the -fast cards (base: the -fast round's two rounds) | doc5k | code | chat | edit900 | pp 5K |
|---|---|---|---|---|---|
| 64K-fast base | 22.37 | 27.35 | 26.84 | 26.75 | 632 |
| 64K-fast, plan, chunk 6,144 (293 on the file) | 19.13 | 24.38 | 25.28 | 23.93 | 362 |
| 64K-fast, plan, chunk 5,120 | 20.89 (-7%) | 26.89 (-2%) | 26.05 (-3%) | 25.42 (-5%) | 628 |
| 256K-fast base | 21.52 | 27.55 | 26.95 | 25.52 | 628 |
| 256K-fast, plan, chunk 5,120 (181 on the file) | 18.92 (-12%) | 25.73 (-7%) | 27.00 (0%) | 23.81 (-7%) | 393 |

The plan as it stands is not for the uncensored cards: at 6,144 rows a chunk their prompts read at half the speed. A
smaller chunk takes its share of the margin out of the pass and the arena instead of the experts (each 1,024 rows of chunk
~0.9 GiB a card): at 5,120 the 64K cards keep every expert off the file and their pp, tg 1-7% under the base; the 256K
cards' pool was short before (71-79 on the file) and stays shorter at 5,120. What decode loses everywhere is the margin's
and the pass's memory, free between prompt chunks: the next step is to lend the pass's buffers (1.4-1.7 GiB a card) to the
store between chunks as the big arena already is - decode would get ~210-250 slots a card back (more than the base had),
the margin staying free.

**The 256K-fast card's agreement** (`llm audit`, the two held-out sets against the exact references, the plan at 5,120
rows): 96.34% / 95.23% (both 95.77%) against the -fast round's 95.26% / 95.86% (95.57%), with 29,994 / 30,957 experts left
out against 27,593 before - fewer experts on the cards leave more out, the agreement within the sets' noise; audit tg 25.75
/ 25.61 against 26.17 / 26.01.

### Where it stands

The plan holds: every card measured kept 1.69-1.84 GiB free by the engine's count (1.84-1.99 by the root sampler's) at its
low point, through a 58K prompt on the 64K / 256K cards and the 171K one on the 256K card, at every chunk size, and the
exact texts do not move with the placement. Not deployed, and the cards' numbers not changed: as it stands it slows the
uncensored cards (above). The choices:

- **the uncensored IQ2 cards with `NS_PREFILL_CHUNK=5120`** in their env (the 64K cards measured: pp kept, tg 1-7% under;
  the 256K cards still lose ~100 experts to the file - 4,096 not measured there);
- **an engine default of 4,096 rows a chunk** (both files measured at 64K: tg 1-4% under, pp within ~5%; prompts past 4K
  read in other chunks - other, equally exact, texts);
- **lending the pass's buffers to the store between prompt chunks** (not built): decode gets its experts back and more
  (~210-250 slots a card); with a smaller chunk for the uncensored cards' prompt time, the margin would cost little.

Reproduce: `/var/mnt/4TBSSD/sti-work` on hardac1 - `bench/vsrv.sh` (a test server with `bench/vramlog.py` beside it;
`bench/vsum.py`, `bench/vplan.py` read the runs), the base build `dist/nextsycl-base3` + `silo-base3` in the build copy,
jobs `jobs-gv*.txt` / `jobs-gx*.txt` (base), `jobs-gy1.txt`, `jobs-gz*.txt` (the plan), prompts `prompts/long58k.txt`,
`long118k.txt`, `one6k.txt`, `long200k.txt`, the low points in `glm/vram/`.

### Round 2 (2026-12-28): 4,096-row chunks, the pass's buffers lent

The user's pick of the choices above. Two changes, both in llm/glm5next/src/engine.rs:

- **The prompt chunk's default is 4,096 rows** (`prefill_chunk`; `NS_PREFILL_CHUNK` still overrides - no GLM card,
  registry entry or box setting sets it). The pass shrinks to 1.13 GiB and the big arena to 2.58 GiB, so at the
  prompt's peak the margin comes out of them instead of the experts.
- **The pass's buffers are lent to the store with the big arena.** The big arena's allocation now carries a full
  chunk's pass behind it (`Part::tail`; `pass_layout`, each buffer 256-byte aligned); a prompt pass takes its stream
  ring, its work buffers and the stream handed in (the embedding's streams on the first part, the other part's on the
  second) as views of that tail (`Part::pass_bufs`) instead of allocating them. Between prompt chunks the whole of it
  - arena and tail - holds experts (`lend` slots); `arena_for` takes them back before a big pass exactly as it did the
  arena's: each lent expert copied down to a free host slot, every copy awaited and the queue synced, then the views
  - nothing is allocated past the plan, and nothing goes to the driver's spill path. A pass small enough for the small
  arena while the big one is lent (up to 496 rows at 4,096) allocates its own buffers: the plan holds those beside
  decode (`small`, 0.14 GiB).

**Speed against base3** (production's build, a3b2bf3e, 6,144 rows a chunk, no margin), test servers as production runs
them (the prompt cache with its disk tier), interleaved card by card, greedy at effort low; tg, then pp of the 5K
document / the 58K prompt:

| card | build | doc5k | code | chat | edit900 | 58K tg | pp 5K / 58K |
|---|---|---|---|---|---|---|---|
| uncensored 64K | base3 | 18.05 | 21.75 | 21.87 | 20.88 | 17.71 | 619 / 887 |
| | **new** | 18.05 (0%) | 22.21 (+2%) | 22.34 (+2%) | 21.32 (+2%) | 17.91 (+1%) | 599 (-3%) / 813 (**-8%**) |
| | base3 at 4,096 rows | 18.31 | | | | 18.59 | 593 / 810 |
| REAP-50 64K | base3 | 21.22 | 24.35 | 21.76 | 27.26 | 20.27 | 724 / 1,051 |
| | **new** | 21.71 (+2%) | 24.70 (+1%) | 21.81 (0%) | 27.74 (+2%) | 20.16 (-1%) | 750 (+4%) / 1,008 (-4%) |
| | base3 at 4,096 rows | 22.13 | | | | 21.06 | 760 / 1,009 |
| uncensored 256K | base3 | 16.30 | 21.46 | 21.30 | 19.86 | 16.87 | 614 / 957 |
| | **new** | 18.13 (+11%) | 22.02 (+3%) | 21.64 (+2%) | 20.43 (+3%) | 17.35 (+3%) | 612 (0%) / 906 (-5%) |
| | base3 at 4,096 rows | 18.38 | | | | 18.15 | 615 / 905 |
| uncensored 256K-fast | base3 | 20.52 | 27.74 | 26.57 | 25.74 | 18.76 | 490 / 950 |
| | **new** | 21.84 (+6%) | 27.29 (-2%) | 26.83 (+1%) | 26.85 (+4%) | 21.03 (+12%) | 631 (+29%) / 917 (-3%) |

tg is at or above base3 everywhere but one -2% (the -fast card's code, whose copy drafts move run to run). pp is the
chunk's: base3 itself at 4,096 rows reads the 58K prompt at the same speed as the new build (810 / 1,009 / 905 against
813 / 1,008 / 906) - 4,096-row chunks read each expert for fewer tokens, -8% on the uncensored 64K card's long prompt,
-4 / -5% on the others, the 5K prompt within 4% (the 256K cards gain: base3 had 71-79 experts on the file there, the new
build none). A 5,120-row chunk on the uncensored 64K card does not pay with the margin: its bigger arena and pass push 81 experts to the file (pp 556 / 819, tg 2-10% under 4,096's).

**Exact text:** code, chat and edit900 byte for byte base3's on the uncensored 64K, REAP-50 64K and uncensored-256k cards;
doc5k and the 58K prompt byte for byte base3's run at 4,096 rows a chunk (and not base3's at 6,144: the chunks split the
prompt elsewhere).

**The margin** (the root sampler's low B70 / B65; the engine's own low by `NS_GLM_VRAM_TRACE`; MemAvailable's low):

| card | experts in VRAM at the prompt B70 / B65 (on the file) | the prompt | low B70 / B65 (sampler) | engine's low | MemAvailable low |
|---|---|---|---|---|---|
| uncensored 64K | 3,143 / 2,972 (0) | 58K | **2.03 / 2.09** | 1.93 | 12.0 |
| uncensored-fast 64K | 3,143 / 2,972 (0) | 58K | **2.03 / 2.03** | 1.93 | 12.1 |
| uncensored-128k | 3,127 / 2,950 (0) | 116K | **2.05 / 2.05** | 1.96 | 12.4 |
| uncensored-256k | 2,863 / 3,065 (0; base3 71-79) | 171K | **2.03 / 2.02** | 1.93 | 8.5 |
| uncensored-256k-fast | 2,863 / 3,065 (0) | 171K | **2.03 / 2.02** | 1.93 | 8.6 |
| REAP-50 64K | 2,116 / 1,899 (0) | 58K | **1.92 / 1.91** | 1.82 | 34.4 |
| REAP-50 256K | 2,045 / 1,848 (0) | 58K | **1.97 / 1.96** | 1.88 | 34.7 |
| REAP-50 512K | 1,931 / 1,766 (0) | 58K | **2.03 / 2.03** | 1.88 | 32.8 |
| REAP-50 1M | 1,703 / 1,604 (0) | 171K | **2.00 / 2.00** | 1.91 | 26.2 |

Every card at 1.91 GiB free or more at its peak by the sampler, 1.82 or more by the engine's own count, from the first
pass to the 171K prompt's last; between prompt chunks, with the lent region full of experts, ~2.1 GiB (the margin, the
small pass's room and what the runtime slack did not need). Decode's experts on the cards (prompt-time slots + the lent
ones): the uncensored 64K card's B70 3,143 + 563 = 3,706 against base3's 3,059 + 587 = 3,646 - the margin no longer
comes out of decode. The 171K prompt on the 256K card through the server: pp 912, then tg 18.41.

**Agreement of the -fast cards** (`llm audit`, the two held-out sets against the exact references):

| card | set 1 | set 2 | both | before | experts left out (before) | audit tg (before) |
|---|---|---|---|---|---|---|
| 64K-fast | 95.18% | 95.78% | **95.49%** | 96.34% (the -fast round) | 25,567 / 26,507 (24,989 / 26,129) | 24.90 / 24.73 (26.21 / 25.93) |
| 256K-fast | 96.26% | 95.70% | **95.97%** | 95.57% (the -fast round), 95.77% (round 1) | 27,145 / 27,896 (27,593 / 28,815) | 25.05 / 24.90 (26.17 / 26.01) |

The noise floor stays 97.42%; the sets move ~0.5-1 point with the placement. The -fast cards' numbers are updated: the
64K card tg 21.3 / 25.4 / 25.2 / 26.8 (was 22.4 / 27.4 / 26.8 / 26.8) at 95.5%, the 256K card 21.8 / 27.3 / 26.8 / 26.9
(was 21.5 / 27.6 / 27.0 / 25.5) at 96.0%. The exact card gained what the 64K-fast card lost: more experts on the cards
leave less for leaving out to win (+13-26% over the exact card now, +23-28% before).

### Host memory on the 256K uncensored cards (2026-12-28)

Production's build took MemAvailable to 7.4 GiB reading the 171K prompt through the 256K uncensored card's server.
Measured through the same path (the test server on the copy's registry, the prompt cache on with its disk tier as
production runs it; the box's /proc/meminfo and the server process's /proc/PID/status every 3 s; the four short tasks,
the 58K prompt, then the 171K one - the cache full when the long prompt comes):

- **the pinned experts**: the server's pool, what was available at start less 14 GiB (10 + the prompt cache's 4) -
  ~43 GiB, all of it on the uncensored file (its experts fill VRAM and the pool). They are the driver's, not in the
  process's RSS; MemAvailable after the load: 14.1-14.4 GiB.
- **the prompt cache**: ~0.45 GiB a short request (three checkpoints of 146 MiB of KDA states each and their latents),
  0.6 GiB each of the 58K prompt's, 1.5 GiB each of the 171K prompt's - up to its 4 GiB budget, **and a checkpoint on top
  of it**: `put` made room only once the new checkpoint existed (1.5 GB at 171K, 2.1 at 256K).
- **the prompt read's host buffers**: the pipeline's handoff of a chunk's streams (up to three of 256 MiB at 4,096 rows)
  and the streams' first copy (the embedding's rows expanded four times on the host and written back: 320 MiB).
- **the page cache** of the disk tier's writes and the model file: it gives way (Cached 10.5 -> 1.8 GB at the low).
- **the server itself**: 0.5 GiB.

What changed:

- **the checkpoint in flight counts in the cache's budget** (shared code: llm/contract's `Engine::checkpoint_bytes`, an
  engine's exact size of the checkpoint `save` would take, default None; glue/serve's `PromptCache::make_room`, called
  before `save`; glm5next gives the size from the session's buffers - `save`'s lengths, a debug assertion holding them
  equal). The other engines give none and run as before.
- **the streams start on the card**: four strided copies of the embedding into the stream buffer (`copy_2d`) instead of
  the host round trip - the same bytes.
- **the second stage drops its host copy of a chunk** once the copy to the card is done, not after its whole pass.
- **freed checkpoint memory goes back to the system** before the next checkpoint is taken (`save` calls glibc's
  `malloc_trim(0)`): the KDA states' 4 MiB buffers sit under the allocator's mmap threshold, so the ones of the
  checkpoints the cache had just dropped stayed in its arenas - ~1.3-1.5 GiB of the server's RSS at the long prompt's
  end.

The 256K uncensored card, the 171K prompt through the server, the cache on:

| build | MemAvailable low | the server's RssAnon at the low |
|---|---|---|
| production (base3, 6,144-row chunks) | **7.4** (stopped by this round's 8 GiB watch) | - |
| 4,096 rows + lending, the cache as before | 8.1 | - |
| + the checkpoint in the budget | 8.5 / 8.6 (256K / 256K-fast) | 5.85 / 5.80 GiB |
| + the streams on the card | 8.7 / 8.0 | 5.59 / 5.86 GiB |
| + the second stage's host copy of a chunk dropped once it is on the card | 8.8 / 8.5 | 5.57 / 5.85 GiB |
| + the freed checkpoints' memory back to the system before the next (`malloc_trim`) | **9.7** (256K-fast; the exact card not run again) | 4.37 GiB |

MemAvailable 9.7 GiB at the low - 1.7 GiB above the 8 GiB rule - with the prompt cache on and its disk tier writing,
on the card that had the lowest low (8.0 before the trim; the run-to-run spread is ~0.5 GiB with what else the box runs).
Nothing came out of the pinned pool: no expert went to the file, pp and tg as in the speed table (the 256K-fast card's
171K prompt read at 914, then tg 20.5). At the low the server holds the cache (at most its 4 GiB, the checkpoint in
flight included), its own 0.5 GiB and the prompt read's handoff buffers. The 64K / 128K cards: MemAvailable 12.0-12.4
GiB at their low (their pools have room).
