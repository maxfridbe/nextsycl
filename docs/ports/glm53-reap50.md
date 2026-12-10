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

The B65's KDA input products are 317 us a layer for 48 MB: bandwidth, not launch cost (a launch is ~10 us). The host
chooses a layer's experts in 0.08 ms a token (`ROUTE_HOST_NS` 0.01 s for 128 tokens); the "router wait" (6.2 s for 128
tokens) is the GPU still finishing the layer, not idle time. **Step 4 (router on the card): dropped**, the gap it could
save is under 0.1 ms a token, far from the plan's 1.5 ms bar.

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

Steps 1 and 2 together: about +1.5% (tg 20.8 -> 21.05), a third of the plan's ~2.5-3 ms: the launches are cheaper than
estimated and the products are bandwidth-bound. Step 3's fusion is exact but not a win (its work-group tile of 32 rows
loses the persistent kernel's table reuse); kept as a switch. The plan's ~21 target is met only at its low end.
Step 5 (ping-pong KDA banks, ~0.2-0.3 ms and only on a rejected draft) was not started.
