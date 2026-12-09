# MoE decode speed playbook (from nextcuda, 2026-12-09)

Sent by deepthought, the nextcuda session, at the user's request. It is reference material: apply what fits the SYCL engines.
Measured on nextcuda (Rust + CUDA, RTX A5000 Laptop 16 GB, Qwen4-35B-A3B "ATX" 3.5 bpw: 40 layers = 30 DeltaNet + 10
sparse attention, 256 experts / 8 active + a shared expert, hyper-connections, an MTP draft layer), mostly ported from
llamAmpere (a llama.cpp fork tuned for Ampere). Decode went from 56 tg to ~92 tg without speculation and ~140-150 with MTP.
Items are ordered by measured impact on that model.

## Before you start: measure the right things
1. Host time per pass vs GPU time per pass. If host time is longer, it is launch/host overhead (items 5, 7, 9); if GPU time is longer, it is kernel time (items 2, 3, 4, 8).
2. Per-part GPU time with events at part boundaries (embed, attention, DeltaNet/SSM, router, shared expert, routed experts, head), recorded inside the graph. Use one label per call site: a shared helper booking time under its caller's label hid a whole layer's time.
3. Event timing inflates small kernels by a few us per event. Confirm every win end to end (tg).
4. For speculation, split the gap into acceptance and cost: per request, tokens, accepted drafts, steps (= tokens - accepted), ms/step and rows/step.
5. Compare warm against warm, on byte-identical prompts.
6. Microbenchmark kernels against the shipped library at 1/2/4/8 rows.
7. Check correctness of every kernel change: identical greedy text where the sum order is unchanged, else a reference kernel compared numerically (rel RMS < 1e-2 int8, < 1e-4 float).

## 1. MTP speculative decoding: +50% (92 -> ~140)
This only pays after item 2: a verify pass of k+1 rows must cost close to one row (before: t=1/2/3/4 passes took 12.4/18.1/25.1/25.8 ms, so only 1 draft paid).
- PIPESTOP: stop drafting once the drafter's top-1 prob q < 0.88 or prod(0.25 + 0.75 q) < 0.70; keep at least one draft. +5%. The argmax kernel returns the argmax's softmax prob too.
- Adaptive draft depth (floor 3, ceiling 4). Climb after N consecutive full accepts, where N = 2/4/6/5/4/3/2 for depth 1..7; drop after max(5 x depth, 20) rejected drafts. +1.5-2.5%.
- Draft head over a frequent-token shortlist: 65,536 of 248,320 rows (low BPE ids are frequent), quantized Q4_0. +3.7%, acceptance unchanged.
- Each draft step as one replayed graph, with the position kept in device memory: draft call -10%.
- The draft layer's own matrices on the fast kernels.
- Copy-first (take verify tokens from an earlier repeat of the context): helps code edits and quoting only.

## 2. Make a 2-8 row verify pass cost about one row: +11-20% with speculation
- Tensor-core matvecs with token rows as the MMA N columns: 1-8 rows in about the same time as 1.
- Fused multi-row paths extended from 1 to 8 rows (DeltaNet qkv+z and beta+alpha, shared-expert gate+up, HC mix).
- Un-interleave fused outputs in one kernel instead of strided copies.
- Expert down-projection without split-K at verify widths: each warp owns a 16-row slab across all K, with a 2-stage async ring. -8.5% routed time at ~2.6 rows; keep split-K at 1 row.
- Check: time a pass at t = 1, 2, 4, 8. If t=4 is well over 1.3x t=1, find the part that scales.

## 3. Decode matvecs on int8 tensor cores, activations in fragment byte order: +8-13% each
Decode 16-row weight slabs straight into MMA A fragments, with activations written in B-fragment byte order. The gains came in dense attention / shared expert / head, DeltaNet projections, and routed experts (gate+up+SwiGLU fused, up to 8 routes of an expert per block). Intel Xe equivalent: DPAS / joint_matrix int8.

## 4. Flash-decoding split for attention: +39% at 10K
With few KV heads, a (rows x heads) grid uses only a few compute units. Split the keys 32 ways and combine the parts.

## 5. Replay one graph unchanged instead of capturing it again: +6%
Keep per-pass values (position, conditionals) in device memory; size grids for a context bucket. Bound the graph cache (an unbounded one OOM'd a server); update in place on a bucket change.

## 6. Keep every fast path's format check in sync with the weight formats: +7.6%
A new quant format silently fell back to the unfused path. Log which path each layer takes at load.

## 7. Greedy argmax on the GPU: +7%
Read back 4 bytes per row, not the logits. Two-stage argmax.

## 8. Second stream inside the graph: +3-4%
Run the shared expert beside the routed experts (fork and join by event).

## 9. Keep expert-cache upkeep off the critical path: +4%
Return early when nothing is hot, and partial-sort only the slots being swapped. Better still: keep every expert resident.

## 10. Radix select for sparse-attention top-k: +3.5% at 2.8K

## Tried and not worth it
One attention kernel over the union of keys for all verify rows (2x slower); folding the HC RMSNorm into the next matvec; 64/128 attention splits; bigger context buckets; split-K matvec at 1 row.

## Not done yet in nextcuda
Recurrent-state rollback through a ring of per-row states instead of copying back (~0.15-0.25 ms/step); a 4-bit KV cache for sparse attention; routed experts at ~280 of 448 GB/s.
