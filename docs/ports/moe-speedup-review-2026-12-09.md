# Where our ported LLMs could decode faster (review, 2026-12-09)

Read-only review of 13 LLM engines against nextcuda's playbook (docs/ports/moe-decode-playbook-nextcuda.md); nothing was built or measured. Numbers come from each port doc. "Exact" means the change keeps every row's sum order, so greedy text and the MTP checks stay identical.
Qwen4-35B-A3B has its own section at the end of docs/ports/qwen4-35b-a3b.md.

> **Corrected 2026-12-09 (opus re-check; claims spot-checked against the code).** The first pass below overrated two things.
> - **Weights-once multi-row expert kernels.** Verify growth comes from MORE DISTINCT experts per pass, not repeated reads: duplicate (row, expert) pairs at 2 rows are 13-21% (inkling2 12.6 of 16, ling3 910 of 2x573, ds2 831 of 956). inkling2 ships these kernels and its doc says they are "little faster in practice". Ceiling: ~13-21% of verify routed-expert time.
> - **Launch-gap estimates from per-operation-synced profiles** (ricursive sums 112 ms against a 96 ms wall; nemotronh NS_NH_PROFILE syncs every op).
> It also missed per-layer host-sync bubbles. See "Corrected ranking" at the end, which replaces the table below.

## Shared findings
- **Routed experts are read once per (row, expert), not once per expert across verify rows,** in qwen4, minimaxm3, deepseek41, deepseek4, deepseek2 and nemotronh. glm5next uses the shared grouped kernels; the cost grows with the experts the rows pick. This is why extra drafts or DSpark lose in several engines. **inkling2 already has it** (mv.cpp:607/657/743 `moe_union` / `moe_gu_union` / `moe_down_union`, up to 4 rows, bit-exact): use it as the template. Count how many experts the rows share first (inkling2's NS_INK2_UNION does this). Measured: 2 rows touch 1.59x the experts in ling3, 1.74x in ds2 (478 -> 831).
- **Draft policy** is a fixed depth everywhere. No engine uses the product-of-probabilities stop (PIPESTOP) or adaptive depth: qwen4 (gate exists, off), qwen4exp (p >= 0.5, depth 4), nemotronh (2, 3-4 never swept), minimaxm3 (1), glm5next (1-2), museglimmer (always 15). This is host-side and exact.
- **Graphs and launch counts:** most engines have no graphs. That matters where launches are measured to be large: ricursive (~640 kernels, 13 ms of 96), deepseek41 (~6 ms gaps of 50.6), museglimmer's draft pass (12.5 ms against a ~4 ms bound), minimaxm3 attention (~30 launches a layer).
- **Argmax on the card** is missing in minimaxm3, mistrallarge4, ling3, deepseek41/4/2, glm5next, nemotronh verify and ricursive. It is low impact but free and exact; keep the first-index tie rule.
- **No engine logs at load which fast path each layer takes** (a new quant silently falls back).

## Ranked opportunities
| # | Engine | Change | Impact | Exact |
|---|---|---|---|---|
| 1 | nemotronh | Expert up/down decode kernel runs at ~150 GB/s, a third of the dense ones (cause unsolved). Profile, then silo kernel ideas (tricks.md:443-445) | high (tg 46) | yes |
| 2 | mistrallarge4 | Expert reads are 76% of the pass and barely overlap GPU work (0.6 s + 0.23 s ~ 0.83 s). Try a confidence-gated read-ahead of K=1-2 (K=4/8 measured worse), and find why the drive gives ~3.3 GB/s against ~6 | high (tg 1.4) | yes |
| 3 | minimaxm3, qwen4, deepseek4, nemotronh | Weights-once multi-row expert kernels (from inkling2), then 2-3 drafts with PIPESTOP. MiniMax already accepts 93-97% of drafts, and its verify rows cost ~0.7 of a pass | medium-high | yes |
| 4 | ricursive (dense) | Exact fusions: gate|quant, swiglu|quant, vres|quant, qk-norm|rope|store (2-3 ms). Then graphs per card; measure host vs device time first | medium-high (up to ~10 of 96 ms) | yes |
| 5 | glm5next | Routed experts read at 165 GB/s (20 of 52 ms). Fuse the 6 KDA input launches (~3 ms), router top-k on the card (42 round trips a token), ring rollback | medium-high | yes |
| 6 | deepseek4 | 4.7 ms of a ~41 ms token waits for pinned->VRAM swaps. More VRAM slots on the B70 (reserve, draft towers ~3 GB) | ~10% | yes |
| 7 | deepseek41 | Graph-record or fuse the attention half (~6 ms launch gaps of 50.6 ms) | ~10% warm | yes |
| 8 | inkling2 | Time a pass by part at t=1/2/4/8: ~5 ms of the 4-row cost is outside expert growth. Then int8 DPAS for multi-row products; integer sums are order-independent | medium-high (drafted code 93-112 tg) | yes, if the scale order is kept |
| 9 | qwen4exp, qwen4, nemotronh | PIPESTOP plus adaptive depth; nemotronh draft sweep 3-4 with a shortlist head and no host read between drafts | medium | yes |
| 10 | museglimmer (dense) | Graph or fuse the draft pass (~75 launches + a blocking readback); cut verify rows using drafter confidence | medium | yes |
| 11 | deepseek2 | Port the opt-in cold skip from ds41 (ds41: tg 12.5 -> 18, +1.8% perplexity) | high, tg ~8 -> 11+ | **no** (opt-in) |
| 12 | ling3 | Why a B65 projection launch that is faster alone is slower in the decode stream (~3 ms of 66). The card is still not registered: user decision | low-medium | yes |

## Already measured and rejected (do not redo)
- **qwen4:** see its doc.
- **minimaxm3:** CPU AVX-512 experts (no gain; the code is still in the engine behind NS_MM31_CPU_EXPERTS), a bigger cache, read-ahead variants, warming from the prompt, the q5_K drafter, GPU clocks.
- **mistrallarge4:** read-ahead K=4/8, renormalising after a cold skip, DSpark.
- **ling3:** qwen35 products in its silo, a silo KDA projection, read-ahead K=4/12, MTP/DSpark as built.
- **deepseek41:** O_DIRECT, an LRU host tier, more pinned memory/readers, warming from the prompt, q80r, GRF=1, DSpark.
- **deepseek4:** expert layer split, more prefetch, 2 drafts, DSpark, GPU routing.
- **deepseek2:** read-ahead guesses.
- **glm5next:** NS_NGRAM, 2 drafts, profile pinning, guessing experts two layers ahead, ESIMD decode, a side queue, rebalancing the cards.
- **qwen4exp:** both cards, touch-all at load, the STRATA_* variants; graphs are already in use.
- **inkling2:** backoff, router fused into gate|up, line splits, depth-mix fusion, a smaller drafter.
- **museglimmer:** smaller drafters, placing the drafter on two cards.
- **ricursive:** a Q8_0 silo product, K other than 3, the Q6_K silo as default (not exact).

## Plans for items 2, 5 and 7 (2026-12-09, read-only; nothing built)

### 2. mistrallarge4: drive efficiency and overlap. Target tg ~1.3-1.4 -> ~1.5-1.6
Corrections from reading the code:
- ~83 file experts a token over 71 layers is only ~1.2 misses a layer, so the "waves of 8" (WAVE, engine.rs:65) almost never split a layer.
- The cost is serial: router readback, then a 5-10 ms read, then GPU work.
- Queue depth per layer is small: NS_ML4_SPLITREAD=4 parts x 3 matrices, on 32 pool threads (store.rs ~204/240).
- O_DIRECT reads go through a bounce buffer plus a memcpy (store.rs ~83-125).
- The read-ahead guess uses this layer's residual before the layer's output exists, which explains the 62% hit rate.

Steps, cheapest first (all exact; only the read schedule changes):
- **A0:** fio on /var/mnt/4TBSSD at the engine's read sizes and depths, plus per-layer achieved GB/s in the read-ahead stats line. Below ~60% of fio's ceiling, do A1-A3; at 85% or more, go to B.
- **A1:** a deeper queue: SPLITREAD 8/16 and NS_ML4_READERS.
- **A2:** 4 KiB / erase-size piece alignment.
- **A5:** re-check NS_ML4_DIRECT=0 (one run).
- **B1:** confidence-gated read-ahead at K=1-2: NS_ML4_AHEAD_CONF / _MARGIN, only experts not in VRAM or pinned, a per-layer byte cap, and auto-off below 75% hits.
- **A3:** read straight into pinned slots, with no bounce copy (NS_ML4_DIRECT_ZC).
- **B2:** a better guess, made after attention or taken from the previous token (NS_ML4_AHEAD_SRC).
- **A6:** NS_ML4_WAVE, only if layers with more than 8 misses are common.
- **A4:** io_uring, only if fio shows more than 15%.

Tests: greedy-id md5 matches on the doc's prompts (prose 7bc0b09f), 3 runs each, against K=0 at 1.44 tg.

### 5. glm5next: KDA fusion and expert tail. Target tg 19.2 -> ~21 (+8-10%) without MTP
Corrections:
- The 165 GB/s expert figure is mostly the card mix: B65 halves at 144 and B70 at 273 average to ~188. The real expert headroom is ~2-3 ms, not 7.
- f_b/g_b at 56 GB/s is launch latency on tiny matrices.
- Any new IQ4_NL kernel must keep the shared kernel's q8_1 activations and lane order. Float activations change perplexity, so no.

Steps:
- **0:** a per-card NS_PROFILE by label, plus ROUTER_WAIT_NS / ROUTE_HOST_NS.
- **1:** a fused silo IQ4_NL f_b+g_b with one quantize (NS_KDA_FB_FUSE): ~0.5-0.7 ms.
- **2:** one silo launch for the six KDA input matrices from a descriptor table (NS_KDA_MULTI), with the same lane order: ~2-2.5 ms.
- **3:** fuse the q8 quantize tail into gate|up (NS_GLM_MOE_FUSEQ), plus a down-kernel tiling sweep (NS_GLM_MOE_KU / RPG3) with a cold microbenchmark: 1-2 ms.
- **4:** router on the card. Probably drop: the host still needs the ids for swaps, so the sync stays. Build only if step 0 shows at least 1.5 ms of router wait.
- **5:** ping-pong KDA state banks instead of the 136 MB rollback copy: ~0.2-0.3 ms.

Each kernel is first proved bitwise against the current one in the kernels harness. Then greedy ids with MTP on and off, and spec-check.

### 7. deepseek41: launch overhead. Target tg 13.8 -> ~14.3 (+3-5%), lower than the review's ~10%
About 32 launches a layer per card at ~8.6 us a gap. Only the attention half is decision-free; the expert half (~55% of the launches) stays eager, behind the router readback.

Steps:
- **1, gate for the rest:** count launches by part and measure device time against wall time (NS_PROFILE=gpu, unitrace or a counter in the ops.rs launch wrapper). Go on only if the graph-coverable gap is at least 2 ms a token.
- **4:** GPU argmax for plain greedy, first index on ties (NS_DS41_GPU_ARGMAX): ~0.2-0.4 ms.
- **3:** silo fusions, each taken only if it owns at least 20 launches a token per card (NS_DS41_FUSE2): ~0.7 ms. Candidates: the o_a quantize into attend_dec, the compress rope+quant+rows triplet, swiglu into the down quantize, hc_post with the next hc_pre_in.
- **2:** graphs per layer for hc -> attention -> hc -> router, guess and shared expert (NS_DS41_GRAPHS). Copy qwen4's GraphH / GPass / replay with GRAPHS_KEPT, plus `_pos` kernels that read the position from device memory. Key on (session, card, layer, compress phase, pool bucket). Cap the cache, free it on session change, and run eager on any failure. Leave candidate-selection layers eager unless the padded top-k is proven exact. Measure record time.

Tests: greedy-id parity including 128K and window wrap, MTP/DSpark off, and steady ms/token after a 3-window warm-up.

## Corrected ranking (opus re-check, 2026-12-09)
glm5next, mistrallarge4 and deepseek41 are being redone separately.
1. **ling3 and deepseek2: queue the shared expert (and other routing-independent work) before the router readback.**
   - Today the readback comes first: ling3 engine.rs:1624 then the shared expert at 1728; ds2 engine.rs:1305 then 1333. The ds2 route counter times only the host pick.
   - Precedent: minimaxm3's doorbell took 99.3 -> 95.1 ms.
   - Expect +2-4% each, exact. Confirm first with a per-layer GPU-stamp gap (router end -> next kernel start), then 3 interleaved A/B runs.
2. **nemotronh -b70 one-card card (20.9 tg vs 46 on two cards):** each step copies t x 22 experts per host-memory layer from pinned memory, duplicates included, with no VRAM cache (engine.rs:1197-1202). Gather each distinct expert once and add a VRAM cache of hot experts. Confirm by timing the gathers at t=1 vs t=3.
3. **deepseek4: more VRAM expert slots on the B70.** The 4.7 ms swap wait is measured; up to ~10%.
4. **museglimmer: cut verify rows using drafter confidence.** A 16-row verify is ~62 ms vs ~53 for one row; up to ~12% on prose. Confirm with the distribution of accepted length per step.
5. **deepseek4: GPU routing ported from deepseek41.** Never A/B-tested; ds41 measured +2-6%; at most ~2.4 ms here.
6. **nemotronh expert up kernel:** a few percent at most (other engines' IQ kernels reach 270-310 GB/s). Measure its share of a token with unsynced GPU stamps first.
7. **qwen4 / inkling2: time a pass by part at t=1/2/4/8** before any expert-kernel work.
   - The qwen4 corrections: decode is GPU-bound (~14 ms vs ~6 ms of weights), so DPAS is not ruled out by bandwidth.
   - museglimmer shows int8 DPAS keeps each column's arithmetic at any width; it would change today's text, not verify exactness.
   - The graph cache is bounded at 16.
   - **Done 2026-12-10 (qwen4 round 8, docs/ports/qwen4-35b-a3b.md):** the by-part table showed the decode attention, not
     the experts, as the part that grew with the rows (and 13% of a one-row pass: a sub-group held 8 heads' registers);
     split 4 ways it runs 4-6x faster, exact. The union expert kernel was built: exact, the overlap real (18% of pairs at 2
     rows, 35-39% at 4), but tg -9% (the repeats hit the cache already). The draft stop (3 drafts, running product >= 0.8)
     won. B70 1M session tg against main: chat +13%, code +13%, 8K / 32K +27%.
8. **Weights-once expert kernels** (minimaxm3, deepseek4, nemotronh): at most 13-21% of verify routed-expert time. Count distinct experts first.
9. **ricursive fusions/graphs:** 2-5%, not ~10 of 96 ms. Measure host queueing vs device time first.
10. **deepseek2 cold skip:** approximate, opt-in only.
11. **Argmax on the card:** under 1% everywhere.

Other corrections:
- minimaxm3: its ~24 attention launches a layer were measured not to be a limit; the drafter already has a GPU argmax.
- ling3: MTP/DSpark were never built (only a paper bound of +3-13%), not "rejected".
- deepseek4: GPU routing was never measured, so "rejected" was wrong.
- inkling2: the union kernels go to 16 rows for gate/up.
- qwen4exp and inkling2 already stop drafts on confidence.
