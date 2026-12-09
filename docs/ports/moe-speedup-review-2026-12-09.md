# Where our ported LLMs could decode faster (review, 2026-12-09)

Read-only review of 13 LLM engines against nextcuda's playbook (docs/ports/moe-decode-playbook-nextcuda.md); nothing was built or measured. Numbers come from each port doc. "Exact" means the change keeps every row's sum order, so greedy text and the MTP checks stay identical.
Qwen4-35B-A3B has its own section at the end of docs/ports/qwen4-35b-a3b.md.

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
