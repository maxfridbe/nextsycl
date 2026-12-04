# Drafters: how we make them pay, and how they are wired

Written 2026-12-03 for porting the method to another backplane (nextcuda). The numbers come from hardac1 (Arc Pro B70
32 GB + B65 32 GB). Each section names its source doc. The method is hardware-neutral. Where this doc says "silo"
(our per-model kernel library), read your own per-model kernels. Where it says XMX, read tensor cores.

## 1. Terms

- **Target**: the model whose text you serve.
- **Drafter**: a separate small model (DSpark, DFlash, DSpine) that guesses the next tokens from the target's hidden
  states. It has its own weights and its own KV caches.
- **MTP block**: a drafter built into the target. It shares the target's features and caches. Nothing in section 3
  applies to it: there is no second cache to feed.
- **Verify**: one target pass over `[token, draft_1 .. draft_n]`. The answer keeps the longest run of drafts that
  match what the target would have picked. Ours are exact: drafted text equals plain text byte for byte.

## 2. The rule: measure what the drafter costs when it does not draft

A drafter that keeps its own caches costs something on every token, drafted or not. On MiniMax-M3.1 that was 8 ms a
token against a 68 ms pass. So free prose, where it rarely drafts, ran 10% slower than having no drafter at all.

So time it with every draft refused before looking at acceptance:

1. Run a fixed text through the engine with the drafter loaded and drafting turned off. We score a fixed 300-token
   text (`generate --score`). Compare the ms per pass against the same run with no drafter loaded. That gap is the
   drafter's standing cost.
2. Shrink that gap (section 3).
3. Only then measure acceptance. Acceptance decides how much the drafter wins where it drafts. The standing cost
   decides what it loses everywhere else.

Always bench through the real server, with the same sessions and context as production and the prompt cache cleared
before each request. Use at least these prompt kinds, because drafters win and lose by text:

| prompt | why |
|---|---|
| code, greedy | drafts the most |
| prose, greedy | typical |
| free prose (open-ended) | drafts the least: shows the standing cost |
| sampled prose (temperature 1.0, fixed seed) | sampled verify |
| a long document summarized (2K / 8K / 31K) | drafter caches at length; pp too |

Report pp (prompt tok/s) and tg (generation tok/s) separately. Also report drafts accepted of drafts proposed, peak
VRAM free per card, and the host's MemAvailable low.

## 3. Four cuts to the standing cost (MiniMax-M3.1 round 10; docs/ports/minimax-m31.md)

Each cut is behind a switch and all four are kept. Together they took the cost from 8 ms to 4.5 ms a token, with the
text unchanged.

| cut | what | gain |
|---|---|---|
| **Requantize the drafter smaller, on the machine** | Matrices only the drafter's decode reads (q, o, gate, up, down) go to q4_K. Matrices the prompt path widens with many rows at once (fc, k, v) stay q5_K, because our prompt widening takes q5_K and up. Anything read on the host stays as it was. | 2.09 GB -> 1.19 GB. Frees 0.9 GiB of VRAM for the target (more experts resident). The drafter pass itself barely changed (8.4 -> 8.0 ms). |
| **Feed its caches lazily** | A decode pass leaves its features in the session. The next drafter pass feeds them all in one batch first, or they are flushed once 64 wait. That happens when the drafter has backed off, or when two sessions decode together and take no drafts. A rollback trims what waits; a new prompt drops it. | ~2 ms a pass |
| **Its caches as a ring of its attention window** | The drafter attends to its last 4,096 positions, so each session's drafter cache holds 2 x 4,096 + drafts positions, not the whole context. The last window is moved to the front as text grows. A feed writes at most one window. | Two 32K sessions: 671 -> 168 MB. Count every session's caches in the VRAM reserve, not one. |
| **Its scratch in memory the target frees during decode** | The drafter's prompt-pass features are borrowed from the prompt arena and given back after the feed. During decode that arena is expert slots, so the scratch is experts between prompts instead of a buffer held forever. | Reserve 700 -> 128 MiB; ~1-2 ms a pass |

MiniMax-M3.1 IQ1_M through the server, q4_K drafter with all four cuts, against no drafter: code +9%, prose +10%, 2K
doc +16%, 8K +13%, 31K +20%, free prose -4.5% (was -10%); pp -4.5% (-9% at 31K).

The drafter pass that is left (~8 ms) is mostly the target's head (a 200K x 6,144 product for 6 rows), the drafter's
Markov chain (6 host round trips) and ~60 launches. It is not the drafter's weights. That part is not done.

The size of the gap decides what the cuts are worth. On Inkling-2-Mini (the same DSpark design) it was 0.10 ms of a
14.4 ms pass. The drafter fed its caches in 16 small launches the host kept ahead of, and its weights took nothing from
the target. The lazy feed took the gap to 0, which shows only when no drafter pass follows: +0.7% with two requests at
once. The other three cuts had nothing to win, and MiniMax's backoff lost there (docs/ports/inkling2.md round 5).

## 4. Fit the drafter on one card instead of dropping it (Muse Glimmer 30B; docs/ports/museglimmer.md)

Muse Glimmer 30B Q8_0 (26.2 GiB) ran on one 32 GB card without its DFlash drafter, because both did not fit. Two
changes made them fit, plus a planner rule.

- **Keep the drafter in its own quant blocks.** Before, every drafter matrix was requantized to Q8 at load. Now its
  Q4_K / Q6_K matrices are repacked losslessly into the silo's layout and stay 4- / 6-bit. Same speed (prose tg 69.0
  vs 69.1). The drafter is now 1.5 GiB, 27.7 GiB with the target.
- **Widen its widest matrix a slice of rows at a time.** The shared half-precision scratch was sized for the drafter's
  fc, which is wider than any target matrix. Now it is sized for the target's largest matrix, and fc is expanded in
  slices.
- **The planner trades prompt chunk size before it drops the drafter.** At load it tries prompt chunks of 2048, then
  1024, then 512, each with the drafter. It drops the drafter only when 512 does not fit. The VRAM-spill guard
  (~2 GiB kept free) is never cut.

Result, one card, Q8_0 at 64K + 16K, prompt chunks of 512:

| card | tg prose | tg code | tg sampled | tg 8K doc | pp 564 / 8K tokens |
|---|---|---|---|---|---|
| B70 plain (128K + 32K, chunks 2048) | 18.6 | 18.6 | 18.2 | 17.9 | 595 / 1,390 |
| **B70 drafted** | **78.0** | 46.2 | 29.4 | 42.3 | 446 / 897 |
| B65 plain | 16.6 | 16.6 | 16.3 | 15.7 | 509 / 982 |
| **B65 drafted** | **63.3** | 55.3 | 25.6 | 35.8 | 394 / 675 |

The pp loss is the chunk size, not the drafter: plain at chunks of 512 reads 452 / 909. The alternative is 32K + 16K
at chunks of 1024: pp +33%, tg about the same.

Smaller drafters lost here. Q3_K and Q2_K requants of the DFlash file accepted fewer drafts: prose tg 68.1 and 57.1
against 69.1. Requantizing smaller pays only when VRAM is what the target lacks, as on MiniMax, where it buys resident
experts.

## 5. Exactness: how to check it, and the trap

The verify must give the same text as plain decoding. We check by hashing the greedy answer, reasoning included, with
and without the drafter, for every prompt kind, on every quant and layout, and with sampling at a fixed seed.

**The trap: prompt chunk size changes the text.** A prompt read in chunks of 512 rounds differently from one read in
chunks of 2048, so the greedy answer can take another path. Our first Muse Glimmer comparison "failed" for this
reason alone. Compare drafted and plain at the same chunk size, card and layout. Each card and layout gets its own
reference hashes.

Verify rows must also be computed the way a one-row decode at that position would compute them: the same attention
key split, and chunks at absolute positions. Our `spec-check` compares a verify row with the one-row pass bit for bit
(0 difference).

Other checks we run on a drafter card: a second turn reuses the prompt cache, two requests at once give the same
texts as alone, `max_tokens` 1 / 2 / 3 / 7 / 13 / 50 are prefixes of a 150-token answer, and a client that goes away
mid-answer leaves nothing behind for the next request.

## 6. Wireup in nextsycl

### Engine

- The drafter is loaded only when its file role is present (the card's `draft`) and the engine's switch is set.
  Without the file, the model runs plain. Never fail the load for a missing drafter.
- The engine's env options (its `EngineOption` list in `llm/<arch>/src/lib.rs`) carry the count and confidence: MiniMax uses
  `NS_MM31_DRAFT`, `NS_MM31_DRAFTS=6`, `NS_MM31_DRAFT_PMIN=0.8`. Each cut has its own switch (`NS_MM31_DRAFT_LAZY`,
  `_RING`, `_SCRATCH_MIB`; `NS_MG_DRAFT_Q8`, `NS_MG_DRAFT_FC_WHOLE`, `NS_MG_CHUNK`) so any one can be turned off to
  bisect a regression.
- Drafts are taken only while one request is decoding. With two decoding together, the drafter backs off and its
  features wait in the lazy queue.

### Model cards (model-cards/README.md)

A drafter setup is its own card, beside the plain one. The plain card is never changed, because drafting loses on
some text and some users want the full context. A draft card adds:

```yaml
id: minimax-m3.1-flash-iq2xxs-draft
files:
  model: minimax-m3.1-flash-ud-iq2xxs-1     # the plain card's files, by key
  draft-source: minimax-m3.1-flash-dspark   # the published drafter (downloaded)
local:
  draft:                                    # a file made on the machine, not downloaded
    path: minimax-m3.1-flash-dspark/dspark-MiniMax-M3.1-Flash-Q4_K.gguf
    make:
      from: draft-source
      run: [llm, requant-draft, '{from}', '{out}', --type, q4_k]
      size: 1189720640
      sha256: 30c8013ec8484bf6e1607dd8cd3be84715d7c2844523e8fc14e3c36cec843221
env:
  NS_MM31_DRAFT: '{draft}'
  NS_MM31_DRAFTS: '6'
  NS_MM31_DRAFT_PMIN: '0.8'
```

The Muse Glimmer one-card draft card instead sets `gpus: '0'`, `ctx: 65536,16384`, `vram_gib: 30.0` measured, and
`files: {model: ..., draft: ...}`. The planner picks the chunk size itself, so its `env` is empty.

### `make`: build the smaller drafter on the user's machine, don't host it

We never commit or host the 1.2 GB requantized file. The card says how to make it:

- `models pull` and `models refresh` look for the `local` file. If it is missing, they run this program's own
  subcommand (`run`). `{from}` is the path of the file role named in `from`, and `{out}` is a temporary `.making` file
  beside the source.
- The result must match `size` and `sha256`, so the requant must be deterministic: the same bytes on every machine.
  Then it is renamed into place. On any error, the temporary file is removed.
- Card validation checks that `from` names a files role, that `run` contains `{from}` and `{out}`, that `size` > 0,
  and that `sha256` is 64 hex characters.
- Code: `glue/models/src/catalog.rs` (`make_plan`, `make_local`) and `glue/models/src/refresh.rs`.

`llm requant-draft <in.gguf> <out.gguf> --type q4_k|q5_k|q3_k|q2_k` is the tool. Its quantizers are ggml's reference
q4_K / q5_K / q3_K / q2_K, ported to Rust (`crates/gguf/src/quant.rs`), and it knows each drafter's tensor names
(`llm/minimaxm3/src/requant.rs`, `llm/museglimmer/src/requant.rs`).

### Statistics

Draft cards record `drafts_accepted` in the run statistics (statistics.db, last 100 runs a model, no identifiable
data), next to pp, tg, ttft and energy, so plain and draft cards can be compared from live use.

## 7. Checklist to imitate

1. Bench plain through the server, with the prompt kinds in section 2.
2. Load the drafter with drafting off. Measure ms per pass against plain: that is the standing cost.
3. Apply the cuts that fit: smaller requant (only if VRAM buys the target something), lazy cache feed, ring caches,
   scratch borrowed from the prompt arena. Re-measure after each one.
4. If the drafter was dropped for VRAM, try keeping it in its own quant blocks, slicing its widest matrix, and letting
   the planner shrink prompt chunks before dropping it.
5. Hash-check drafted against plain at the same chunk size, layout and seed.
6. Bench drafted through the server. Ship it as a separate card only if it wins on most prompt kinds and the loss on
   free prose is small (ours: -3 to -4.5%).
7. Make the smaller drafter on the machine from a card `make` step with a size and sha256. Don't host it.

## 8. What else would benefit (docs/tricks.md item 14)

Ranked by expected payoff:

| model | drafter | what applies | expected |
|---|---|---|---|
| Muse Glimmer 30B | DFlash, Q4_K_M 1.6 GB | done (section 4) | prose tg 4x on one card |
| MiniMax-M3.1-Flash | DSpark | done (section 3), four draft cards | tg +9-20%, free prose -4.5% |
| Inkling-2-Mini | DSpark, Q8_0 0.4 GB (the same design as MiniMax's) | done (docs/ports/inkling2.md round 5): standing cost 0.10 ms of 14.4 (0.7%), the lazy feed takes it to 0; ring already there; scratch and q4_K requant do not pay (no expert slots to give VRAM to; <= 0.24 ms of a 2.6 ms drafter pass); backoff lost | single-request tg unchanged (a drafter pass follows every step), two requests at once +0.7%. It already wins everywhere: B70 code 73 -> 102, prose 73 -> 79, free prose 73 -> 76, 8K doc 60 -> 67 |
| Qwen3.8-27B | DSpine, 4.05 GB BF16, made at load | done (docs/ports/dspine.md "Standing cost"): standing cost <= 0.5 ms of a 37 ms pass (~1%); layers q4_K at load (k / v / o Q8_0) and its vocabulary tables in host memory (a draft uploads the 0.34 MB it reads): 2.58 -> 1.15 GiB, drafter pass 9.0 -> 7.8 ms; lazy feed has nothing to take back (it drafts after every step); ring and arena scratch already there. The planner trades prompt chunks before dropping it | Q4 card: code tg 64.6 -> 69.9, 8K doc 48.1 -> 51.0, the rest within 2.5% (2K -6%), text unchanged, 1.44 GiB more free. Q8_0 now fits one card at 32K + 8K with 5 drafts (chunks of 512): code 53.5 vs MTP 41.1. Still a code card: prose -5 to -7% vs MTP. What is left is the draft's D=128 attention at depth (17 of its 25 ms at 8K: the shared kernel reads the keys once a query row and head) |
| DeepSeek-V4.1-Flash | DSpark (Q2_K experts already) | size is not what loses: a verify touches twice the experts | low |
| DeepSeek-R1 (IQ1_S) | its MTP layer (none in the GGUF; lmsys/DeepSeek-R1-NextN, 11.7 GB FP8) | bounded 2026-12-03, not built: a 2-row verify is 1.63-1.66x a 1-row pass (distinct experts 478 -> 831), draft ~6 ms of 169, gain = (1+a)/(T2/T1 + D/T1) - 1 = +10.7% at 85% acceptance, break-even 67% | not worth it |
| Mistral-Large-4 (not ported) | DSpark | build it with all four cuts from the start | - |
| any model with an MTP block (q4x, q35 MTP, glm5next, ds4, nemotronh) | - | not a candidate: shared features and caches | - |

The general lesson for nextcuda: any card that ships without a drafter "because it did not fit" deserves section 4
first, and any separate drafter deserves section 2's measurement before anyone looks at acceptance.
