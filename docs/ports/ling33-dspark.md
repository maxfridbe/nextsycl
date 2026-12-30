# Ling-3.3-flash's DSpark drafter and copy drafts (ling3): port notes

**Verdict (2026-12-30):** both are exact and both lose at the card's settings, so both stay in, off by default, and no card
carries them. The drafter's acceptance is as published (3.32 tokens a step with 5 drafts; its confidence head stops before
the misses: 94-97% of the drafts verified are kept), and copy drafts keep every guess on the edit. But a verify pass's rows
each bring their own routed experts, mostly read from the drive: through the server, rows past the first cost 0.6-1.1
one-row passes on prose, chat, code and documents and 1.2-2.0 on the edit. The drafter's 3.7 GiB of VRAM also comes out of the trunk's
experts and costs 7-9% on every token of code-like text, drafted or not. Numbers below; the bound in docs/ports/ling33.md
had assumed the prose widths.

The drafter: inclusionAI's `Ling-3.3-flash-dspark` as Xylolabs converted it, `dspark-Ling-3.3-flash-Q4_K_M.gguf` (3.7 GiB,
MIT; in `mrfakename/Ling-3.3-flash-abliterated-GGUF` rev 32119a42 beside the IQ2_S shards, unchanged: sha256 23c6c6ad...b342,
the repository's LFS id). Code: `llm/ling3/src/engine/dspark.rs` (a child module of the engine, as inkling2's drafter is),
`kernels/llm/ling3/dspark.cpp` (one kernel: the drafter's latent rows into a session's ring), Q4_K in the ling3 silo's expert
products (`kernels/llm/ling3/silo/moe.cpp`), and hooks in engine.rs / lib.rs. Off by default: `NS_L3_DRAFT=FILE` (with
`NS_L3_DRAFTS`, `NS_L3_DRAFT_PMIN`; debug `NS_L3_DRAFT_LOG`, `NS_L3_DRAFT_SHADOW`). Reference: llama.cpp-xylo d26bab5
(`src/models/dspark.cpp` graph_ling3_mla, `common/speculative.cpp` draft_ling_mla, `llama-kv-cache.cpp`'s swa_by_rows mask)
read, not copied. Copy drafts (`NS_L3_ECHO`, `NS_L3_ECHO_ROWS`): `llm/ling3/src/echo.rs` and `llm/ling3/src/copy.rs`, the
glm5next engine's index and planner (our own code, copied), verified through the same passes. The trunk's notes:
docs/ports/ling33.md; the method: docs/drafters.md; copy drafts on GLM-5.3: docs/ports/glm53-reap50.md.

## The drafter (from its metadata and tensor table, read against llama.cpp-xylo)

- `dflash`, backbone `ling3_mla`: 3 layers, each the trunk's gated MLA (q rank 1,536, latent 512 + 64 rotated, nope 128,
  value 128, a sigmoid gate a head; no indexer) and a MoE of 128 experts of 1,280 (top 4 from the best 4 of 8 groups by
  their best two biased probabilities, sigmoid, x2.5 over the sum + 1e-20, a shared expert). Its rope as the trunk's
  (sections [8, 12, 12, 0]: the halves, reordered at load into pairs as the trunk's q_b and kv_a are), base 2e7. Experts
  Q4_K (down Q6_K on its last layer), the rest Q8_0, routers and the gate float32. No token embedding and no head of its
  own: the trunk's.
- Its context: the residual stream entering trunk layers 56 and 64 and the trunk's last output before its norm
  (`target_layers` [56, 64, 72]: llama.cpp's `t_layer_inp[il]`, `t_layer_inp[n_layer]`), concatenated, `fc` (12,288 ->
  4,096), RMS-normed by `enc.output_norm`; each drafter layer's kv_a on that, the latent normed by its kv_a_norm and the
  rotated part at the position, into its cache. No attention norm on the context.
- A draft: the block [the last committed token, MASK x 4] (`tokenizer.ggml.mask_token_id` 156894; the raw embeddings, no
  norm) at positions s.pos .. s.pos + 4, non-causal: every row attends to the 2,048 positions before the block and to the
  whole block (`sliding_window` 2048 + 1, `block_uniform`: the anchor's mask row for all; `swa_by_rows` keeps the 2,048
  cells before the anchor). Then `output_norm`, the trunk's head, and a row at a time from the first
  (`sample_from_anchor`: the anchor's row drafts the token after it, 5 rows give 5 drafts): the Markov bias
  `markov_w2 . markov_w1[prev]` (rank 256; prev the anchor, then each draft) added to the base logits, the draft their
  argmax; the confidence head `sigmoid(conf_proj . [hidden; markov_w1[prev]] + b)` predicts the draft's acceptance
  (llama.cpp's `--spec-draft-p-min` stops at the first under the bar).

## How it is wired (llm/ling3/src/engine/dspark.rs)

- **Load** (`NS_L3_DRAFT`, and drafts asked for: `LoadOptions.draft`): the file opened before the memory plan; its
  weights (3.70 GiB: the experts 3.57 GiB, every one in VRAM as [gate | up | down] slots), its sums and the sessions' rings
  go in the last card's `plan::Reserve.draft`; the engine's KDA snapshots in every card's. Loaded after the trunk's dense
  weights, before the experts are placed: the trunk's experts take what is left. Refused with a reason (not a silent
  plain run) when the file is not a Ling DSpark of this model's shapes, when the silo lacks its experts' types, or when a
  target layer is not on the last card (NS_L3_SPLIT). `markov_w1` (43 MB) and the confidence head stay on the host.
- **Context** (`ds_tap`, `ds_inject`): at the top of trunk layers 56 and 64 and after the last, fc's column block of that
  tap (fc split at load into three 4,096 x 4,096 Q8_0 matrices) on the pass's last rows, summed into a 2,048-row buffer;
  after the pass, the sum normed, the three kv_a products and `ns_llm_ling3_ds_ring_store` into the session's rings. A ring
  is 2,056 slots, each position written twice (slot p % cap and p % cap + cap), so the 2,053 positions a block reads are
  rows in a row for deepseek2's one-launch MLA kernel. A prompt pass feeds its last 2,048 rows only (a key a block reads
  lies in the last 2,048 rows of the pass that held it). Every pass feeds, decode passes of two sessions at once too
  (0.1-0.3 ms): no lazy queue.
- **Draft** (`ds_draft`): the block through the three layers on the last card (the trunk's own products, rope and MLA
  kernel - a row at a time over the window, the drafter's float32 gate and router as one GEMM for the block, the experts
  in one launch pair of the silo's products), then the chain: the confidence on the host from the normed hidden rows (read
  back once) and w1's row; under the bar it stops (none at all: no head, no chain); else the head once for the rows that
  may draft, w2 . w1[prev] added, the argmax by GLM's top-k kernel (k = 1), 4 bytes back.
- **Step** (`ds_step`): the work lock held from the verify pass to its rollback: [token, drafts] in one pass, each row's
  token drawn as plain decoding draws it (a draw a committed token: the rows after the first miss are not drawn), the
  drafts kept while they match, the rest rolled back, then the drafts for the next step. A batch step (two requests
  decoding) takes the decoder's token through `pending()`, which drops its drafts.
- **Verify past 2 rows**: the KDA states after each row of a pass are kept (the shared `ns_conv_silu` / `ns_kda_scan`
  snapshots) for passes up to 1 + NS_L3_DRAFTS rows - once for the engine, per KDA layer on its card (`Snaps`), not per
  session: 4 states x 63 layers x 4.3 MiB at 4 drafts (B65 428 MiB, B70 650 MiB, where two sessions' own snapshots of one
  state were 214 / 325 MiB). A rollback checks that no other pass took them since its own (`snap_gen`), else it is an
  error. The MLA caches are by position; the indexer's ring and pooled keys need nothing (a rejected row's ring slot held
  a position no later pool needs, and a pool a rejected row completed is pooled again from the ring before any row scores
  it). The drafter's rings are by position too (a block overwrites the stale slots it reads).
- **Copy drafts** (`NS_L3_ECHO`) go through the same step: a copy chain the planner picks replaces the drafter's drafts for
  that step (and the drafter makes none after the step before it); without the drafter the other path is plain decode.
- **Multi-row read-ahead** (engine.rs `moe`): the next layer's routing was guessed for one-row passes only; now every row of a
  pass under 8 rows (every row's best K guesses by rank into the read-ahead slots). One row runs the same code as before; it
  moves where expert bytes come from, not what is computed.
- Without `NS_L3_DRAFT` or `NS_L3_ECHO` nothing else changes: no hooks run, the sessions keep their own one-state snapshots.

## Exactness

| check | result |
|---|---|
| `spec-check --rows 6 --n 32`, doc2k (2,826 tokens: every compared row past 2,048, the indexer selecting), the drafter loaded (5 drafts: snapshots for 6 rows), each 6-row pass rolled back to its first row | **0 of 162 rows differ** (worst max\|diff\| / max\|ref\| 0) |
| greedy texts, the drafter on (4 drafts, bar 0.7) against off, `llm serve` at the card's settings (two 64K sessions, pinned 44, warm tier 8, the prompt cache off): doc32k 128, doc8k 128, code 256, edit 384, chat 256, prose 256 tokens, then chat and code at once (200 each) | **8 of 8 the same bytes** (doc32k 57c9ab90, doc8k e381e7f1, code 92eb0f71, edit 1b3217c3, chat 117daf00, prose c4eed18d, the pair 6a68e3ec / 72d25593); 671 drafts kept of 731 verified; 43 rollbacks through the engine's snapshots, to 1, 2, 3 and 4 rows of passes of 2-5 rows |
| `spec-check --rows 5 --n 40`, the edit prompt (2,291 tokens), copy drafts on and no drafter (the engine's snapshots for 5 rows; the multi-row read-ahead) | **0 of 180 rows differ** (worst 0) |
| greedy texts, copy drafts alone (the build with copy drafts and the multi-row read-ahead) against neither, the same requests and settings as above | **8 of 8 the same bytes** (76 copy steps on the edit, 304 guesses kept of 304) |
| greedy texts, both together and copy drafts alone with the fixed planner (the final build) against neither: doc8k, code, edit, chat, prose; the edit | **5 of 5 and 1 of 1 the same bytes** |
| Ling-3.3 without the drafter, this port's build (the drafter's, before copy drafts and the multi-row read-ahead) against main's (88809aa6's binary, its kernel libraries), `llm serve` at the card's settings: chat 256, code 256, doc8k 128 tokens | **the same text, byte for byte, all three** (md5 117daf00, 92eb0f71, e381e7f1) |
| Ling-3.1 (`ling-3.1-flash-1019-iq1m`), the same build through `llm serve` (pinned 24, warm tier 0, one 4K session: the text port's settings) against main's engine's texts there (the text port's run) | **3 of 3 the same bytes** (4804f8d3, 866749e7, 8179e77a) |

## Acceptance (`NS_L3_DRAFT_SHADOW`: plain decode, the drafter's whole block after every token; 2026-12-30)

Through `llm serve` at the card's settings, greedy, thinking off; acceptance length = drafts kept + 1 with 5 drafts (the
published figure); "by depth" P(draft j right | drafts before it right):

| prompt | positions | acceptance length (5 drafts) | by depth 1 / 2 / 3 / 4 / 5 | drafter pass |
|---|---:|---:|---|---:|
| chat (the Lisbon trip, 107-token prompt, 256 tokens) | 251 | 2.29 | 0.65 / 0.57 / 0.48 / 0.44 / 0.25 | 5.5 ms |
| code (the Rust excerpt to explain and test, 2,491) | 251 | 3.08 | 0.79 / 0.69 / 0.68 / 0.62 / 0.55 | 7.0 ms |
| edit (a 6.1 KB Python file, rename a function and add a docstring, reply with the whole file; 2,291) | 379 | 4.82 | 1.00 / 0.92 / 0.85 / 0.79 / 0.78 | 7.0 ms |
| prose (the cartographer story, 43) | 187 | 1.97 | 0.56 / 0.47 / 0.41 / 0.30 / 0.33 | 5.5 ms |
| doc8k (10,434, a five-point summary) | 123 | 3.37 | 0.85 / 0.78 / 0.69 / 0.59 / 0.55 | 7.0 ms |
| all | 1,191 | 3.32 | 0.80 / 0.75 / 0.72 / 0.69 / 0.69 | 6.4 ms |

inclusionAI's card gives 3.1-3.3 for chat and 4.1-4.7 for code and maths, Xylolabs 3.27 / 3.99 on their IQ2_S; here the
abliterated IQ2_S trunk, "code" is an explanation of code. The confidence head is well calibrated: of the drafts it put at
0.9-1.0, 98.8% were right (1,420); 0.8-0.9 91%, 0.7-0.8 82%, 0.6-0.7 73%, 0.5-0.6 58%, under 0.2 20%.

## Verify passes' widths (`generate --score`, `NS_SCORE_ROWS`, the ladder's 256 greedy prose tokens; 2026-12-30)

The card's settings (pinned 44, warm tier 8), the drafter loaded with 5 drafts (snapshots kept for every pass of 2-6 rows,
its context fed every pass); the box busy with another agent's kernel build beside it (load average 10-14):

| rows a pass | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| ms a pass | 91.3 | 156.0 | 218.6 | 261.5 | 314.0 | 371.5 |
| T_k / T_1 | 1.00 | 1.71 | 2.39 | 2.86 | 3.44 | 4.07 |

Without the drafter, in the same window: 1 row **91.2 ms**; with the drafter loaded at 3 drafts 90.3 ms. So the drafter's
standing cost on a one-token pass is within the noise (+0.2% / -1%), though the B70 keeps 11.7 GiB of experts in VRAM
against 16.1 (one-token uses on the B70: VRAM 85.5% / pinned 13.2% / file 1.3% against 89.4 / 9.6 / 1.0): the extra pinned
copies overlap the compute at one row. They do not at more rows: each row past the first cost 43-65 ms here, against
45-50 ms in the bound's measurement without the drafter (docs/ports/ling33.md: 85.2 / 134.4 / 177.5 on an idle box).

## Speed through the server (2026-12-30; pp = prompt tok/s, tg = generation tok/s)

`llm serve` at the card's settings (two 64K sessions, pinned 44, warm tier 8, the expert profile copied fresh, the prompt cache
off), greedy, thinking off, one request at a time, then chat and code at once; pp is the server's prompt_ms over the prompt,
tg its predicted_per_second. B: this build without the drafter or copy drafts; C: the drafter (4 drafts, bar 0.7); E: copy
drafts alone (5 rows at most); CE: both (the planner choosing a step's source; doc32k and the pair left out). One server
each, the same requests in the same order (CE from doc8k); main's build (A) on chat, code and doc8k in B's window: tg 9.96 /
8.27 / -, the first requests after its load. A one-row tg varies ~5-10% from run to run: chat 9.08 (B), 9.96 (A), 9.67 (E,
no copy step), 9.68 (CE); a server's first request after its load is slower (CE's doc8k).

| prompt | B pp / tg | C: drafter pp / tg | E: copy drafts pp / tg | CE: both pp / tg |
|---|---:|---:|---:|---:|
| doc32k (37,767 tokens, 128) | 188.7 / 8.13 | 178.9 / 7.53 (-7%) | 185.8 / 7.94 (-2%) | - |
| doc8k (10,434, 128) | 159.9 / 9.48 | 153.1 / 8.14 (-14%) | 161.3 / 9.33 (-2%) | 146.9 / 6.96 (-27%, the first request) |
| code (2,491, 256) | 106.7 / 8.86 | 102.3 / 8.21 (-7%) | 105.8 / 8.75 (-1%) | 100.0 / 8.22 (-7%) |
| edit (2,291, 384) | 97.6 / 7.47 | 93.6 / 5.71 (-24%) | 96.9 / 6.09 (-18%) | 91.7 / 5.07 (-32%) |
| chat (107, 256) | 13.4 / 9.08 | 13.2 / 9.22 (+2%) | 13.6 / 9.67 (+6%, no copy step: noise) | 13.2 / 9.68 (+7%, no copy step) |
| prose (43, 256) | 10.1 / 11.04 | 9.4 / 10.65 (-4%) | 9.9 / 11.02 (0%) | 9.5 / 11.25 (+2%) |
| chat and code at once (200 each; no drafts: two decoding) | tg 2.89 + 4.43 | 2.69 + 4.05 (-7% / -9%) | 2.87 + 4.39 | - |

Copy drafts alone again on the edit with the planner fixed (below; the first request after its load): **tg 6.50** (-13%),
73 copy steps keeping 292 of 292 guesses, 5-row passes 756 ms; the text the same bytes.

What the drafting steps did (`NS_L3_DRAFT_LOG`; C's verify passes by rows, ms, a request's first 8 steps left out):

| prompt | C: tokens a step | C: drafts kept / verified | C: 1 / 2 / 3 / 4 / 5 rows, ms | E: copy steps, guesses kept |
|---|---:|---:|---|---|
| doc32k | 2.02 | 64 / 68 | 126 / 263 / 320 / 503 / 555 | 1 step, 0 of 1 |
| doc8k | 2.03 | 65 / 71 | 125 / 218 / 324 / 408 / 437 | none |
| code | 1.82 | 115 / 135 | 122 / 220 / 332 / 403 / 494 | none |
| edit | 3.66 | 279 / 289 | (268) / 406 / 545 / 675 / 789 | 76 steps of 5 rows, 304 of 304 (4.75 tokens a step, 819 ms a pass); CE: 6 copy steps (24 of 24) among 96 drafter steps, its 5-row passes 943 ms |
| chat | 1.49 | 84 / 97 | 114 / 195 / 244 / 316 / 309 | none |
| prose | 1.34 | 64 / 71 | 97 / 162 / 191 / 173 / - | none |

So the drafts are right and the passes are what lose. At the card's memory (two 64K sessions, ~0.9 GiB fewer experts on the
B70 than `generate`'s one session; with the drafter 4.2 GiB fewer again) a row past the first costs 0.6-1.1 of a one-row
pass on prose, chat, code and documents, 1.2-2.0 on the edit (a 2-row pass 406 ms, a 5-row 789-819 against its one-row 134):
even five tokens kept a step cost the edit 158-164 ms a token. The `--score` widths (prose, the experts it uses nearly all on the cards) priced a row at
0.6-0.7, and the shadow simulation on them promised +5% chat / +9% code / +31% edit / +17% doc8k: wrong for this card.
The pair shows the drafter's standing cost on code-like text (no drafts there): 7-9%, where prose's one-row `--score` passes
showed none.

Multi-row passes now read their rows' guessed experts ahead too (the next layer's routing guessed for every row of a pass under
8 rows, every row's best K by rank into the read-ahead slots; one-row passes on the same code as before): E ran with it, and
the edit's 5-row copy passes still took 819 ms (C's, before it, 789 with the drafter's VRAM loss). It does not change the
picture; it changes no arithmetic (spec-check below).

## Copy drafts (NS_L3_ECHO)

The echo indexes the conversation (the server's `set_context`: the prompt and what is committed) and guesses a chain that follows
an earlier copy of the last tokens; the planner (glm5next's `copy.rs`) cuts it where its expected tokens a millisecond are most,
against the other path's measured rate - the drafter's steps with its pass after them, or plain decode - and a copy step
replaces the drafter's draft (no drafter pass before it). Its pass shape is this card's `--score` widths (`COPY_SHAPE`); its
copy steps are measured as they run (`unit_copy`). A copy chain is at most NS_L3_ECHO_ROWS - 1 guesses (default 5 rows:
the drafter's widest at its default, so one set of the engine's snapshots serves both; per token a 5-row pass costs ~0.69 of a
one-row pass by the prose widths, 8 rows ~0.67 by their slope - not worth 163 MiB more of snapshots a row on the B70).

Two planner changes for ling3 (copy.rs): the other path's first 3 steps of a conversation are not counted (right after a
prompt they read cold experts: the edit's first one-row steps took 170-200 ms against 134 later), and after 16 copy steps in
a row it takes one step of the other path to measure it again. E ran before them: its planner kept copying the edit at 819 ms
a 5-row pass (164 ms a token) against a plain rate taken from the request's cold start. With them (the final build) copy
drafts alone still copy the edit - its one-row steps between copy runs measured 211 ms, the request being the server's first
after its load - and run it at tg 6.50 against B's 7.47. With the drafter on, the planner prefers the drafter's steps on the
edit (6 copy steps of 102): the two are about as fast a token there, and both lose to plain decoding.

## Memory and placement

The drafter goes on the last card (the B70: its target layers and the trunk's head are there); its VRAM comes out of the trunk's
experts there - nowhere else to take it from at pinned 44 (MemAvailable's 8 GiB floor), and every expert the cards drop is read
from the drive instead. Through the server's two 64K sessions the B70 keeps 10.9 GiB of experts with the drafter (4 drafts)
against 15.1 without (the drafter 3.70 GiB, the engine's snapshots for 5-row passes 650 MiB where the two sessions' own were
325, its rings 28 MiB, its sums 32 MiB), the B65 18.9 against 19.3. Copy drafts alone cost only the snapshots (the B70 14.7,
the B65 18.9).

Peaks (the server process's VRAM from its DRM fdinfo every 50 ms, of 32,656 MiB a card) and MemAvailable's low, each window:

| run | B70 peak | B65 peak | MemAvailable low |
|---|---:|---:|---:|
| B: no drafter (this build) | 30,915 MiB (1.70 GiB free) | 30,801 MiB (1.81) | 12.6 GiB |
| C: the drafter, 4 drafts | 30,767 MiB (1.84) | 30,690 MiB (1.92) | 12.5 GiB |
| E: copy drafts | 30,745 MiB (1.86) | 30,689 MiB (1.92) | 12.6 GiB |
| shadow run (the drafter, snapshots for 6 rows) | 30,764 MiB (1.85) | 30,692 MiB (1.92) | 10.9 GiB (another agent's kernel build beside it) |
| the widths' `generate` runs | 30,549 MiB | 30,544 MiB | **5.2 GiB** - another agent's kernel build ran beside them (load 10-14); later windows waited for no build |

All above the 1.5 GiB VRAM guard; MemAvailable stays at 12.5 GiB with the drafter in the server's own windows.

## The card decision

Neither wins on chat, code and the edit, nor on code or the edit alone: the drafter loses 7-24% on everything but chat (+2%,
within the run-to-run spread), copy drafts lose 13-18% on the edit and are flat elsewhere (they take no copy step there),
and both together lose 7-32% where they draft. So no card: not the main card, and
no `ling-3.3-flash-abliterated-iq2s-draft`. Were one made later, its drafter file is `dspark-Ling-3.3-flash-Q4_K_M.gguf`
at `https://huggingface.co/mrfakename/Ling-3.3-flash-abliterated-GGUF/resolve/32119a426f02702bdd11be077e90a3caa6f080e6/dspark-Ling-3.3-flash-Q4_K_M.gguf`,
3,997,056,896 bytes, sha256 23c6c6ad0a4f45543cf41786c32722ed8a56ebb72b6934e9634f39370192b342 (the repository's LFS id, checked
against the file on hardac1), with `NS_L3_DRAFT: '{draft}'` and the ling3 silo required.

## What did not work, what is left

- **The bound and the simulation priced rows from prose.** `generate --score` on prose (91 ms a row, its experts on the cards)
  gave 0.6-0.7 of a one-row pass a row; through the server a row costs 0.6-1.1 on prose, chat, code and documents and
  1.2-2.0 on the edit. The shadow
  simulation on the prose widths promised +18% pooled; the real runs lost. A drafter bound for this engine has to come from
  the server's own step log on the tasks that matter.
- **Rows are expensive because their experts are read from the drive.** Measured (`generate --score` over the edit's own
  greedy answer after its prompt, no drafter, `NS_PROFILE=1`, the card's pinned 44 / warm tier 8): 1 row 144.8 ms a pass, 5
  rows 769.2 ms (5.3x: 154 ms a token against 145, every draft kept). The expert counters of the two runs (the same prompt pass
  in both): one-row decode needs ~533 experts a pass and reads ~49 of them from the drive (the host waits ~66 ms a pass for
  them); a 5-row pass needs ~1,920 (its rows share only ~29% of their experts) and reads ~486 - about 97 a token, twice the
  one-row path's. Consecutive one-row passes ride the recency cache (each pass's promotions serve the next token: 24,488
  promotions over the one-row run against 7,945 over the 5-row run); a verify pass's later rows cannot, and the drive is the
  bottleneck. So on this streaming-expert card a verify row costs about what it saves, whatever drafts it: structural, not a
  kernel. The multi-row read-ahead did not move it (the edit's 5-row passes 769-819 ms either way). What would: more of the
  experts on the cards (fewer or shorter sessions, a smaller trunk quant), or the drafter on a model whose experts all fit.
- **The drafter's VRAM is not free on code-like text**: 7-9% on the pair's one-row steps (no drafts), none on prose's `--score`.
  Not tried: keeping only the drafter's most used experts on the card (its picks per layer are logged: `ds_lines`), a smaller
  requant of its experts (docs/drafters.md: lower acceptance on Muse Glimmer), the drafter's experts in pinned memory
  (5 rows x 4 experts x 8.85 MB a layer over PCIe: ~9 ms a layer).
- Draft depth: chosen on the shadow data (fixed depths lose; the confidence head's bar 0.7 at up to 4 drafts was the best of
  the simulated policies); the real runs keep 94-97% of what they verify, so the bar is not what loses.
- Not measured: sampled decoding with drafts (exact in distribution: a draw a committed token, the rows after a miss not drawn),
  thinking on, the B65-only or one-session layouts.

