# DeepSeek-V4-Flash-0731 (Unsloth UD-IQ2_M): port notes

DeepSeek's official V4-Flash release (2026-07-31), which supersedes the preview the `deepseek-v4-flash-iq2m` cards ran.
Engine: `llm/deepseek4` (silo `kernels/llm/deepseek4/silo`), extended, not forked. Files on hardac1:
`/var/mnt/4TBSSD/nextsycl-models/deepseek-v4-flash-0731/` - `UD-IQ2_M/` (3 shards, 90.9 GB) and the DSpark drafter
`dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf` (10.9 GB) beside it.

## What changed against the preview

The same architecture with new weights, and a different speculative module.

- **The file**: `general.architecture` `deepseek4`, 43 layers, the same metadata keys and values as the preview's
  (hidden 4096, 64 heads of 512 with one key head, window 128, compress ratios 0, 0, 4, 128, ... (46 entries: three
  zeros past the 43 layers), the indexer's 64 heads of 128 and top 512, YaRN x16 from 65,536 at base 160,000 on the
  compressed layers, mHC 4 streams / 20 Sinkhorn steps, 256 experts top 6 by sqrt-softplus x 1.5, 3 hash layers, SwiGLU
  clamp 10). 1,328 tensors, every one a role the engine already knows; the same quant mix as the preview's UD-IQ2_M
  (IQ2_XXS gate / up - IQ2_S in one layer -, IQ3_XXS down - MXFP4 in two layers -, Q8_0 / Q5_K / Q6_K attention and
  shared expert, Q5_K embedding, Q4_K output). The engine loads it as it is. New only: `general.version` `0731`.
- **The tokenizer**: the same 129,280 tokens and pre-tokenizer (`joyai-llm`).
- **The prompt**: the same turns (`<｜User｜>`, `<｜Assistant｜>`, `<think>` / `</think>`; earlier turns' thinking dropped
  without tools). The reasoning efforts changed: the preview's maximum instruction ("Absolute maximum with no shortcuts
  permitted ...") is 0731's `high`, and `max` is a new, stronger one ("Beyond maximum - exhaustive, relentless, and
  uncompromising ..."). So 0731 is its own entry, `deepseek4.0731` (`llm::engine_arch` reads `general.version`;
  `nextsycl_llm_deepseek4::kind_0731`, chat `nextsycl_tok::deepseek4_0731_chat`); the user-turn marker is the same, so
  the prompt cache works as before (CONTRIBUTING rule 1, `USER_TURNS`).
- **No MTP block**: the preview's draft block came from the original checkpoint's last shard (`llm prepare`); 0731's
  checkpoint (`num_nextn_predict_layers: 1`) stores **DSpark** stages under `mtp.*` instead (`dspark_block_size` 5,
  `dspark_target_layer_ids` [40, 41, 42], `dspark_noise_token_id` 128799, `dspark_markov_rank` 256), and Unsloth
  publishes them as a file of their own (architecture `dflash`, 3 blocks; `target_layers` [41, 42, 43] there: each
  target layer's output is the next layer's input). The old sidecar does not apply.

## The DSpark drafter (`NS_DS4_DSPARK`)

As DeepSeek's reference (`inference/model.py`, `DSparkBlock` / `DSparkAttention` / `forward_spec`), in the engine:

- Loaded as a further shard, its tensors renamed (`model::dspark_name`): stage `blk.N` is block 43 + N, the globals
  `dspark.*` (main_proj, main_norm, the head's mHC and norm, the Markov head; the confidence head is not loaded).
- Every forward pass keeps the means of the 4 streams going into layers 41 and 42 and out of layer 42 for its last
  rows (`dspark_mean`, on the last GPU); after the pass `dspark_push` makes main_x = main_norm(main_proj(the three side
  by side)) for its last 128 rows, and each stage's key kv_norm(wkv(main_x)) rotated at the row's position into that
  stage's ring (its block's raw ring in the session, so checkpoints and session copies carry it).
- A draft (`dspark_draft`, after each committed token at position P): the block [token, noise x 4] at positions
  P .. P + 4 through the three stages (mHC, attention over the window's keys P - 128 .. P - 1 plus all of the block's
  keys - no causal mask - with the sinks, mHC, the stage's MoE), the head's mHC and norm into the shared output
  matrix, then row by row the Markov bias of the previous token (rank 256) added and the argmax taken.
- `step` verifies [token, drafts] in one pass (`NS_DS4_DSPARK_DRAFTS`, default 3), each kept exactly when the token
  drawn for its position is the draft (the committed text is what plain sampling gives).
- The stages' experts (MXFP4, 13.4 MB each): `NS_DS4_MTP_EXPERTS` (64) of each stage's 256 in VRAM on the last GPU,
  the most recently used; one missing is left out of that draft and read in for the next (the MTP block's scheme).

Checked on the B65 alone (2026-12-05; the experts capped at 14 GiB of VRAM and 36 GiB pinned, the rest read from
the file, so those runs' speeds are the drive's, not the engine's):

- **Exact**: the greedy text with the drafter is byte for byte the text without it (story 64 tokens and a code edit
  of a 1,770-token prompt, 3 and 4 drafts: the same md5), as `spec-check`'s multi-row passes are the one-row passes
  bit for bit (0 of 46 rows differ, max |diff| 0).
- **Acceptance** (greedy): prose (a story) 29 of 61 drafts (48%) with 3 a pass, 29 of 62 with 4; code (comment every
  function of a file: mostly copying) 48 of 51 (94%) with 3, 50 of 54 with 4. All 256 of each stage's experts in VRAM
  instead of 64 accepts the same (28 of 62, 50 of 54): the experts left out of a draft (22-38% of its picks) cost no
  acceptance, so 64 a stage stays.
- **Through the server** (`llm serve`, the drafter on): two chat turns, the second's 31 prompt tokens 23 reused from
  the live session (rule 1), drafts 7 of 9 and 8 of 10 kept.

## Parity

llama.cpp (the deepseek4 PR checkout of `~/src/llama.cpp-v4`, rebuilt for the CPU only - its SYCL build will not
start without a GPU - `reference/llama-dump/ns-dump.cpp`) runs the 0731 file on the CPU with the file mmapped: one
pass over a short prompt in ~80 s, 1,006 tokens in ~75 s, 7,928 tokens in ~6 min (16 threads, 24 GiB cap). That
gives the layer-by-layer reference the old Flash had (`nextsycl llm check`, B65 alone):

| prompt | tokens | l_last cosine (layers 10 / 20 / 30 / 40) | logits cosine | next token |
|---|---|---|---|---|
| "The capital of France is" | 5 | 0.99999 / 0.99997 / 0.99995 / 0.990 | 0.9959 | " Paris" = the reference's |
| the lighthouse log (mid.txt) | 1,006 | 0.985 / 0.886 / 0.893 / 0.917 | 0.960 | " the" = the reference's |
| a 32K needle prompt cut to ~26 KB | 7,928 | 0.9987 / 0.9933 / 0.9955 / 0.9939 | 0.9988 | "Tor" = the reference's |

Layers 0-12 agree to >= 0.9999 on every prompt. Past that the whole-tensor cosine is dominated by the rows whose
routed experts differ. 0731's routers are close to ties: the median gap between a token's 6th and 7th expert scores
(sqrt-softplus + bias) is ~0.014. Per row on the 1,006-token prompt (the reference's last 494 rows), layer 5's
experts differ from llama.cpp's in 109 rows, at a median gap of 0.005 where they differ. Layer 10's differ in 298,
at 0.011. The engine is about as far from **itself**: the same prompt in chunks of 512 instead of 4,096 (another
summation order, nothing else) picks different experts in 6 rows at layer 5 and 102 at layer 10, and its layer-20
rows are a median 0.975 from its own (58 rows under 0.9), against 0.934 from llama.cpp's (199 under 0.9). llama.cpp's
CPU path multiplies the BF16 router against BF16-rounded activations; ours is float32. On the 5-token prompt the old
Flash's check had reached 0.9999 at layer 40. 0731's residual carries much larger values from layer 34 on (max
|diff| ~2,000 at cosine 0.99), and one token's ffn_out at layer 37 swaps an expert (cosine 0.23 for that tensor).

Greedy agreement: the story prompt, 32 tokens of llama.cpp (`llama-simple`, CPU) against the engine. The first 9 are
the same ("The lantern room was a universe of its own."), then they diverge ("For Elias, the lighthouse ..."
against "Elias Thorne, keeper of the ...").

Proved: the engine reads the 0731 file as llama.cpp does (layers 0-12 at float rounding, the same next token on all
three prompts, logits 0.996-0.999 on the short and the long one). The drafter's verification is exact (above).
Not proved: that the drift past layer 12 on the repetitive 1K prompt is only near-tied routing. It is consistent with
that (the flips sit at small gaps, and the engine against itself flips a third as often), but no float64 reference
was run. The DSpark stages have no reference of their own (llama.cpp's DSpark path was not built); their 48% / 94%
acceptance is the evidence they compute what DeepSeek's reference does.

## Speed (B70 + B65)

**Not measured yet.** The engine and the memory plan are the preview's, so the preview's rows are the expectation:
tg 21.8 at 3.7K without a draft (25.6 with its MTP block), pp ~635 at 3.7K, ~870 at 128K, 943 at 256K. The runs
for 0731 need both cards under the box's lock (`gpu_lock ""`), and production held the B70 all night of 2026-12-05:
the ming3-tts audio server (2.55 GiB on GPU 0) is started again within a second of each idle exit, so the lock's
"every card under 1.5 GB" never held. The script for them is ready on hardac1: `/var/mnt/4TBSSD/v4f-work/s1.sh`
(greedy story / code with the drafter at 1-4 drafts and without, then `s2.sh`: pp / tg at the old Flash's 3.7K, 36K,
128K and 256K prompts), run as `./run.sh s1 5400 script /var/mnt/4TBSSD/v4f-work/s1.sh` in that folder.

What the drafter should buy there, from its acceptance: on code ~3.8 tokens a step with 3 drafts. On prose ~1.8. A step
is a verify pass of 4 rows (more experts than one row - V4.1's lesson) plus the three stages over 5 rows on the B65.
So code should gain clearly and prose may lose, as on V4.1. That is a guess until the rows are measured; if it holds,
the drafter goes in a `-dspark` card beside the plain ones (docs/drafters.md), not in them.

## Memory

- The model as the preview's: 6.22 GiB of dense weights over the cards (B70 2.89 + B65 3.33 in the preview's split),
  the routed experts (11,008 of them, ~7.2 MB a slot) in VRAM, then pinned host memory (the rest of what is available less 10 GiB; the
  runs here passed `--mirror-gib 38`), then the file.
- The DSpark drafter on the last card: 0.58 GiB of its dense weights (6.80 against 6.22 GiB loaded; the Markov
  matrices are float32 on the card, 0.26 GiB) and 64 of each stage's 256 MXFP4 experts (0.80 GiB a stage, 2.4 GiB),
  ~3.1 GiB that the main experts give up there (~440 of them move to pinned memory); its staging, 8 slots a stage
  (0.32 GiB pinned).
- A single-card run (B65 alone) with the default plan left under 1 GiB of the card free and its copy engine faulted
  (`Engine memory CAT error ... -ENOMEM`, 2026-12-05 00:14) while its container was capped at 56 GiB with 46 GiB of
  it pinned; recovered by the driver's engine reset. The runs after it (no container cap, `--expert-gib 14
  --mirror-gib 36`) were clean. Two cards keep the plan's own reserve.

## Cards

- `deepseek-v4-flash-0731-iq2m`: 128K, both cards and pinned memory, no draft.
- `deepseek-v4-flash-0731-iq2m-256k`: a 256K session beside a 32K one.

Both `arch: deepseek4.0731` (the 0731 prompt), the files from Unsloth's repo at fbbb5b93 (sizes and SHA-256 from
the Hub's LFS records; the files on hardac1 have those sizes). No draft card yet: it waits for the two-card rows.

## Open

- The DSpark drafter with the store-per-slot-size plan (its re-run hit a B65 engine fault under host memory pressure:
  "Speed round"); decode's remaining costs: the ALU-bound IQ expert products (B65 150 GB/s), the Q8_0 attention
  products, the swaps from pinned memory.
- The drafter's confidence head (`conf_proj`) is not loaded: every draft is verified; it could cut the drafts a step
  checks on prose.
- `forward_batch` (two sessions decoding together) does not feed the drafter's windows; a session that decoded in a
  batch drafts from stale keys until its window refills (verification stays exact).
- The other quants of the repo are not tried.

## Two-card rows (2026-12-05, B70 layers 0-24 + B65 layers 25-42, `v4f-work/s1.sh`, log `v4f-work/out/s1.log`)

Check on two cards (7,928-token reference): l_last 0.9999 / 0.9988 / 0.9931 / 0.9954 / 0.9950 at layers 0 / 10 / 20 / 30 / 40,
logits 0.9990, next token the reference's ("Tor").

Speed, plain (no draft), 128 generated (pp = prompt tok/s, tg = generation tok/s):

| prompt | pp | tg |
|---|---|---|
| 3,249 | 376.6 | 20.18 |
| 37,549 | 336.5 | 21.63 |
| 126,914 | 1029.8 | 20.12 |
| 254,821 | 675.2 | 17.31 |

DSpark drafter, 256 generated (text identical to no draft in every row - md5 equal):

| drafts | story tg (accepted) | code tg (accepted) |
|---|---|---|
| none | 23.28 | 22.21 |
| 1 | 20.47 (100/155) | 19.46 (127/128) |
| 2 | 20.31 (127/212) | 21.46 (169/173) |
| 3 | 18.70 (142/235) | 22.52 (189/196) |
| 4 | 17.28 (147/247) | 22.43 (199/218) |

The drafter does not pay on two cards: even at 94-97% acceptance on code it only ties the plain rate (the verify pass's extra
expert traffic eats the saving), and on prose it loses up to 26%. It stays off (no `-dspark` card). tg matches the preview's
plain 21.8; pp at 3K and 256K is below the preview's 2026-10 rows (635 / 943) - not tuned yet (left: why the short and 256K
prompt rows are slower than the preview's on the same engine) - answered in "Speed round" below: the B65's padded
slots and the prompt's file reads.

## Speed round (2026-12-05, B70 layers 0-24 + B65 25-42, `--mirror-gib 38`, `v4f-work/s3.sh`)

**What the profile showed.** A synced profile (`NS_PROFILE=1 NS_PROFILE_SPLIT=1`) of the 37.5K prompt put 60.7 s of
the GPUs' 93 s in "expert misses (swaps / file)" and 30.4 s in the routed experts themselves. The B65 held 302-378
experts on the file only (B70: 6-137), and a prompt pass took each one it needed into VRAM: a GPU sync, a read from
the file, and the least recently used VRAM expert dropped to the file (the host slots were full) - to be read again
the next chunk. A 4,096-token chunk routes to nearly every expert of a layer, so every chunk read ~300 experts this
way, one at a time behind a sync. Why the B65 had a file tier at all: its store's slots were all the size of its
largest layer's expert - layers 26 (IQ2_S gate / up, MXFP4 down) and 42 (MXFP4 down) at 9.4 / 8.4 MiB, against
7.2 MiB in the other 16 - so 23% of its VRAM and pinned memory held padding. The 37.5K row below 128K's (337 against
1,030) was the same thing: the g36k prompt routes more widely than the repetitive b128k one (8,534 against 4,450
experts swapped in), and the pinned / file churn dominates either way. The preview's 2026-10 rows predate the
pinned-memory cap these runs pass (the default is what is available less 10 GiB).

| change | switch | what | numerics |
|---|---|---|---|
| a store a slot size | `NS_DS4_STORES` (default on) | a GPU's experts in one store per distinct expert size (B65: 7.2 MiB x 16 layers, 9.4 MiB x 1, 8.4 MiB x 1); VRAM and pinned memory shared out in proportion to each store's bytes (`share_out`), the last GPU loaded first so the pinned share it does not need goes to the ones before. B65: 2,570 -> 3,266 experts in VRAM, 1,736 -> 1,342 pinned, 302 -> 0 on the file | none (placement only): story / code md5 equal |
| prompt passes stage file experts | `NS_DS4_STAGE` (default on) | an expert only the file holds, wanted by a prompt pass (> 8 rows), is read by threads into a pinned staging slot of its store and used from there like a host-memory one (through the copy ring): no GPU sync, no VRAM expert given up | none |
| `generate --warm` | - | the prompt read once, untimed, before the timed read (first-use costs out of the short rows) | - |

**Before / after** (B70 + B65, plain, no draft, 128 generated, `--mirror-gib 38`; before = the two-card rows above at
2efd1d92, after = `v4f-work/r9.sh` on the commit; pp = prompt tok/s, tg = generation tok/s):

| prompt | pp before | pp after | tg before | tg after |
|---|---|---|---|---|
| 3,249 (first prompt of the process) | 376.6 | 520-616 (cold, noisy) | 20.18 | 24.07 |
| 3,249 (`--warm`: read once before) | - | 661.0 | - | 23.95 |
| 37,549 | 336.5 | 1,207.7 (3.6x) | 21.63 | 23.63 |
| 126,914 | 1,029.8 | 1,201.8 | 20.12 | 21.60 |
| 254,821 | 675.2 | 1,070.4 (1.6x) | 17.31 | 20.14 |
| story (20, 256 generated) | - | - | 23.28 | 26.94 |
| code edit (1,770, 256 generated) | 124.2 | 377.7 | 22.21 | 24.72 |

Every row is above the preview's 2026-10 rows (pp ~635 / 873 / 943 at 3.7K / 128K / 256K, tg 21.8 plain).
The 37.5K row is no longer below the 128K one.

Staging alone (`NS_DS4_STORES=0`, staging on) measured pp 1,123 at 37.5K, 577 at 3K, tg 22.3-22.5. Staging also
helps decode: the prompt no longer evicts decode's hot experts to the file.

**Exactness.** The greedy story and code texts are byte for byte main's (md5 39f2842e... / 5193a9df..., 256 tokens).
`llm check` against `ref/p6k` on two cards matches main's run to every printed digit:
- logits 0.999025;
- l_last 0.99993 / 0.99875 / 0.99313 / 0.99541 / 0.99500 at layers 0 / 10 / 20 / 30 / 40;
- next token "Tor", the reference's.

Both changes move experts between tiers only; the kernels and their inputs are the same.

**The DSpark drafter with the new plan: not measured.** The first DSpark run (story, 3 drafts) stalled after its
first tokens. The B65 logged "Fault response: Unsuccessful -ENOMEM" on its compute and copy engines (07:43:31-33,
engine resets, recovered), with a host fault address. That was the same second another job's 12 GiB test container
hit its memory cgroup's OOM killer, with 6 GiB of swap in use. The B65's VRAM plan was the earlier DSpark runs'
(20.4 GiB of experts), so the cause is unproved. Re-run it on a quiet box before a `-dspark` card.

**Measured and not kept** (B70 + B65, the two changes above in):

- **The layer split** (`NS_SPLIT`): 23 / 24 / 25 / 26 layers on the B70 give tg 23.4-24.0 at 3K (flat), pp at 37.5K
  1,043 / 1,079 / 1,206 / 1,215. 25 (the default) stays; the greedy story text changes with the split (card-dependent
  library kernels), the code text does not.
- **6,144-token prompt chunks** (`NS_PREFILL_CHUNK`): pp at 37.5K 1,203 against 1,206. The bigger arena costs ~300
  experts of VRAM a card.
- **More prefetch** (`NS_PREFETCH=16 NS_PREFETCH_P=0.4`): tg 23.8 against 24.1.
- **q_b / o_b through the silo's multi-matrix kernel at decode**: story tg 26.6 / 27.0 against 26.7 - noise - and
  the text changes (another sum order). `llm kernels` agrees: the shared Q8_0 product reads q_b at 570 GB/s on the
  B70 (multi 541), 394 on the B65 (multi 308). Removed.
- **A swapped-in expert's gate | up before its down has landed** (decode's multi path, as the grouped one does):
  story tg 26.8 / 27.1 against 27.0 / 27.0. Removed.
- **The multi-expert kernels' work-group count** (`NS_DS4_MULTI_GROUPS`, `llm kernels`, layer 5's 6 experts): the
  B65 at 256 groups gate | up 154 / down 113 us against 172 / 128 at the default 1,024, the B70 best at 512 (80 / 58
  against 83 / 61). That is ~0.6 ms of a ~41 ms token (~1.5%), within run-to-run noise. Not made into a B65 variant.
- **Routing on the card** (deepseek41's `NS_DS41_GPU_ROUTE`, +2-6% there): not ported. The GPU-stamp profile shows
  the host's turn is mostly hidden behind the shared expert, which is queued before the router's logits are read.
  ds41 also found the GPU's sqrt-softplus changes the text at near ties.

**Where a decode token goes now** (B70 + B65, 3K, `NS_PROFILE=gpu`, ms a token, the stamps' overhead included):

| part | ms |
|---|---|
| routed experts: gate / up products | 5.5 |
| routed experts: down products | 3.8 |
| routed experts: waiting for swaps from pinned memory | 4.7 |
| attention: q_b / o_a / o_b (Q8_0) | 5.2 / 3.8 / 3.4 |
| attention: attend, projections, indexer | 3.4, 2.7, 2.0 |
| shared expert, mHC | 2.9, 1.9 |

The IQ2_XXS / IQ3_XXS products are ALU-bound (`llm kernels`): 310 GB/s on the B70 and 150 GB/s on the B65, so the
B65's 18 layers take more expert time than the B70's 25.

The swaps are ~12 experts a token over PCIe. The B70 keeps 49% of its experts in pinned memory and the B65 29%; a
VRAM expert slot is worth more there than any kernel change measured.

A first prompt in a process is noisy: 3K cold 418-616 tok/s over six identical runs. Warm, the same prompt reads at
663 (`--warm`). That points to first-use costs in oneMKL's GEMM plans.

## VRAM slots and swaps (2026-12-10, B70 layers 0-24 + B65 25-42, `--mirror-gib 38`, no draft)

The goal was more VRAM expert slots (the 2026-12-09 review's item 3: "4.7 ms of a ~41 ms token waits for swaps"). The
slots are not there to take; the swaps' own cost was. Runs: `generate --temp 0 --ignore-eos --no-mtp`, both cards
under the box's per-card locks, a fresh process a run, configurations interleaved a round each; scripts and logs in
`/var/mnt/4TBSSD/ds4w` on hardac1 (`run.sh`, `out/summary.txt`).

**Where VRAM goes** (`NS_DS4_MEMLOG=1`; both cards report 31.89 GiB): the B70 3.45 GiB of weights and 3,265 experts
(22.9 GiB) plus 378 more in the lent big arena at decode; the B65 2.77 GiB and 3,283 experts plus 378. After load
2.08 / 2.05 GiB are free, at decode 1.87 / 1.87 GiB. With the 1.5 GiB floor this box keeps, ~0.37 GiB a card (~50
slots) could still be taken. The DSpark towers are not loaded with the drafter off (no draft card), the arena is
already lent to the store between prompt chunks, and the attention reserve at the bench's contexts is 0.1-0.6 GiB.
An offline LRU replay of a decode trace (`NS_DS4_ROUTE_LOG`, 255 tokens at 3K) puts the value of a slot at
~0.0019 swaps a token on the B70 (+140 slots: 7.51 -> 7.25 swaps a token; +1,120: 5.11). 50 slots are ~0.1 swaps a
token, ~0.05 ms. Not worth a reserve below the floor.

**What a swap cost.** A swap into a full store copied the victim down to pinned memory, then the wanted expert up
into its slot, the copy up ordered after the copy down (one slot), both on the decode's critical path: two 7.2 MiB
transfers back to back for each one needed.

**The change: slots emptied ahead (`NS_DS4_CLEAN=K`, default 16, 0 = off).** After a decode layer's swaps, each store
copies its least recently used experts down until K of its usable VRAM slots are empty. The copies run on the copy
engine while the GPU computes the layer; the next swap that lands in an empty slot is one copy up. Each store gets K
more pinned slots for the experts copied down. The copies are the ones the swaps would have made, only earlier: the
experts and the kernels are the same, so the numbers are too.

GPU stamps (`NS_PROFILE=gpu`, 256 generated at 3K, both cards summed): "experts: waiting for swaps" 2.63 -> 1.02 ms a
token. The swaps a token are the same (1,677 vs 1,697 in 256 tokens; K fewer resident experts a store).

| prompt | runs | pp main | pp K=16 | tg main | tg K=16 |
|---|---|---|---|---|---|
| 3,249 (`--warm`, 256 generated) | 3+3+2 | 664-667 | 664-667 | 24.83 / 24.87 / 24.75; 24.86 / 24.72 / 24.89; 24.88 / 24.81 | 25.77 / 25.62 / 25.65; 25.74 / 25.62 / 25.72; 25.52 (default build) |
| 126,914 (128 generated) | 3 | 1,218.8 / 1,197.8 / 1,218.7 | 1,224.0 / 1,224.3 / 1,219.0 | 21.59 / 21.71 / 21.74 | 22.46 / 22.60 / 22.55 |
| 254,821 (128 generated) | 1 | 1,076.2 | 1,074.8 | 20.12 | 20.97 |

tg +3.5% at 3K (24.8 -> 25.7), +4.0% at 127K (21.7 -> 22.5), +4.2% at 255K (one run); pp unchanged (the prompt
passes do not empty slots). K = 8: 25.64 / 25.53 / 25.20; K = 24: 25.58 / 25.70 / 25.62; K = 32: 25.48 / 25.57 /
25.60 (3K). `NS_DS4_CLEAN=0` on the new build: 24.84 / 24.99, main's rate.

**Exactness.** Greedy ids md5-identical to main in every run: 3K 256 tokens `6e852a3b`, 3K 128 tokens `4086dd5d`,
127K `06c78d5e`, 255K `6d519c7e`. `llm check` against a new llama.cpp CPU reference of the lighthouse log (`mid.txt`,
1,006 tokens, `ds4w/ref/mid`, l_last of every layer + the head; llama.cpp-v4 built for the CPU only in `ds4w/llcpu`):
main's and K=16's outputs are the same line for line but the timing line (next token 270 " the", the reference's).

**Measured and not kept:**

- **Pinned copies kept** (`NS_DS4_KEEP`, removed): an expert swapped up kept its pinned slot while pinned memory had
  room, so giving it up later needed no copy down; the B70 took its whole pinned share (+843 slots, 6 GiB more host
  memory: MemAvailable 24 -> 17 GiB in the run). tg 25.12 / 25.33 / 25.10 at 3K (+1.4%); with K=16 on top 24.91 /
  25.02 / 25.13, below K=16 alone. Only ~30% of the B70's evictions found a kept copy (756 of ~2,500; 1,721 copies
  taken back for room).
- **More VRAM slots**: ~0.37 GiB a card above the 1.5 GiB floor; worth ~0.05 ms a token by the replay above. Not built.
- **The shared expert before the router readback** (the ling3 / ds2 item): already so here. `moe` starts the logits'
  copy down, queues the shared expert, then waits; the host's pick (0.2 s over 11,000 layer passes, ~18 us each)
  hides behind the shared expert (4.8 ms a token, ~0.11 ms a layer). Nothing to add.

One run of main at 127K hung after load (2026-12-10 02:48: "Fault response: Unsuccessful -ENOMEM" from the xe driver
on a host address) the second another job's capped container hit its memory cgroup's OOM killer with the box
swapping - the same signature as the DSpark stall in "Speed round". The rerun was clean. Host memory pressure from
other jobs, not this engine's plan, is the likeliest cause; it is not proved.
