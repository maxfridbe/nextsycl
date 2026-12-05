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

- The speed rows on B70 + B65 and the drafter's pay-off (above); then a draft card if it pays, and the tuning pass
  (docs/strategy.md: profile a decode step first).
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
prompt rows are slower than the preview's on the same engine).
