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

RESULTS_DSPARK

## Parity

PARITY

## Speed (B70 + B65)

SPEED

## Memory

MEMORY

## Cards

CARDS

## Open

OPEN
