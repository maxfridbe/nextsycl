# Checking it

[← nextsycl](../README.md)

- `nextsycl check <model> <dump dir>`: the forward pass against a llama.cpp dump (`reference/llama-dump`), every
  step compared by cosine, the next token and the top logits.
- `nextsycl batch-check <model> [--prompts "a|b"] [--n N]`: conversations decoded together against each decoded
  alone - the same greedy tokens, the logits exactly equal - and the speed of both.
- `nextsycl llm pair-check <deepseek41 model> --prompt-file A --prompt-file-b B --max N [--max-b M] --mode pair|batch|seq
  [--first b] [--ignore-eos] [--cancel-a K | --fail-a K] [--restart] --out PREFIX`: speed round 8's pilot (DeepSeek-V4.1 on
  two cards, docs/ports/deepseek41-1214.md): two greedy conversations, prompts read one after the other, then decoded pipelined
  over the cards (`pair`) or the same jobs serially (`batch`: `forward_batch`, both a step at a time; `seq`: one after the
  other as `generate`); each conversation's text as `generate` prints it (its md5 the solo run's), ids, commit times, the
  passes' stage times, free VRAM (under `--min-free-gib`, 1.5: aborted). Nothing else reaches the pilot.
- `nextsycl spec-check <model> --prompt-file F [--rows 2..5]`: verify passes against one-token decode - must stay
  0 difference (greedy output with MTP equals greedy output without); `--layers [--at N] [--row k]` compares every
  named step of one row against a one-token pass, to find where they part. Check a long prompt too (past 2,048
  tokens the indexer runs: the 3-row drift it found lived there).
- `nextsycl llm bench --needle [--sizes 32768,131072,250000] [--depths 10,50,90]`: a passphrase placed at each depth of
  a long document, asked for at the end - can the running server find it (its context must hold the size).
- `nextsycl llm quality MODEL REF.safetensors --out F.tsv [--max-ctx 5120] [--every K] [--from J] [--rows 8]`: a model's distance
  from its full-precision original on conversations the original wrote (Basalt's quality-suite reference files: each
  generated token's 256 likeliest log-probabilities): KLD, top-1 agreement and the perplexity ratio by kind of
  conversation, error bars over conversations. The rows scored run as generation's few-row passes (`--rows` at a time), the rest
  as prompt passes. `nextsycl llm quality --pair A.tsv B.tsv`: two models on the same rows, their difference with its error
  (a run in parts: `A1.tsv,A2.tsv`). Read two models with the same tool on the same rows, never against a figure measured elsewhere.
- `nextsycl llm kernels PACK.basalt`: an NVFP4 pack's silo (Qwen4-35B-A3B's, docs/ports/qwen4-nvfp4.md; Muse Glimmer 1.5's,
  docs/ports/muse-glimmer-1.5-nvfp4.md) against plain decodes and float32 products: repacking bit for bit, errors, a row's result alone
  against the same row in a wider pass, times.
- `NS_PROFILE=1 nextsycl llm generate ...`: seconds per section, the GPU synced at each boundary; `NS_PROFILE=gpu`: device
  timestamps instead (no syncs - the honest view of decode, where sections are tens of microseconds).
- `NS_PIPE_TRACE=1`: each pipeline stage's time a chunk and the GPUs' free VRAM; `NS_VRAM_GUARD_GIB=G`: a prompt read
  stops with an error before a GPU has less than G free.
- Switches for A/B measurements: `NS_DENSE_F16=0`, `NS_PROMPT_F16_MIN`, `NS_PREFILL_CHUNK`, `NS_HC_FUSED=0`,
  `NS_DECODE_LANES`, `NS_DECODE_DIRECT=1`, `NS_ARENA_MIB`, `NS_PREFETCH`, `NS_LEND=0`, `NS_SPLIT`, `NS_PIPELINE=0`,
  `NS_FUSED_MAX`, `NS_FUSED_DOWN_MAX`, `NS_ESIMD_MAX` (0 = off), `NS_KDA_COLS`, `NS_KV=f16`, `NS_MLA_DEC=0`,
  `NS_SPEC_SAMPLING=0`, `NS_SPEC_DRAFT_TEMP`, `NS_DRAFTS=2`, `NS_NGRAM=K`, `NS_EXPERT_PROFILE`, and
  `NS_FREE_MISSES=1` (wrong output: the speed decode would have with no expert copies).
- `tests/api/`: whole jobs through the front door's API alone, each a worked example and a test of it
  (`kaiju_lighthouse.py`: a painting into a 30 s film with sound, three chained clips joined with ffmpeg).
- `reference/`: the offline studies and microbenchmarks - `expert-cache/` (cache, prefetch, pinning and split
  simulations on decode traces), `expand.cpp`, `esimd-fused.cpp`, `esimd-down.cpp` (the expert kernels alone),
  `mmvq-bw.cpp` (a decode product's bandwidth), `cpu-expert/` (an expert computed on the CPU), `profile/`.
