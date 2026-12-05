# DeepSeek-V4.1-Flash-1017 (Unsloth GGUFs): port notes

The same engine as the [VQ file's](deepseek41.md) (`llm/deepseek41`, silo `kernels/llm/deepseek41/silo`), reading the
llama.cpp form of the model ([llama.cpp PR 30817](https://github.com/ggml-org/llama.cpp/pull/30817), architecture
`deepseek41`) as Unsloth publishes it. Cards: `deepseek-v4.1-flash-iq2xxs` and `deepseek-v4.1-flash-iq2xxs-fast` (the main ones); the
[other quants](#other-quants) `deepseek-v4.1-flash-q2kxl`, `-q2kxl-fast`, `deepseek-v4.1-flash-iq1m`, `-iq1m-fast`
(experimental) and `deepseek-v4.1-flash-q3kxl`.

## Why

The VQ file (experts at ~1.6 bits) degraded on long answers: a story's unique-word ratio fell from 0.6 to 0.2 over the
first ~2,000 tokens and a chat looped at ~7,300 tokens, at temperature 0.6 as at 1.0. The sampler (it draws only inside the
nucleus), the decode path against the prompt path (cosine 0.9965 at 7.3K tokens, the same top token) and the old V4's
clean 4,100-word story on the same prompt pointed at the quantization. Unsloth's UD-Q3_K_XL (DeepSeek's own MXFP4
experts in most layers) wrote a clean 2,903-word story, UD-IQ2_XXS a clean 12,000-token novel (5-gram repeats <= 0.02,
unique-word ratio 0.41-0.59 throughout). The VQ file was removed from the box; its card stays.

## The form

- Metadata: `deepseek41.*` (`ple.*` for the Engram's constants, `dspark.*`, `indexer.*`), a token-type table (the VQ file
  had none).
- Tensors: merged `ffn_{gate,up,down}_exps` [384, rows, cols] in a ggml row type that varies by layer (UD-IQ2_XXS: IQ1_S,
  IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q2_K; UD-Q3_K_XL: mostly MXFP4, Q3_K, IQ3_S, IQ3_XXS, IQ2_S), attention and the shared
  expert in Q8_0 / Q6_K / Q5_K / BF16, `engram_gate` (the product of the VQ file's q and k) and `engram_kv`.
- The Engram's table is a tensor of the last shard, `per_layer_token_embd.weight` [768,022,850 rows, 256] in MXFP8 /
  Q5_K / Q6_K / IQ4_NL (126-189 GB), read a row at a time like the safetensors shards.
- The DSpark drafter is a file of its own (`dspark-*.gguf`, architecture `dflash`), loaded with its tensors renamed to the
  towers' (`Gguf::open_with_map`, `model::dflash_name`); `NS_DS41_MTP=1`.

## Kernels (`kernels/llm/deepseek41/silo/std.cpp`)

One scheme for every ggml type: a 256-value block is 32 groups of 8 values, a function per type makes group g (scales,
signs and grid read for that group alone); the decode product is a sub-group a row, lane g the block's group g, float32
activations; the expansion (for prompts) a work-item a group. Types: MXFP4, Q2_K, Q3_K, Q5_K, Q6_K, Q8_0, IQ1_S,
IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S. The grids are staged in local memory by each work-group. Checked **bit-exact
against ggml's own `dequantize_row_*`** (a C harness built from `ggml-quants.c`; `nextsycl llm kernels <gguf>` with
`NS_DS41_STD_DIR`), expansions and decode products, on real experts of every type in both files.

## Speed (B70 + B65, the files on the 4 TB NVMe, IQ2_XXS; experts 146 GiB against ~85 GiB resident)

| | exact | `-fast` |
|---|---|---|
| tg, sustained (prose, a warm expert cache) | ~14 tok/s | ~25 tok/s (25.3 over 12,000 tokens, 2026-10-22) |
| tg, 512 tokens after a short prose prompt (medians of 3, 2026-10-22) | 12.7 tok/s | 21.4 tok/s |
| tg, the first 256-1,024 tokens after a 2.5K-140K technical prompt | 7-9 tok/s | 11-13 tok/s |
| pp, 580 tokens | 12.6 s (46 tok/s) | 6.3 s (92 tok/s) |
| pp, 2,561 tokens | 133 tok/s | 166 tok/s |
| pp, 9,901 tokens | 392 tok/s | 425 tok/s |
| pp, 25,142 tokens | 470 tok/s | 445 tok/s |
| pp, 139,561 tokens | 448-473 tok/s | 474 tok/s |
| quality: perplexity of two prose texts (exact 3.42 / 3.91) | - | 3.60 / 4.02 (+3-5%) |

By prompt length, with the machine and silo: [the ladder](../ladders/deepseek-v4.1-flash-iq2xxs_ladder_stats.md).

**Where the time goes** (`NS_PROFILE=1`, a device-time trace): per decode token ~41 ms of GPU kernels (dense Q8_0 / Q6_K
~16, expert products ~13, attention 2, the rest small ones) and, without the cold-expert skip, ~22 ms waiting on ~6 cold
experts read from the file (3.7 ms each, three slabs in parallel). A prompt touches nearly every expert of every layer
(even 100 tokens reach ~80%), so its time is the non-resident experts' bytes over the drive's ~5 GB/s (2,561 tokens:
72 GB in 14.4 s).

## What helped

- Read-ahead on 16 reader threads, a job a slab (Q3_K_XL tg 2.7 -> 4.4 tok/s); speculating only on guesses likely
  enough (`NS_DS41_FILE_AHEAD_P` 0.2 against the guess's *measured* hit rates, which were half the table inherited from
  other models': tg 8.7 -> 14 tok/s).
- Prompt chunks of 16384 (the card's setting; `NS_PREFILL_CHUNK`, to 32768): each chunk re-reads every non-resident
  expert, so pp at 10K tokens went 258 -> 391 tok/s and at 24K 311 -> 470; short prompts lose ~8% (fewer resident experts).
  Per-expert asynchronous file reads and, for passes of 4096+ tokens, the next layer's cold experts read while this one
  computes (below that the early reads only contend).
- The expert profile (`NS_EXPERT_PROFILE`; `generate` loads and saves it too): VRAM filled with the experts used most.

## The fast setting (approximations, off by default, on in the `-fast` card)

- `NS_DS41_COLD_SKIP=0.2`: decode leaves out a routed expert held by neither VRAM nor pinned memory whose share of the
  layer's routing weight is under 0.2 (75% of cold experts are under 0.15). tg 12.5 -> 18 tok/s, perplexity +1.8%.
  Rescaling the kept weights (`NS_DS41_COLD_RENORM`) made it worse; 0.4 is a cliff (+11%).
- `NS_DS41_DENSE_Q4K=1`: attention's and the shared expert's Q8_0 / Q6_K weights requantized to q4_K at load (ggml's
  `quantize_row_q4_K_ref` algorithm, ~20 s more at load): half the bytes a token reads and the fused q4_K kernels
  apply. +1.7% perplexity, tg ~+2 tok/s.
- `NS_DS41_COLD_SKIP_PROMPT=0.3` (<= 8 tokens an expert): the same for prompt passes. A secret code buried in a 10K
  prompt is still found with 0.5 / 16 and the fast decode settings together.

## Tried, no gain

The DSpark drafter (55% of drafts accepted, but a verify pass touches twice the experts and the towers take 6.7 GB of
VRAM: tg 5.5 against 10 tok/s, then 15.5-16.3 against 18.3 even with cheap cold reads); O_DIRECT reads (one cold expert
3.7 -> 2.5 ms, but decode loses the page cache's hits on repeating cold experts: tg 13.6 -> 12.7; `NS_DS41_ODIRECT`);
more reader threads, more pinned memory, a smaller VRAM reserve, prefetch thresholds (all within the run-to-run noise
of +-5%); an LRU pinned host tier (`NS_DS41_HOST_LRU`: tg 12.2 against 12.9 tok/s over 1,024 tokens); the grouped `o_a` in one launch (98 against 138 us alone, no gain end to end); unrolling the expert kernel
over blocks (register spills).

## Speed round (2026-12-05: the host tier, the page cache and the second drive)

Harness: `nextsycl llm generate <IQ2_XXS> --ctx 131072 --gpu 0,1 --ignore-eos --max 256`, greedy, the exact card's
settings (`NS_DS41_FREE_GIB=1.5 NS_PREFILL_CHUNK=16384 NS_DS41_PIN_GIB=34`, the production expert profile copied), a
fresh process a run, B70 layers 0-23 + B65 24-39. Prompts: the 3,249-token document ("g3k", unseen by the profile) and
the 1,770-token code edit. Build copy `/var/mnt/4TBSSD/nscopy-ds41s`, logs `/var/mnt/4TBSSD/ds41s-work/out/`.
pp = prompt tokens/s, tg = generated tokens/s. Run-to-run noise ~3-5%; the first exact run of the day read 6.0 tg on a
page cache full of other files, so "decode file reads" (a count, the same in every run of one setting) is the steadier
measure.

**Where a decode token went** (exact, g3k, `NS_PROFILE=1`: a GPU sync around each section, ms a token):

| part | before (34 GiB pinned, profile-fixed host tier, buffered reads) | after (below) |
|---|---:|---:|
| expert misses (file reads the layer waits for) | 70.6 | 38.9 |
| expert products (+ the copies up they wait for) | 36.6 | 14.6 |
| attention (q_a / kv / q_b / o_a / o_b products, attend 7.8, indexer 1.6, compressor 0.6) | 28.8 | 28.6 |
| mHC halves | 4.1 | 6.8 |
| Engram (rows + wait) | 1.8 | 1.9 |
| decode file reads a token | 34.6 | 26.3 |

The prompt: 14.1 of its 17.6 s in the routed experts (`experts: prompt products`), nearly all of it reading the ~6,000
experts only the file holds (64% of the 146 GiB: VRAM holds ~22 GiB of experts a card during decode, pinned memory 34 GiB,
the rest is the drive); attention and the indexer are small at 3K.

Why the misses were so many: the pinned tier was the profile's set, fixed (a VRAM expert moved down only into a free
host slot, else dropped), so an unseen prompt's hot experts that the profile did not rank came from the file again and
again; and the page cache, the only tier that followed the text, held duplicates of experts already in VRAM or pinned
memory.

| change | switch (cards) | what | exact text |
|---|---|---|---|
| the pinned tier an LRU, decode reads past the page cache | `NS_DS41_HOST_LRU=1 NS_DS41_ODIRECT=1` (existing switches, now on in the three IQ2_XXS cards) | VRAM's victims kept in pinned memory (its least recent given back to the file); the RAM the page cache used for duplicate experts is no longer spent | same md5 (placement only) |
| a second drive | `NS_DS41_REPLICA=<the 4 TB copy of shards 2-5> NS_DS41_REPLICA_SHARE=30` | 30% of the experts (by offset) read from the copy on the P310 beside the system NVMe; with O_DIRECT both drives read at once (buffered, the copy measured slower: the page cache split in two) | same md5 |

| | before | LRU + O_DIRECT | + replica 30% |
|---|---|---|---|
| exact, g3k: pp / tg | 182.6-186.4 / 8.0-8.1 (6.0 cold) | 186-194 / 11.15-11.28 | **221.5 / 12.27-12.30** (two runs); chunk 8192: 236.1 / 13.07 |
| exact, code: pp / tg | 125.8 / 8.70 | - | **139.7 / 12.32** |
| fast, g3k: pp / tg | 245.5-255.9 / 17.4-18.3 | 289.4 / 19.39 | **323.8 / 21.08** |
| decode file reads (exact g3k, 256 tokens) | 8,846 | 6,742 | 6,742 |

The fast card's text changes with the placement (which cold experts it leaves out depends on what is resident); the exact
cards' does not.

**Prompt chunks: 16384 -> 8192 in the cards.** The planner holds a pass's buffers and its arena back from the expert stores
(at 16384: 6.25 + 8 GiB a card, of which decode borrows only part back), so a big chunk costs decode VRAM experts. With the
settings above (exact):

| `NS_PREFILL_CHUNK` | 3K document pp / tg | decode file reads (3K, 256) | 26K prompt pp / tg |
|---|---|---:|---|
| 4096 | 243.7 / 13.85 | 3,878 | 350.2 / 11.92 |
| **8192 (the cards now)** | **236.1 / 13.07** | 4,623 | **479.4 / 10.64** |
| 16384 (before) | 205.5-221.5 / 11.95-12.30 | 6,746 | 554.5-559.0 / 9.55-9.62 |

8192 trades 14% of pp past 16K tokens for +6-11% tg and +7-15% pp on short prompts. A prompt of one chunk either way gives
the same text (the 3K document's md5 is equal at all three); a longer one is summed in other chunks, so its greedy text
can change (the 26K prompt's did), as with any chunk size.

**Measured and not kept** (all on the LRU + O_DIRECT setting unless said):

- More pinned memory: 36 GiB tg 11.57 (MemAvailable's low 10 GB), 38 GiB 11.69 (low 8 GB: the box's floor), 44 GiB 12.01
  (low ~3 GB: not allowed); +2-4%, within noise up to 36. The card stays at 34 (low 12-13 GB).
- Expert reads in 1 MiB pieces, each its own read in flight (a switch tried, then removed): 11.35 against 11.15-11.28.
- The lent slots' experts kept in the LRU tier over a prompt pass and refilled at decode, and a prompt pass taking back only
  the lent slots its arena needs (both tried, then removed): decode file reads 6,746 against 6,742 - the lent slots are not
  where the misses come from.
- Read-ahead: a lower bar (`NS_DS41_FILE_AHEAD_P=0.25`) 10.39, two layers further (`NS_DS41_FILE_AHEAD_FAR=2`) 7.25: the
  drive is the limit, so wasted guesses cost the reads that matter.
- The replica at 20% or 45% (10.57, 11.98) and buffered (5.29): 30% kept.
- `SYCL_UR_USE_LEVEL_ZERO_V2=1`: 8.79 against 8.12-8.86 (noise).

**What is slow now** (exact, ~81 ms a token at tg 12.3): the drive (26 file experts a token, ~40 ms; the drives give
~3-4 GB/s to 3-MB random reads), the dense attention products in Q8_0 (~18 ms: the fast card's q4_K halves them), attend
(~8 ms, 3 launches a layer), the host-tier copies up (~27 a token over PCIe). The next steps for the misses: the prompt's
routing put into the host tier (its file experts pass through pinned staging anyway) so decode after an unseen prompt
starts warm; a third copy / a faster drive for the shards.

## Speed round 2 (2026-12-05: the chunk trade, decode's warm-up, the dense products)

Same harness as above (exact card settings, g3k = the 3,249-token document, 256 tokens; g26k = 25,964 tokens, 128).
New measure: **decode's file reads by 32 steps** (the report's `[decode's file reads by 32 steps: ...]`). The round-1
"decode file reads" count also held the prompt pass's own staged reads (the experts past the pinned prompt slots: ~660
at 8K chunks, ~1,900 at 16K for g3k), so it overstated decode's and the chunk gap; the trace counts decode alone.

**Where decode's reads are** (8K chunks, the round-1 card): 1005 1125 599 276 393 261 152 170 - nearly half in the
first 64 tokens, ~5 a token at the end. Decode after an unseen prompt is a warm-up of the expert tiers, not a steady
miss rate.

**The chunk trade (target 1), why 16K cost decode:** the big arena (8 GiB a card at 16K) was lent to the largest store
alone (layers 10-19 on the B70 held ~150 VRAM experts a layer, the others ~65); every prompt pass over ~1,000 tokens took
all of it back plus the whole passes' reserve (5.5-5.9 GiB a card), so decode began with ~1,500 empty VRAM slots a card
(8K: ~770), and the lent slots were empty at load anyway.

| change | switch | decode reads (g3k, trace sum) |
|---|---|---:|
| 8K chunks, the round-1 card | - | 3,981 |
| 16K, before | `NS_DS41_LEND_SPREAD=0 NS_DS41_TAKE_PART=0` | ~4,850 (round 1's 6,746 less ~1,900 prompt reads; not traced) |
| 16K, the arena lent to every store by its VRAM bytes | `NS_DS41_LEND_SPREAD` (default 1) | 4,411 |
| 16K, + a pass takes back only the lent slots under the arena part it needs (t MiB + 256 MiB, the stores' lent regions in arena order) and only the reserve buffers the free memory is short by (largest store first), + the lent slots filled from the profile at load | `NS_DS41_TAKE_PART` (default 1), `NS_DS41_FILL_LENT=1` (cards) | **4,113** |
| 8K with the same | | 3,818 |

g26k at 16K with the new path: **pp 589.4** (8K card 479.4, 16K before 554.5-559.0), tg 10.42 (8K 10.64, 16K before
9.62); md5 b127a043 = the 16K run's before (exact). g3k md5 986528b9 in every run. The cards go back to 16K chunks with
`NS_DS41_FILL_LENT=1`: long prompts +23% pp against the 8K card, short-prompt decode reads +3% (4,113 against 3,981).
Load: ~20 s against ~13 s (the lent slots read at load).
Back to back on a quiet box (g3k, 256): the round-1 card (8K) **pp 259.6 / tg 13.42**, the new card (16K) **pp 238.5 /
tg 13.20**, same md5. So the trade is now: long prompts +23% pp, short prompts -8% pp and -1.6% tg (the prompt pass at
16K holds fewer VRAM experts - the load reserves the bigger pass - and reads ~1,200 more from the drive). In a served process the partial take-back matters more than in
these fresh-process runs: a short prompt no longer throws away the lent slots' decode-warm experts.

**Seeding decode from the prompt's routing (target 2), measured and removed:** at decode's first step the empty VRAM slots
were filled with the experts the prompt's last 1,024 tokens routed to most. From the pinned host tier only (1,579 + 1,123
copies, 0.01 s): decode reads unchanged (1351 1198 603 278 400 230 157 178) - host-tier hits were never file reads, so
moving them up saves PCIe copies, not drive reads. Also from the file (600 a card, 0.7-0.9 s): decode reads 4,411 ->
3,784, but 1,200 reads to seed them - a net loss, tg unchanged. The prompt's routing predicts decode's experts at ~50%,
not well enough to pay a read ahead of need.

**The dense products (target 3), measured and not kept.** `NS_PROFILE` now times them apart (ms a token, 128 tokens,
a GPU sync around each): o_a 7.7, q_b 6.1, o_b 4.7, q_a + kv 2.1; attend 11.2. Three exact rewrites (each g3k md5
052a1466 at 128 tokens, the same as without) moved none of them:
- a silo copy of the shared Q8_0 kernel (Strata's wide32: the same per-lane order and xor tree) with 4 of a lane's blocks
  loaded before they are summed, and q_a | kv in one launch with one quantization: q_b 6.21, o_b 4.86, q_a + kv 2.11;
- o_a's std kernel with 2 blocks loaded ahead (`NS_DS41_STD_KU=2`): 7.68;
- o_a's std kernel at 4 rows a sub-group (x read once for 4 rows): 7.97.
Neither more loads in flight nor less activation traffic moves them, so at one decode row these are not bandwidth- or
latency-of-load-bound kernels; the per-section numbers are largely the launch and sync around ~7 to ~36 MB of
weights a product. The lever left there is fewer launches (a recorded graph of the attention half, as Qwen4's), not kernel tuning.

## Speed round 3 (2026-12-05: a device trace instead of the synced profile, fewer launches)

Same harness (exact card settings, g3k 256 tokens; runner `run3.sh` / `g3.sh` in `ds41s-work`, which waits for the H3
agent's `refctl-*` containers to be gone). New measures: **unitrace** device traces (`UT=... g3.sh`: `-d` per-kernel
device time, `--chrome-device-logging` the timeline; `tl.py` / `tl2.py` / `tl3.py` read them) and **decode's ms a token by
32 steps** (the report's new `[decode's ms a token by 32 steps: ...]`, beside the file reads by 32 steps): the warm-up
windows swing with the page cache (the first 116-194 ms), the later ones repeat to ~1%.

**What the synced profile got wrong.** `NS_PROFILE=1` syncs the GPU around each section, so a section's time includes a
sync and the launch latency after it: "mHC halves 5-21 ms" is ~1.8 ms of device time a token (`ns_ds41_hc_pre_in`: 7 +
16 us a half, 80 halves); "attention ~37 ms synced" is ~16 ms on the device. Device time a decode token (3K, B70 + B65):
dense Q8_0 / Q6_K products ~16 ms, routed experts (RunK) ~12, the split attention ~3.6, the routers (f32 gemv) 1.3, route1
0.8, mHC 1.8, Q8_1 quantizations 1.35 (600 launches). Steady decode is ~53 ms a token (tokens 224-256), of which the cards
compute ~35; the rest is the drive and the host tier's copies (10 MB an expert at 28 GB/s, ~350 us each, both ways: every
expert copied up pushes a VRAM victim down to the LRU tier) and the hand-over between the cards.

**The launch gaps.** In the timeline a clean decode layer on the B70 was ~820 us of kernels and ~300 us of gaps, almost
all ~13 us gaps in two stretches where the kernels are shorter than the host's launch: from the experts' combine to q_b
(combine, hc_post, the two mHC launches, two quantize + q80 pairs, rms_norm, kv_post, quantize) and o_a's tail (8 x
quantize + q80 and two permutes). Fused in the silo, each the plain kernels' statements and work-group shapes (`NS_DS41_FUSE`,
`NS_DS41_ATT_FUSE`, both default 1):

| change | where | launches a layer | exact |
|---|---|---|---|
| Q8_0 products in one launch over one quantization: q_a + kv, shared gate + up, o_a's 8 groups (one row: the groups are consecutive slices of att's row, so one quantization and no permutes) | `fuse.cpp` `ns_ds41_q80_multi` (qwen4's q80_multi with an input a matrix) | -20 | md5 986528b9 |
| q_a's norm + its Q8_1 for q_b + kv_post in one launch | `k41.cpp` `ns_ds41_qkv_post` | -2 | same |
| the attention's residual update (hc_post) inside the FFN half's first mHC launch | `k41.cpp` `ns_ds41_hc_post_pre_in` | -1 | same |
| q's rotation + fp16 copy, and the merge + att_post (rotation back, E4M3) of the split attention | `attn.cpp` `ns_ds41_attend_dec` | -2 | same |

A clean layer after: ~790 us of kernels, ~125-150 us of gaps (54 -> 33 kernels a clean layer). End to end it pays
less than the gaps suggest: the host waits on the routers' logits as long as before (12.0 s over the run either way) -
decode is bound by the expert waits and the products behind them, not by the launches.

| exact, g3k 256 (same build, same lock window) | pp | tg | ms a token by 32 steps |
|---|---|---|---|
| `NS_DS41_FUSE=0 NS_DS41_ATT_FUSE=0` | 242.2 | 13.24 | 118.0 103.6 75.8 59.7 71.3 63.9 58.2 53.8 |
| the round's defaults | 241.5 / 221.3 | 13.40 / 13.35 | 116.5 103.4 74.3 58.7 70.8 62.8 57.1 53.2 |

So ~1-2% in steady decode (0.5-1.5 ms a token); main's build in other windows read tg 11.70-13.26 (the warm-up's swing). The
code prompt (1,770 tokens): md5 e33f0bf8 on both builds.

**Measured and not kept:** route1 on a work-group of the layer's experts instead of 1,024 items (exact): no change (53.3
against 53.1 ms at the end).

**Graphs (target 1), not built, with the numbers why:** what a recorded graph removes is the host-launch gaps, now ~4-6 ms
a token over both cards in the last third of the run (B70 ~92 ms of <50-us gaps in 2 s, B65 ~77 ms), and the round's 6 ms
of removed gaps bought ~1 ms. The stretches are also position-dependent (kv_post, the compressor every ratio-th token, the
indexer's sizes, the attention's split count from the context) and the run_layers buffers (ws, the stream ring) are
allocated a pass, so a graph needs fixed buffers and a "skip the submissions" replay mode in Ops; expected <= 3-5%.

**128K (target 3), 104K-token prompt (`g104k.txt`, the round's build).** The prompt, `NS_PROFILE=1`, 32 tokens: pp 769.7
(135 s; 59,099 experts read from the drive in 86.8 s); its synced attention 66.9 s: attend 30.9, o_a 11.2, the indexer 6.8
(scores 3.9, top-k 0.64), q_b 6.5, o_b 3.5 - the attend of the HCA layers (no picks: a row reads all its (p + 1) / 128
blocks) is what grows; the routed experts' 124.8 s (synced) are mostly the drive. Decode, unsynced, 160 tokens: **pp
797.2, tg 11.03**, ms a token by 32 steps 130.2 96.2 77.5 **58.1** 91.3 (the last window a burst of 826 drive reads) -
steady ~58 against ~53 at 3K, so 104K of context adds ~5 ms a token. Decode alone, synced (new `NS_PROFILE_FROM=64`:
the profile restarts at decode step 64; steps 64-128, a step): attention 21 ms, of it attend 4.5, q_b 4.2, o_a 4.0, o_b
3.8, q_a + kv 1.5, the indexer 1.4 + scores 0.2 + top-k 0.3 + the candidate source 0.4; mHC 2.5; expert misses 21,
products 11. The indexer and top-k stay ~2 ms a token at 104K (unlike Qwen4's), so its blocked indexer / silo top-k
were not ported. MemAvailable fell to 8-9 GB in these runs (the page cache's floor with 104K of prompt).

**mHC (target 2).** Its "5-21 ms" swing is the synced profile's: a sync and the next launch's latency on each of 80
small sections a token. Device time is ~1.8 ms a token at 3K (`ns_ds41_hc_pre_in` 7 + 16 us a half), 2.5 ms synced at
104K - stable; the round's fusion folded the attention's residual update into the FFN half's first launch. Nothing
left to make cheap there.

**The warm-up (target 4), measured and removed:** a prompt pass's file reads kept in the host tier as well (a copy from
the pinned staging slot on the down lane, the least recently used host expert giving way; no extra drive reads). g3k
256, same build, back to back: off pp 246.3 / 240.4, tg 13.40 / 13.29, decode reads 4,113; on (9,478 kept: the 3K
prompt reads most of every layer's cold experts) pp 156-165, tg 12.90-12.99, decode reads 4,416; md5 986528b9 in all.
The kept experts push out the profile-ranked host experts that the same pass's later layers and decode both wanted
(prompt host hits 3,434 -> 1,046). With round 2's seeding result: the load's profile predicts decode better than this
prompt's routing, and the warm-up is the drive's (rounds 1-2: more read-ahead and a higher replica share lost too).

**What is slow now** (steady, 3K): the routed experts' products and their waits (RunK ~230 us a B70 layer, ALU-bound, plus
the host-tier copies at 28 GB/s), the dense Q8_0 products (~350 us a B70 layer at 410-480 GB/s: q_b 84, o_a 75, o_b 87,
shared 82, q_a + kv 22), the split attention (~83 us a layer at 3K - 640 cells for 64 heads; it should be a few us of
math), the routers (gemv2 33 + route1 19 us). In the prompt at 104K: the drive, then the HCA layers' attend.

## Open

One MoE pass over a group of chunks per layer (each expert read once a prompt, not a chunk; the group's streams over
8K tokens need pinned spill); fusing the small dense launches; re-quantizing the cold tail of the experts. See `TODO.md`.

## Other quants

The engine reads every Unsloth quant of the model; UD-IQ2_XXS is the one tuned and served, the others are secondary.

- **UD-Q3_K_XL** (253 GiB of experts, DeepSeek's own MXFP4 in most layers, two thirds streamed from the drive): near
  the original's quality, tg ~4.4 tok/s.
- **UD-Q2_K_XL** (178 GiB of experts: IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / MXFP4 by layer, no Q2_K tensors
  despite the name; the same 126 GiB Q5_K Engram as UD-IQ2_XXS). IQ3_S got a split-Q8 dp4a kernel for it (`WideIQ3S`,
  10 layers' down projections: 107 -> 91 us on the B70, against float32 to 3.7e-3). 2026-10-22, medians of 3:

  | | UD-IQ2_XXS | UD-Q2_K_XL |
  |---|---|---|
  | tg, 512 tokens after a short prompt, exact / `-fast` | 12.7 / 21.4 tok/s | 8.8 / 19.2 tok/s |
  | the same, 2026-10-23 (1e24759: the read-ahead skip bar; warm page cache; the B-tree prompt / the novel prompt) | 12.7 / 23.4 tok/s (B-tree, with the replica) | 4.2 / 14.5-15.2, 4.5-4.7 / 16.7-17.0 tok/s |
  | tg, sustained over a 12,000-token novel, `-fast` | 25.3 tok/s | 22.3 tok/s |
  | pp `-fast` (exact), 580 / 2,561 / 9,901 tokens | - | 121 (42) / 138 (92) / 300 (280) tok/s |
  | the novel, unique-word share / 5-grams seen earlier, per 1,000 words | 0.42-0.25 / up to 0.42 (drifts from ~8,000 words) | 0.35-0.44 / at most 0.11 (clean to the end) |

  2026-10-23: the 2026-10-22 decode speeds were not reproduced, and not because of the code: 91f1548 (the commit that
  measured them) rebuilt and run beside today's gives the same exact speed (B-tree prompt: 4.1-4.2 against 4.0 tok/s;
  fast 10.2 against 14.0 - today's read-ahead skip bar). The novel prompt of 2026-10-22 takes the same expert reads
  as then (~5,250 from the file in 512 tokens) in twice the time: exact 4.5-4.7 tok/s (8.75 then), fast 16.7-17.0
  (19.2). The files had been written to the P310 (QLC, DRAM-less) half an hour before that measurement; data that has
  aged on it reads slower (4 MiB random reads, 16 threads: 2.69 GB/s on the Q2_K_XL shards written 2026-10-22, 3.97
  GB/s on data written 2026-10-23). Exact decode waits ~190 ms a token on ~27 file experts (~360 MB a token),
  against ~200 MB for UD-IQ2_XXS, whose experts are on nvme0. The read-ahead skip bar (`NS_DS41_AHEAD_SKIP_BAR`) took `-fast` from 11.5 to 13.6 tok/s (a cold
  page cache, 256 tokens); a replica of the expert shards on the 1.2 GB/s 2 TB drive (`NS_DS41_REPLICA`, 20-30%)
  gained nothing in either mode.
  Its teacher-forced perplexity on our two prose texts (3.68 / 4.06 exact, 4.04 / 4.19 `-fast`) is not below
  UD-IQ2_XXS's (3.44 / 4.02); the first text was written by one of these models, which favours the quant that wrote it.

### UD-IQ1_M (experimental)

Experts in IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S by layer (no IQ1_M tensors despite the name), the Engram table in IQ4_NL
(103 GiB; `Deq<T_IQ4_NL>` in std.cpp, the Engram rows through `dequant_mat`). Measured 2026-10-22 against UD-IQ2_XXS
on the same build:

| | UD-IQ2_XXS | UD-IQ1_M |
|---|---|---|
| perplexity, two prose texts, exact | 3.44 / 4.02 | 3.74 / 4.37 (+9%) |
| perplexity, `-fast` | - | 4.07 / 4.37 |
| tg, 512 tokens after a short prompt, exact / `-fast` (medians of 3) | 12.7 / 21.4 tok/s | 16.2 / 25.8 tok/s |
| tg, sustained over 12,000 tokens, `-fast` | 25.3 tok/s | 26.4 tok/s |
| pp `-fast`, 580 / 2,561 / 9,901 tokens | - | 143 / 242 / 450 tok/s |

The faster start is the smaller experts (more of them resident); sustained, the gap is ~4%. **Long text degrades**:
a 12-chapter novel forced to 12,000 tokens (`--ignore-eos`, greedy), unique-word share and 5-grams seen earlier in the
text, per 1,000 words:

| run | words 1-3K | 4-5K | 6-7K | 8-9K |
|---|---|---|---|---|
| UD-IQ2_XXS `-fast` (nextsycl) | 0.42-0.41 / <=0.01 | 0.40-0.41 / 0.02-0.03 | 0.36-0.33 / 0.06-0.08 | 0.32-0.25 / 0.13-0.42 (past the story's end) |
| UD-IQ1_M exact (nextsycl) | 0.46-0.36 / <=0.02 | 0.36-0.31 / 0.02-0.07 | 0.28-0.32 / 0.14-0.15 | 0.26-0.27 / 0.12-0.27 |
| UD-IQ1_M `-fast` (nextsycl) | 0.42-0.32 / <=0.02 | 0.32-0.28 / 0.06-0.07 | 0.27-0.22 / 0.22-0.30 | 0.21-0.20 / 0.68-0.90 |
| UD-IQ1_M, llama.cpp (PR 30817 at `b72050d`, SYCL, greedy) | 0.42-0.34 / <=0.01 | 0.35-0.28 / 0.03-0.05 | 0.28-0.21 / 0.15-0.50 | 0.19-0.07 / 0.68-0.92 |

llama.cpp's run (the same 51 prompt tokens; the first ~20 generated tokens the same as nextsycl's, then a near tie
goes the other way) shrinks its chapters to ~500 words from chapter 8 and ends in a loop ("And the map. And the coast.
And the sea. ...") before chapter 12 is done. Consistent with the quantization, not proof of it: both engines read PR 30817's form of
the model (a fault shared with it would show in both), no full-precision run of this prompt was made, and these are
single greedy runs. llama.cpp's
speed there: tg 9.8 tok/s (14 layers' experts on the cards, the rest mmapped; nextsycl exact 13.6 over the same 12,000
tokens).
