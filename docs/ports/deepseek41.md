# DeepSeek-V4.1-Flash-1017 (VQ GGUF): port notes

> **Superseded 2026-10-21** by Unsloth's GGUFs ([deepseek41-unsloth.md](deepseek41-unsloth.md)): this file's 1.6-bit experts
> degraded on long answers and it was removed from the box. The engine, the Engram, the tokenizer fix and the vision
> sidecar described here are shared.

nextsycl runs DeepSeek-V4.1-Flash-1017 as the `llm/deepseek41` engine (the file says `deepseek4`, variant
`v41_flash`), with its kernels in its silo `kernels/llm/deepseek41/silo` (`dist/silo/libnextsycl-deepseek41.so`; the
engine needs it - there is no shared kernel for the VQ experts). Card: `model-cards/llm/deepseek-v4.1-flash-vq.yml`.

## Sources

- **GGUF**: https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF (revision f81ee2e9), 113.6 GB in 40 byte
  ranges (`.gguf.part01-of-40` ...; the card lists them under `parts`: `models pull` joins them after checking each).
  YoungAi's recipe (`vq8sh14-q4k-mtpnative`): the routed experts as 8-value vector codes (12-bit indices, 13 in
  layers 0-13; a shared E4M3 codebook a layer; ~1.6 bits a weight), the rest q4_K, a few fp8 32x32 matrices; the three
  DSpark draft towers inside.
- **Engram tables**: DeepSeek's own shards 47 and 48 of the 1017 checkpoint (2 x 101.5 GB, safetensors), in
  `deepseek-engram/` beside the model (NS_DS41_ENGRAM_DIR moves them); read a row (264 bytes) at a time with O_DIRECT.
- **Vision** (`DeepSeek-V4.1-Flash.vision.gguf`, 0.97 GB bf16, the same revision): the ViT and the aligner, the image
  span's three learned rows and the routers' image biases - read from beside the model (`NS_DS41_VISION`), see Vision.
- **License**: MIT (DeepSeek), YoungAi's tools MIT.

## The file has no token types

The GGUF carries `tokenizer.ggml.tokens` and merges but no `tokenizer.ggml.token_type`. Without it the tokenizer
took no token as special, and the chat template's markers (`<｜begin▁of▁sentence｜>`, `<｜User｜>`,
`<｜Assistant｜>`, `</think>`) were split into ordinary pieces: answers looped, the model wrote `<｜endoftext｜>` as
text and never stopped. `crates/tok` now takes DeepSeek's added tokens by their form (`<｜...｜>`, the think tags)
when a file has no types (c4f5724). Everything measured before that (the earlier decode and MTP numbers) ran on
malformed prompts; the parity checks did not (they read the reference's token ids).

## Parity

- `llm check <model> r16` (16 tokens, the CPU reference `reference/deepseek41`, NS_DS41_QSIM=0): every layer within
  1e-4 without the key simulations (0ac12bd); with the prompt path's XMX expert product (da9953f) the check matches the
  expansion path's: result_output cos 0.99620 (0.99620 before), decode vs prompt 2.0e-4 (2.5e-4), the same next token
  ("Paris").
- 1,100 tokens teacher-forced (the indexer picking): cos >= 0.9993.
- `llm kernels`: the VQ decode variants against the host product 1.4e-7; `vq_gemm` (prompt, 40 tokens, gate | up as one
  matrix and down) 1.2-1.6e-7.
- `spec-check --prompt-decode` (a prompt pass against the same prompt fed a token at a time, 2,268 tokens): cos 0.992,
  the same top token (the expansion path: 0.993).
- Verify rows bit-identical to one-token rows (spec-check, 0 of 46 rows differ: 17242f5).

## Speed (B70 + B65, both Gen5 x8, 61 GB RAM, the files on a Crucial P310 4 TB)

| | before (60e5c08) | now |
|---|---|---|
| prompt, 16-21 tokens (served, after the first) | ~0.7 s for 41-65 tokens on malformed prompts | 0.6-0.7 s |
| prompt, 2.3K | 144 tok/s | 323-384 tok/s |
| prompt, 8.7K | 203 tok/s | 466-532 tok/s |
| prompt, 35K | 138.5 tok/s | 565-600 tok/s (the needle found) |
| prompt, 318K (1M window) | - | 585 tok/s (479 before the candidate-only indexer), the needle found |
| prompt, 1,025,205 tokens (1M window) | 59 min for 1.07M (302 tok/s, the first served build) | 33 min (520 tok/s), the needle found |
| decode, no drafts (256 tokens; NS_DS41_FREE_GIB=1.5 as served) | 20.5-21.1 tok/s (malformed prompts) | 128K window story 23.1-23.3 / code 21.9-22.7 tok/s, 1M window 22.6 / 21.2 (SYCL_UR_USE_LEVEL_ZERO_V2=1; without it 1-5% less) |
| Engram wait a decode token | 1.3-1.9 ms (the old SATA-class drive) | 0.11 ms |

Run to run the same command varies by about 5-7%; the ranges are of several runs.

What made the prompt pass faster (9cb15f0, da9953f, 4da3366, 2f55e3a, e4f0490):

1. **The experts on XMX straight from their indices** (`ns_ds41_vq_gemm`): each lane decodes its weight row's 16 values
   a step into a packed fp16 B tile's registers (the layout glm5next probed), 4 K slices a work-group, 8 token tiles a
   sub-group past 32 tokens. The expansion to fp16 (a 70 MB write and read an expert, whatever its tokens) is gone.
2. **A VRAM staging ring** (24 slots): the experts in pinned host memory are copied up on the copy lane, a wave at a
   time, while the VRAM-resident ones are multiplied; before, kernels read host memory in place (~12 GB/s) and the
   file's experts were swapped in (evicting others down).
3. **Expert-major placement at load**: in layer order the last layers of each GPU lived in the file alone (300-460 ms
   a layer of a 2K chunk); now every layer has the same share of VRAM, pinned memory and the file.
4. **The file's experts read on 8 threads** into 64 pinned slots while the GPU works; each chunk's Engram rows asked
   for a chunk ahead.
5. **Short prompts' dense products 8 rows a launch** through the decode kernel (below 64 rows the expansion was to
   float32: q_b alone 168 MB a pass).
6. **The indexer's scores on XMX** (deepseek4's kernel copied for 32 heads and the ratio): 35K 476 -> 581 tok/s.
7. **0.75 GiB kept free beyond the plan instead of 1.5** (the plan's pass reserve is generous: 2.2-2.4 GiB measured
   free at the peak): ~100 more experts in VRAM a card, decode +4-9%.

Where a 2K chunk's layer goes (NS_DS41_PIPE_LOG=2): B70 attention 25 ms, its VRAM experts 23-27 ms, the copied waves
51-66 ms (copies and products overlapped); B65 attention 40 ms, VRAM experts 42-51 ms, waves 58-71 ms. A short prompt
moves ~7 GB of host and file experts (the floor of its ~0.6 s).

Tried and left off (each measured; docs/environment.md has the switches): the XMX product with 2 or 4 row tiles and
8 / 16 K slices (within noise end to end), the q4_K nibbles to floats by their bits (B65 one column no faster), a
short prompt's next-layer file reads from its router's guess (no change: 0.6-0.7 s either way), more layers on the
B70 (NS_SPLIT=24 / 28 with the kv source's keys mirrored on the B65: slower - the B70's VRAM is the binding limit),
the VQ decode lookup table's run count. The decode VQ lookup-table variant (each 8 values of x against every
codebook entry in local memory) is timed at load with the others: the B65 takes it (12-bit gate | up 418 -> 328 us).

Round 2 (562da98, e4d273b, 2abd21a):

8. **Decode reads the next layer's likely file-only experts ahead** (its router's guess on this layer's input, chance
   >= 0.15, at most 8, 4 reader threads): the host's turn from router to products had the drive in it - 128K window
   20.4 / 19.9 -> 22.9 / 21.0 tok/s (story / code).
9. **The decode lookup table 1,024 lanes a work-group, 32 runs a row** (B65 12-bit gate | up 328 -> 263 us; the B70
   takes it too for 12-bit gate | up), victims by partial selection, 8 spare VRAM slots a store.
10. **The index sources after the candidate source (24-36) score only their 2,048 candidate blocks** (16K keys) instead of
   every key masked: the same picks (identical text), the B65's 2K chunks flat at 3.3-3.7 s across a 318K prompt
   (3.5 -> 5.1 before); over a 1M prompt the chunks grow 2.5 -> 4.1 s (B70: layers 2, 8, 14, 20 still score every key)
   and 3.7 -> 4.5 s (B65).

Round 3 (039f161, 40c1ca2, 51ba3d7):

11. **Decode routes on the GPU** (NS_DS41_GPU_ROUTE): the router's picks, weights and the products' tables from a
   per-GPU slot table of VRAM experts, the products queued before the host reads the routing - 128K, three runs:
   story 21.97 -> 22.44, code 20.93 -> 22.33 tok/s (at 1M within noise). The text differs from the host's routing from
   about token 30 of 256 (a near tie: sqrt(softplus) on the GPU against the host's libm).
12. **Decode's chains fused** (NS_DS41_KV_FUSE): the window key's norm, rotation, simulation and ring write in one
   launch, the attention output's rotation back and simulation in one, an mHC half's mixes, collapse and norm in two,
   q_a | kv, the shared gate | up and the router | the next layer's guess one launch each - 11 launches a layer fewer:
   128K story 22.05 -> 23.19, code 21.22 -> 22.45; 1M 21.82 -> 22.56, 20.61 -> 21.23 (three runs; llm check unchanged,
   spec-check --prompt-decode cos 0.988).
13. **The indexer's full scoring a key span's rows side by side** (the keys from L2): B70 2.1x at 131-262K keys, B65
   1.3x; **its top-k in two levels past 196K keys** (the same picks). A 318K prompt is no faster: the B65 bounds the
   pipeline there (3.5 s a 2K chunk against 2.85) - its experts 104-123 ms a layer, attention 42 ms, the candidate
   source (layer 20, every key scored) 349 ms at 300K (54 at the start). The 1M needle again: 1,025,205 tokens in
   1,957 s (524 tok/s; 1,970 s before), found.

Where decode's time goes (unitrace, 128K): ~700 kernels a token a GPU after the fusions, ~6 ms of gaps between them a
token a GPU; the VQ products ~5-6 ms (B70: the lookup-table variant, B65: v3/v5), the q4_K products ~9 ms. The
SYCL_UR_USE_LEVEL_ZERO_V2=1 adapter measured +1-5% (UR_L0_USE_DRIVER_INORDER_LISTS=1: nothing); not in the cards (the
server not yet run with it).

Measured and not kept in round 2: decode's file reads after the resident experts' products in the same layer (no
gain: a read outlasts those products), spin-waiting on the router's read back (no gain), the indexer's queries packed in
global memory with 16 key tiles a sub-group (35K 490 vs 599 tok/s; 4 tiles: equal), a grouped one-column q4_K product
for q_b's 20 items a row (B65 93 -> 124 us: slower).

## MTP (the DSpark towers)

Off by default (NS_DS41_MTP=1). Round 2, after the decode gains (256 tokens): code 21.2 without drafts, 20.6 with 1
(82% kept), 20.4 with 2 (78%); prose 22.5 without, 16.8 with 1 (55%), 16.3 with 2 (50%) - still a loss. With well-formed prompts, 256 tokens --ignore-eos, two runs each: code without drafts
19.0 / 18.4 tok/s, 1 draft 18.2 / 18.1 (82% kept), 2 drafts 17.9 / 19.8 (78%); prose 19.9 / 19.0, 1 draft 16.7 / 16.6
(55%), 2 drafts 15.3 / 15.1 (50%). A verify pass's q4_K products now decode each weight once for all its columns
(q4k_cols; spec-check: 0 of 138 three-row rows differ, max |diff| 0), and with the towers loaded the VQ lookup table is
left out (it is built a column at a time). The cost left is the experts: 2-3 tokens route to about twice the experts
of one.

## Placement and memory (served at 131K context)

- VRAM: B70 layers 0-19 (16.8 + 6.7 GiB of experts), B65 layers 20-39 + the head (23.6 GiB); 0.75 GiB kept free
  beyond the plan (2.2 GiB measured free at the peak); the staging ring 0.16 GiB a card.
- Pinned host memory: ~44 GiB of experts + the file slots (0.44 GiB a card).
- The file: ~7 GiB of experts read when needed; the Engram's 203 GB read a row at a time (238K reads/s at QD 48 on the
  P310, 80 us a read alone).

## Vision

Pictures go in through the chat API: OpenAI's `image_url` parts (data URLs), Anthropic's base64 `image` parts, or a
message's `images` (base64, /api/chat); `nextsycl llm generate ... --image PATH` from the command line. The server puts
the engine's marker (`<｜deepseek_image｜>`, id 129264) in each picture's place, and the engine turns each marker into the
picture's span, `[start] ([image] x w, [newline]) x h [end]` (image_processor.py), as ids of its own past the
vocabulary (the picture's key and the place in its span): the same picture gives the same ids, so the prompt cache and
a session's reuse hold. A pass that reads a span writes the span's rows over the placeholder's embeddings: the three
learned rows, and the ViT + aligner's rows in reading order. The span's positions route by the layers' image bias
(`exp_probs_b_vl`), take nothing from the Engram (their rows zero; an n-gram that reaches back into a span is the
pad), and are never routed on the GPU (decode's GPU routing is for text).

- Preprocessing as the reference's: the size plan (min_pixels 544^2, at most 1,024 positions a picture), ImageOps.pad
  with PIL's bicubic resize (crates/diffusion's), the pixels rounded to bf16 as the reference casts them.
- The ViT (32 blocks, 1024 wide, 16 heads, the 2D rotation over the patch grid) and the aligner (3 x 3 patches a row,
  two products with GELU) run in float32 on the first GPU, oneMKL for the products (attention a block of query rows at
  a time, the scores within 96 MB), the weights a layer at a time from the sidecar into the prompt arena; the rows are
  kept with the picture (8 pictures held). 1.0-1.3 s a picture (39 x 39 and 36 x 72 patches) on the B70.
- Parity against the reference's own code (vision.py, image_processor.py of the 1017 release, `refvis.py` loading the
  sidecar's weights) in float32: patches identical, ViT output rel err 1.8e-5 / 2.3e-5, the rows 1.1e-5 / 1.2e-5
  (cosine 1.000000; a 512 x 512 apple and a 1000 x 500 sheet of eight renders). The reference in bf16, its own mode,
  is 3.2e-2 from its float32 rows.
- Answers: the apple described (colour gradient, lenticels, stem, studio backdrop); the sheet as "2 distinct objects,
  each presented from four different angles": the goblin warrior and the ornate helmet on its stand. Through the
  server: a 198-position prompt with a picture 2.5 s cold, 1.1 s again (the picture's rows and the prompt cache).

## Launch-overhead round (2026-12-09, moe-speedup-review section 7)

Switches, all default off (none paid): `NS_DS41_LAUNCH_COUNT=1` (census, debug), `NS_DS41_GPU_ARGMAX`, `NS_DS41_FUSE2`
(bits 0x1 o_a's Q8_1 made by the attend merge, 0x2 shared expert swiglu+down quantize, 0x4 routed experts' swiglu+down
split-Q8, 0x8 a layer's closing hc_post deferred into the next layer's hc_pre_in).

- Step 1, census (B70 + B65, 3,902-token prompt, steps 32..): launches a token B70 963.6 (attention half 320.5, experts half
  600.1, closing hc_post 24, outside 19), B65 851.1 (attention 462.0, experts 366.1, hc_post 16, outside 7), ~1,815 a
  token in all. The B65's attention half is 462 because its layers (27+) are Q6_K: q_a/kv/o_a are not Q8_0, so
  ns_ds41_q80_multi does not cover them (165 quantize_q8_1 + 162 mmvq a token). Wall steady 50-57 ms a token, of it the
  cards' compute ~35 ms; the rest is drive/host waits that no launch cut touches. (Measured since by device stamps, next
  section: compute segments 36.6 ms, the drive 12.3, copies 7.0, the router round trip 0.0, outside the cards 3.9.)
- Step 4, GPU argmax (greedy only; ties: the GPU takes the lowest index, the host the last): ids identical to the base on
  short, code (1,634), doc3k (3,902) and long32k (28,742 prompt: crosses compress boundaries, window wrap). Steady ms
  a token (doc3k, last windows) base 56.9, argmax 57.3: no gain (the head's logits copy and host pick are hidden by
  the drive waits). Dropped, off.
- Step 3, FUSE2 bits, same prompts, each alone and all together: ids identical in every run (md5 of the text). Steady
  doc3k windows 7-8 (ms a token) base 56.8/53.8, last window 56.9; bit 0x1 57.5/54.5, 0x2 57.6/54.7, 0x4 58.0/54.6, 0x8
  57.7/54.6; last windows 57.4-57.8, all together 58.3 (a noisy run); all within run-to-run spread, none faster. Each bit owns ~24 (B70) + 16 (B65)
  launches a token (just over the 20 a card bar on the B70 only), and removing them moved nothing measurable
  (< 0.5 ms), so none is kept on by default. Single runs, not three: nothing to promote.
- Step 2, graphs: gate not passed. The four fusions removed ~160 launches a token (~9% of 1,815) with no change in
  ms a token beyond noise, so the coverable launch gap is well under 2 ms a token against the 50-57 ms wall set by
  the drive and host waits (the qwen35 graphs gave nothing either). Not built; the `_pos` kernels and graph cache were
  not written.
- Left open: Q6_K multi-product (q_a|kv, o_a) for the B65's layers would cut ~300 launches a token there, but with
  the same waits hiding it the expected gain is the same nothing. (Wrong: built next round, -0.8 ms a token over three
  runs, default on.)

## Where a steady decode token goes, and the round after it (2026-12-09, device stamps)

Harness: the exact card's settings (`NS_DS41_FREE_GIB=1.5 NS_PREFILL_CHUNK=16384 NS_DS41_FILL_LENT=1 NS_DS41_PIN_GIB=34
NS_DS41_ODIRECT=1 NS_DS41_HOST_LRU=1`, the replica at 30%), `--ctx 131072 --gpu 0,1 --ignore-eos`, greedy, a fresh process a
run; the 3,902-token document (doc3k), 512 tokens. "Steady" = decode's ms a token over steps 256-511 (the report's windows
9-16; reads there 8.2 a token, the same count in every run of one placement - placement and reads are deterministic, so
run-to-run spread is ~0.5 ms). Three runs a setting, the median; settings interleaved in one lock window. Runner
`~/src/ds41bd-batch2.sh`, summary `~/src/ds41bd-sum.py`, outputs `~/src/ds41bd-out/`.

**The breakdown** (`NS_DS41_BREAKDOWN=1` with `NS_PROFILE=gpu`, new): a stamp (a one-item kernel, its device start and end)
at each boundary of a decode layer on its card; the segment between two stamps is booked under the later one. Segments with
no kernels in them are the card standing idle. Two runs, the same to 0.3 ms; the stamps cost ~2 ms a token (wall 60.0 against
57.9 without):

| segment (ms a token, steps 256-511) | B70 (24 layers) | B65 (16 layers) | both |
|---|---:|---:|---:|
| attention half (both mHC halves, attention) | 11.32 | 8.09 | 19.4 |
| router + guess, route1, VRAM experts' products, shared expert | 7.95 | 7.31 | 15.3 |
| (b) read back + host routing - idle | 0.00 | 0.00 | 0.0 |
| (a) host turn: the file reads it waits on, swap submissions - idle | 7.98-8.21 | 4.26-4.33 | 12.3 |
| (c) copy wait: products waiting for experts copied up - idle | 5.27 | 1.70 | 7.0 |
| the other experts' products + combine | 1.23 | 0.57 | 1.8 |
| layer start (closing hc_post, guess work, Engram) | 0.06 | 0.04 | 0.1 |
| card span | 34.0 | 22.0 | 56.0 |
| outside the cards (hand-over, head 1.9 ms wall, sampler) | | | 3.9 |

Host counters over the same window, a token: router wait 32 ms (the host ahead of the GPU), host routing 0.02 ms, guess work
0.9, waits for reads ahead 3.4 (3.16 taken of 8.17 started), staged reads 10.4 (5.1), swap submissions 0.6; 29 copies up from
pinned memory and 8.25 from the file's staging slots. Host submission of the attention half takes 3.1 ms (B70) / 1.5 ms (B65)
against its 11.3 / 8.1 ms of device time: the host is 3-5x ahead there.

So, of the ~22 ms that is not kernels: **(a) drive reads 12.3 ms, (c) pinned -> VRAM copies 7.0 ms, (b) the router round trip
0.0 ms** (the VRAM experts' products and the shared expert are queued before the host reads the routing - NS_DS41_GPU_ROUTE -
and outlast the read back and the host's 0.02 ms of routing), **(d) launch gaps** at most the gaps inside the compute segments:
the host is far ahead of the device in them, so they are the device's own kernel-to-kernel time (round 3's unitrace: ~13 us
gaps in two short stretches a layer), ~1-2 ms a token; and 3.9 ms outside the cards.

**The drives** (`~/src/ds41bd-rd.py`: random O_DIRECT reads of a 2.75 MiB slab, nothing else reading, `/proc/diskstats`
checked): the system NVMe (SK hynix, main shards) QD1 0.89 ms (3.25 GB/s), QD3 1.26 ms (6.84 GB/s), QD6-24 ~7.0 GB/s
(latency grows with the queue: QD9 3.7 ms, QD24 9.8 ms); the P310 (QLC, the replica) QD1 0.99 ms, QD3 2.09 ms (4.1 GB/s),
QD6 3.7 GB/s, **QD16 1.5 GB/s with 21-63 ms reads** (it collapses under a queue); both together QD3 7.4 GB/s. Decode
averages ~1.2 GB/s: not the drives' throughput but one expert's latency (three slabs at QD3, 1.3-2.1 ms) on the critical
path, ~2.0 ms a staged read measured, with a slab on the P310 for 2 of 3 experts (the 30% share picks by slab).

**Kept / dropped** (doc3k 512, steady 256-511, median of 3; every run's text the prefix of main's 384-token output):

| change | switch | steady ms (off 58.42) | tg (off 14.52) | |
|---|---|---:|---:|---|
| every slab read in two parts at once, 60% from the main drive and 40% from the copy | `NS_DS41_SPLIT_READ=0.4` | **55.39** (-3.0) | 15.57 | kept, default 0.4 |
| Q6_K products of one input in one launch (q_a + kv, o_a's 8 groups, shared gate + up; q_b on the norm's Q8_1): the B65's Q6_K layers, ~230 launches a token fewer | `NS_DS41_Q6K_MULTI` (silo `ns_ds41_q6k_multi`, the shared wide Q6_K kernel's sums) | **57.65** (-0.8) | 14.68 | kept, default on |
| the next layer's guess work (prefetch copies, reads ahead) before the combine | `NS_DS41_GUESS_EARLY` | 58.14 (384-511: 55.78 against 55.67) | 14.60 | dropped (noise), off |
| staged reads from the main drive only | `NS_DS41_CRIT_MAIN` | 59.27 (+0.9) | 14.09 | dropped, off |
| O_DIRECT straight into the pinned staging slot (slabs at their file offsets' residue, no bounce copy) | (removed) | - | - | fails: EFAULT - the driver's pinned host pages cannot be pinned again for the drive's DMA; the bounce copy stays |
| an expert's copy up in two parts, gate + up first (the arriving experts' gate + up products start while the downs copy) | `NS_DS41_COPY_SPLIT` | paired against off in one window: -0.37, -0.75, +0.68 (median 57.55 against 58.30) | 14.72 | dropped, off: the device's copy wait fell 7.0 -> 5.6 ms in the breakdown, but end to end it is inside the spread |
| split + Q6_K multi + copy split together | | 54.58 / 57.31 / 56.74 (a busier box from the second run: writes on the system drive, the front door at 27% CPU) against off 57.88 / 58.30 / 60.49 | 15.80 / 13.00 / 14.66 | -2.7 ms paired median |
| split share 0.3 / 0.5 (one run each, the busy window) | | 59.29 / 57.36 | | 0.4 kept |

The split reads first went to prompt passes too: pp of the 3,902-token prompt 235-251 against 259-273 (their 32 readers queue
the copy into its collapse); the split is decode's only now (`read_expert_par`'s `split`, the prompt's reads ahead whole).
With both kept, the breakdown (a busier window) reads: the B65's attention half 8.09 -> 7.59 ms (host submission 1.52 ->
0.95 ms), the host turn's idle 12.3 -> 11.5 ms, waits on staged reads 10.4 -> 9.9 ms. The bounce copy out of the O_DIRECT
buffer is small: 79.6 slab reads a token, 114 ms of reader-thread time in the reads against 8.7 ms in the copies (0.11 ms a
part).

**Compute overlap (asked after the earlier round's "not found").** The device stamps answer it: the read back + host routing
segment is 0.00 ms idle on both cards - the VRAM experts' products and the shared expert queued before the read back already
cover it. Where the cards do stand idle (the host turn waiting on the drive, 12 ms; products waiting on copies, 6-7 ms) nothing
routing-independent is left to queue: the next layer's routers (the guess, and further ahead) run in the pre-read segment, and
the next layer's attention half starts from this layer's mHC post of the FFN output, so it needs every expert's product. The
two schedules that move work into those waits - the next layer's guess work before the combine, the gate + up products before
the downs land - are measured above (no gain end to end).

**The round's defaults against main's settings** (same build, `NS_DS41_Q6K_MULTI=0 NS_DS41_SPLIT_READ=0` for "off"; doc3k
512, one lock window, interleaved, three runs each; every text main's):

| | steady 256-511 (ms a token) | 384-511 | tg |
|---|---|---|---|
| off (main's behaviour) | 58.91 / 59.38 / 58.86 (median 58.91) | 56.38 / 57.02 / 56.62 | 14.35 / 14.15 / 14.26 |
| **defaults: split reads 0.4 + Q6_K multi** | 54.85 / 55.81 / 55.71 (**55.71, -3.2 ms, -5.4%**) | 53.05 / 53.62 / 53.85 (-3.0) | 15.62 / 14.39 / 14.60 |
| + `NS_DS41_FUSE2=1` (all four bits) | 55.51 / 55.55 / 55.26 (55.51) | 53.30 / 53.62 / 53.45 | 14.58 / 15.39 / 15.46 |
| + `NS_DS41_GPU_ARGMAX=1` | 57.51 / 55.42 / 55.27 (55.42) | 53.23 / 53.62 / 53.35 | 15.07 / 15.40 / 15.42 |

FUSE2 and the GPU argmax, now with three runs each on top of the defaults: -0.2 and -0.3 ms, inside the 0.5 ms spread -
the earlier round's "no gain" stands; both stay off. pp of the 3,902-token prompt is unchanged by the defaults (251-272 both).
Graphs were not re-evaluated: the gaps a graph could cover are inside the compute segments, where the host is 3-5x ahead of
the device (the attention half's 3.1 / 1.5 ms of host submission against 11.3 / 8.1 ms of device time).

**DSpark draft policy (`NS_DS41_DRAFT_STOP`, new; the user's follow-up).** The drafter's top-1 probability comes from the
Markov step's kernel (`ns_ds41_markov_step` now also writes the pick's softmax probability); drafts after the first stop at the
first with p < 0.88 or where the running product of 0.25 + 0.75 p falls under 0.70 (nextcuda's PIPESTOP); the depth adapts
(up after 2/4/6/5.. full accepts in a row, down after max(5 depth, 20) rejected drafts) from 2 up to NS_DS41_DRAFTS. The drafter
file (`dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`, Unsloth's, 8.0 GB) is no longer on the box; fetched for this into
`/var/mnt/2TBSSD/ds41bd-dspark/` (NS_DS41_DRAFTER). 256 tokens, the round's defaults, one run each (repeats in brackets):

| | code (1,634-token prompt): tg, drafts kept, text | prose (the lighthouse story): tg, drafts kept, text |
|---|---|---|
| no towers, GPU routing (served) | 14.04, -, = main | 16.69, -, = main |
| no towers, host routing (`NS_DS41_GPU_ROUTE=0`: what drafting runs use) | 13.79, -, ref A | -, -, ref B (a near tie from GPU routing at char 47) |
| towers loaded, no drafts (`NS_DS41_MTP_NODRAFT=1`, new, debug) | 12.87, -, = ref A | 15.56, -, = ref B |
| 2 drafts fixed | 14.45 (14.58), 163 / 181 (90%), = ref A | 14.18, 115 / 226 (51%), **differs from ref B at the 6th token** |
| stop + adaptive, up to 4 | 14.88, 159 / 170, differs from ref A at char 212 | 15.08, 95 / 169, differs |
| stop + adaptive, up to 2 | 15.22 (14.98), 159 / 165 (96%), differs (the same text as up to 4) | 15.05, 95 / 169, differs |

The stop does what it should - on code +6-8% against the plain served decode (fixed 2 drafts +3%), on prose the loss cut
from -15% to -10% - but **drafting is not exact here**: with the towers loaded and nothing drafted the text is the reference's,
with drafts it is not (prose with 2 fixed drafts from the 6th token; code once the stop changes which rows a verify pass
holds), the same text on repeats. So a verify pass's rows (2-3 of them) are not bit-identical to one-token rows on the
Unsloth form (the VQ file's 46 rows were; spec-check was not re-run on this form). Not a default candidate: inexact, and it
loses on prose. Left off; the cause (which kernel's sums change with the row count) is the next step if drafting comes back.

**Exactness.** Every run's text is main's (6244ad6d, `~/src/ds41fx-out/b-*.txt`, built as dist-base): doc3k 512 tokens is
main's 384 plus more (every setting, every run), and with split + Q6_K multi + copy split on: short (20-token prompt, 256)
md5 748b3418, code (1,634, 256) 434910e3, long32k (28,742-token prompt: compress-ratio boundaries and the window wrap, 256)
375077ae - each main's md5; with the defaults alone (copy split off) short and code again main's md5s. MTP and DSpark off.

**Earlier claims checked.** The launch-overhead round's "card compute ~35 ms of 50-57, the rest drive/host waits launch cuts
don't touch" holds in kind: compute segments 36.6 ms (attention half 19.4 incl. its gaps), but the rest is now split - the
drive 12.3 ms, copies 7.0 ms, the router round trip nothing, outside the cards 3.9 ms. Its "Q6_K multi-product: the expected
gain is the same nothing" was wrong: -0.8 ms a token, three runs. Its FUSE2 / GPU argmax "no gain" from single runs holds
with three (above).

## Open

- Decode (~22-23 tok/s against V4's 25.6; 24 not reached): SYCL graphs for the attention half (its kernels need no
  host decision; the expert half's do) are the next step against the launch gaps. Before round 3: the B65's q4_K products are ALU-bound (q_b 252 GB/s against the B70's 478;
  its 1,280 columns leave 4 of 16 lanes a second pass), the VQ products ~20 ms a token on both cards, the swaps' down
  copy before each up (a pool of free VRAM slots would take it off the critical path), the host's turn from router
  logits to queued products (~2.6 ms a token).
- Prompt: the XMX expert product decodes each expert once a 32-token tile; one decode for all of an expert's tokens
  (local memory, many token tiles) is the next kernel.
