# Muse Glimmer 1.5 30B in NVFP4 (Basalt's pack): port notes

Basalt's published pack of Meta's NVFP4 release of Muse Glimmer 1.5 30B, read as it is and run by the `llm/museglimmer` engine with a
second silo of its own, `kernels/llm/museglimmernvfp4/silo/` (`dist/silo/libnextsycl-museglimmernvfp4.so`). The questions: does the technique
that makes NVFP4 fast on AMD's cards (basalt-rocm), which paid on Qwen4-35B-A3B's experts ([qwen4-nvfp4.md](qwen4-nvfp4.md)), pay on a dense
model whose every matrix is NVFP4; and what is the pack worth beside the card served today, Meta's INT4 (Q4_K) release at the same 4.5
bits a weight. Cards: `model-cards/llm/museglimmer_museglimmernvfp4_30b_nvfp4_muse-glimmer-1.5-heretic-b70.yml` and `-b65.yml`, **not registered**: an option beside the
INT4 cards, not a replacement.

## The short answer

It pays, on both cards, and the file is the better one too: faster than the INT4 card everywhere measured, and measurably closer to the original model at the same bits.

| NVFP4 against the INT4 card | B70 | B65 |
|---|---|---|
| pp, 1.6K to 116K tokens, drafts off | +72 to +176% (1,179 -> 2,026 at 1.6K, 1,327 -> 2,627 at 14.7K, 772 -> 2,135 at 116K) | +63 to +194% (913 -> 1,751 at 14.7K, 468 -> 1,374 at 116K) |
| tg without drafts | +9 to +15% (31.0 -> 35.5) | +31 to +57% (22.0 -> 34.5) |
| tg as production drafts (the same drafter file) | +2 to +22% (chat 80 -> 82, code 108 -> 125, the 900-token edit 243 -> 269) | +28 to +86% (chat 52 -> 67, code 55 -> 102, the edit 120 -> 214) |
| tg with the pack's own drafter, against the same | +5 to +27% (chat 84, code 126, the edit 293) | +36 to +99% (chat 71, code 105, the edit 238) |
| KLD to the BF16 model, 170,611 rows, Meta's unmodified releases | 0.0455 against 0.0683 (-0.0228 ± 0.0009) | |
| top-1 agreement | 93.47% against 92.07% (+1.40 ± 0.08 points) | |
| VRAM at the cards' context (1M + 32K) | 24.5 GiB against 24.9 | 24.5 |

What to make of it:

- **The reading speed is mostly not NVFP4's.** It comes from W8A8 prompt products and a new prompt attention, which the INT4 file could have too (What is left). The writing speed without drafts is the
  method's on the B70. On the B65 a part is the INT4 silo's own: it has no kernels for that card, and writes at 22.0 there against 31.0 on the B70, though the B65's memory is as fast (the pack's one-row products read 587 and
  590 GB/s); tuning it there should win some of this back.
- **The quality is the file's**: Meta's NVFP4 release against Meta's INT4 release. The cards would serve uncensored relatives of both, changed in two different ways, and those were not compared.
- The cards are written as **an option beside** the INT4 cards and use the pack's own drafter.

## Credit

The method and the file format are **Basalt**'s: Jesús Gulfo's [Basalt](https://github.com/jesdga95/basalt) (CUDA) and its ROCm fork,
[dardeaw/basalt-rocm](https://github.com/dardeaw/basalt-rocm), both MIT. Their documents and sources were read to learn them; no code of theirs is
in this repository. The files:

| file | what it is | SHA-256 |
|---|---|---|
| `jesdga/Muse-Glimmer-1.5-Basalt`, revision `cc9927ff`, `Muse-Glimmer-1.5-30B-NVFP4.basalt`, 19,307,681,408 bytes (Apache-2.0) | Meta's NVFP4 release bit for bit, laid out anew: the quality comparison | `81e22de2...385e` |
| `L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt`, revision `ae8559e3`, `Muse-Glimmer-1.5-30B-Heretic-NVFP4.basalt`, 19,307,681,320 bytes (Apache-2.0) | the same with its refusals removed: the speed comparison, against production's abliterated INT4 file | `701c8a55...b9af` |
| `meta-models/Muse-Glimmer-1.5-30B-GGUF`, revision `916bf4e6`, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 15,686,273,440 bytes (Apache-2.0) | Meta's INT4 release, unmodified: the quality comparison's other side | `ded20b3b...eb91` |

all on hardac1 under `/var/mnt/4TBSSD/nextsycl-models/` (`muse-glimmer-1.5-30b-nvfp4`, `-heretic-nvfp4`, `-stock-int4`).

## The method, there and here

An NVFP4 group is 16 values: 16 E2M1 codes (4 bits) and a UE4M3 scale byte; a matrix has a float32 scale on top. A matrix unit sums over
many inputs before anything can be multiplied in, so a scale that changes every 16 inputs would end its sum every 16 inputs. What
basalt-rocm does on RDNA4: a code times its scale has at most 6 significant bits, so it is a small float itself - fold the scale into
the weight and let the unit (FP8 WMMA there) run across the groups. Xe2's matrix unit has no FP8; the nearest type that holds the folded
weight is **half**, exactly. That is the Qwen4 port's method; this silo is its sibling, with these differences:

- **Everything is NVFP4**: a layer's stacked q | k | v | gate (8,704 x 6,656), o, gate | up (39,936 x 6,656), down (6,656 x 19,968) and the head, 14.0 GiB. No
  int8 rows, no small matrices.
- **A few rows (decode and verify passes, 1 to 32)**: a thread streams a group of 16 output rows over a share of the inputs, widens the codes to half in
  registers (15 instructions for 128 weights) and multiplies them with **half activations** (the pack's own recipe for decode is A16 too; its static
  input scales are for FP4 activations and are not used here). Each activation row is a row of a DPAS of its own, so its result has the same bits
  however many rows share the launch. The rows' activations are made straight into the unit's operand tiles by what precedes them (the post
  norm, the residual and the next norm; the attention's gate; SwiGLU, which is joined with the gate | up product itself).
- **A prompt pass (more than 32 rows)**: W8A8. The folded weights are rounded to int8 with a scale every 256 inputs of a row (into a work buffer, a matrix
  at a time: 27 GB would not stay on the card), the activations likewise, and the unit multiplies them at twice half's rate; each block of 256
  inputs is summed exactly and turned to float32 with the two scales. Basalt runs prompts W4A4 (the FP4 tensor cores of an RTX 50); int8 is far
  finer than that. `NS_MGN_A8=0` keeps prompts exact in half through oneMKL's GEMM, as the INT4 card's.
- **A prompt's attention** is new too and has nothing to do with NVFP4 (`pattn.cpp`; below).

What stays the museglimmer silo's, unchanged: decode and tree attention, the q / k norms and rotations, the TurboQuant caches, draft trees, sampling,
the GGUF drafter, the vision tower.

## Reading the file

`crates/gguf/src/basalt.rs` (the Qwen4 port's reader) gained the pack's one new form, Basalt's `NVFP4_PLANES` (type 45: the codes [rows][cols / 2], then the
scales in tiles of 128 rows x 4 groups), and presents the pack's settings under the names the model's GGUF has them by, so the engine reads
either. Everything is checked against the file's length before a byte is used; crafted files are refused in the tests. What the loader does with it:

- a layer's `attn_qgkv` rows go into the engine's order q | k | v | gate, and the rows of q and k are interleaved a head at a time: Meta's rotation turns
  features i and i + 64 of a head by one angle, the engine's (llama.cpp's) 2 i and 2 i + 1. llama.cpp's converter permutes the GGUF the same way;
- the four norms of a layer are stored centred (the weight is 1 + w), the final norm is not; the queries' norm is one number (3.87), the keys' none;
- the head keeps the vocabulary's 202,048 rows of its padded 202,112 (a row of zeros would have won every argmax of negative logits);
- the token embedding stays in the file: its scales (84 MB) in host memory, a token's 3,328 bytes of codes read when it is fed.

The tokenizer, the merges and the chat template are byte for byte the GGUF's. Not read: the pack's vision tower (MXFP8 and NVFP4); pictures go through
production's mmproj file (`NS_MG_VISION`). The pack's DFlash 2 drafter is read (`NS_MG_DRAFT=pack`; below).

A trap, as for Qwen4: `NS_SILO_NAME` (what a card's `silo: {name}` sets) replaces **every** silo an engine opens by that one library. This file needs two,
so its card names none.

## Checks

All on hardac1, logs under `/var/mnt/4TBSSD/muse-nvfp4-work/`.

| check | result | log |
|---|---|---|
| the files' SHA-256 | as published | - |
| our reading and repacking against a decode written apart from it (`reference/museglimmernvfp4/decode.py`, numpy, from the file's bytes) | the five kinds of matrix (q k v gate, o, gate and up, down, 8,192 rows of the head), the same float32 values bit for bit | `decode-check.txt` |
| repacked matrices, the products' own register decoder and the half rows, against the scalar decode | bit for bit, all five | `out/kern-f1.txt`, `out/kern-b65.txt` |
| few-row products against float32 products | rel. error 6.7e-7 to 1.4e-6 on the same half activations, 2.1e-4 to 2.6e-4 against float32 activations (their rounding to half) | same |
| a row alone against the same row in passes of 1, 2, 3, 4, 7, 8, 12, 16, 24 and 32 rows | 0 values differ | same |
| a prompt's W8A8 products | arithmetic 5e-7 to 1.2e-6 on their int8 values; their rounding 3.4e-2 against exact halves, on random rows with outliers made to be hard | same |
| a full prompt chunk (2,048 rows, whole matrices) in exact halves against W8A8 | the same 3.5e-2 in every part of the outputs, nothing not finite | same |
| the prompt attention against the museglimmer silo's | rel. error 1.1e-6 to 1.0e-5: half and tq8 caches, windowed and full, 0 to 40,000 positions before | same |
| verify passes of 16 rows, trees of 16 and 32 nodes, against one-token decode, whole model | 0 difference in every logit, on the edit prompt and after 10,337 tokens | `out/spec-s2-*.txt` |
| greedy text with production's drafting (DFlash 2, trees of 16, the deep echo) against none | the same tokens: B70 6 texts (chat, code, prose, Chinese, the 900-token edit, after 13,941 tokens), B65 4; again in every bench run | `out/exact-ex2.txt`, `out/b65-checks.txt`, `bench/seq.jsonl` |
| the same with the pack's own drafter (chat, code, prose, Chinese, the edit, after 14,713 tokens) | the same tokens as without drafts, on both cards | `bench/own.txt`, `bench/own65.txt`, `bench/seq.jsonl` |
| production's INT4 file with this build against production's own binary (d11c67da), drafts off and on | the same tokens: 8 of 8 pairs (chat, code, the edit, after 10,337 tokens) | `out/prodab-p2.txt` |
| pictures through production's mmproj (`NS_MG_VISION`) | shapes and colours, and a bar chart's title, labels and four values, all right | `out/vis1.txt`, `out/vis2.txt` |

**What the quality check found.** The exact half path (`NS_MGN_A8=0`) passed every kernel check and wrote good text after short prompts, and scored
one 13,434-token conversation at a KLD of 2.27. The kernels were right: the engine took a new buffer for every layer's rows on their way to the next
layer, nothing for the few rows of a decode pass, 27 MB a layer for 2,048 rows in half. Past layer 27 of a full chunk they no longer fitted the
pass's memory, came from the driver one at a time, and were freed before the next layer read them, which then read zeros. A pack's pass now has one such
buffer for all its layers (`engine.rs`, `left`); the conversation scores 0.0413 (the plain path 0.0411, W8A8 0.0419). W8A8 passes went past
the memory too (by less: 14 MB a layer) and read the right values all the same: their scores were identical to the last digit before and after. `llm generate` now prints how
full a pack's pass memory got and how many buffers did not fit (0 here). A GGUF's passes of more than 32 rows do not take these buffers.

## Quality against the BF16 original

`nextsycl llm quality` (docs/checking.md) on Basalt's own reference for this model, `ref_glimmer15_bf16_assistant.safetensors` (from Meta's BF16 model, licence "other": used here,
not redistributed): conversations 0, 1 and 2 of every 6 of its 417, 210 conversations of up to 36,864 tokens, 170,611 rows, both of Meta's **unmodified** releases
with the same program on the B70, tq8 K / V as production, no drafts, 2026-12-31. The rows scored run as 16-row decode passes, everything before them as prompt passes. Error bars
resample conversations.

| file | rows | KLD mean | median | p99 | top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|
| INT4 (Q4_K GGUF, Meta's) | 170,611 | 0.0683 ± 0.0025 | 0.0036 | 0.770 | 92.07 ± 0.27% | 1.0944 ± 0.0036 |
| **NVFP4 pack, this port** | 170,611 | **0.0455 ± 0.0017** | 0.0021 | 0.518 | **93.47 ± 0.23%** | 1.0660 ± 0.0027 |
| NVFP4 minus INT4, same rows | 170,611 | -0.0228 ± 0.0009 | | | +1.40 ± 0.08 points | |
| *Basalt's published figure for the pack (CUDA, int8 K / V, all 417 conversations)* | 322,164 | *0.0493 ± 0.0012* | | | *93.09 ± 0.16%* | *1.071 ± 0.002* |

The port lands at Basalt's figure for the same bytes or a little below it (half of the conversations here, and tq8 K / V where theirs is int8), which says the file is read and computed right. **The pack is measurably closer to the original than the INT4 release**, by a third of the KLD, at the same 4.5 bits a weight, for every kind of text:

| kind | rows | INT4 KLD / top-1 | NVFP4 KLD / top-1 | Basalt's, all rows |
|---|---:|---:|---:|---:|
| chat | 95,981 | 0.0820 / 90.48% | 0.0551 / 92.14% | 0.0587 / 91.74% |
| code | 30,097 | 0.0349 / 95.47% | 0.0233 / 96.51% | 0.0267 / 96.15% |
| several turns | 26,796 | 0.0853 / 91.10% | 0.0551 / 92.49% | 0.0607 / 91.98% |
| reasoning | 9,209 | 0.0168 / 96.99% | 0.0110 / 97.51% | 0.0116 / 97.57% |
| tool calls | 4,331 | 0.0163 / 97.09% | 0.0112 / 97.55% | 0.0106 / 97.62% |
| long (13K to 33K tokens) | 4,197 | 0.0534 / 94.26% | 0.0353 / 95.38% | 0.0456 / 94.38% |

The gap is the weights', not the activations' (the INT4 cards' decode rounds those to int8): with exact half activations on both sides it is as wide (0.0770 and 0.0522 in the
next table). The files served are not these but their
uncensored relatives (mrfakename's abliterated GGUF, L3Digital's Heretic pack), each changed in its own way; there is no reference for those, so nothing here says which of **them** is closer.

What W8A8 prompts cost, the rows scored through the prompt path itself (64 rows a pass; 35 conversations, 25,534 rows):

| | KLD | top-1 |
|---|---:|---:|
| NVFP4, prompts in exact halves (`NS_MGN_A8=0`) | 0.0522 ± 0.0037 | 92.24% |
| NVFP4, prompts W8A8 (the default) | 0.0552 ± 0.0038 (+0.0030 ± 0.0002) | 92.10% (-0.14 ± 0.08) |
| INT4, prompts in exact halves (production's way) | 0.0770 ± 0.0057 | 90.82% |

That is for rows computed that way; a prompt's rows are only read by those after them, and there it does not show (the 13K conversation: 0.0413 and 0.0419).

Files: `quality/q1-int4-{0,1,2}`, `quality/q2-pack-{0,1,2}`, `quality/pp64-int4`, `quality/pp64b-{a8,half}` (`.tsv`, `.txt`), `quality/pairs.txt`.

## Speed

2026-12-31 from 18:00 (one UTC day: the chat template writes the date into the prompt), hardac1. **INT4** is production as it is served: production's own binary
(`~/src/nextsycl/dist/nextsycl` of 15:43, commit d11c67da, MD5 `b2afe671...c490`, its embedded libraries) with its card's settings on mrfakename's abliterated INT4 file; **NVFP4** is this build on
L3Digital's Heretic pack. Both: the chat server with the cards' layout (`--ctx 1048576,32768`, two sessions, chunks of 2,048, tq8 K / V, the vision tower), one request at a time, greedy, prompt cache
off, the same prompts (`bench/tasks.json`), the same DFlash 2 drafter file (Meta's INT4 GGUF), trees of 16 and the deep echo. Every run is shown, in time order; a server start each. B70: two rounds, production,
pack, pack, production, then pack, production, production, pack; B65: one round of the first kind. pp = prompt tokens a second, tg = generated tokens a second. Raw: `bench/seq.jsonl`,
`bench/chain3.txt`, `bench/srv-b1-*.log`, texts in `bench/text/` (`bin/srv.sh`, `seq.py`, `chain3.sh`, `tab.py`). Every number of production's in these notes is that binary's; only the first look (14:53,
`out/gen-prod0-*`, not quoted) ran the one before that day's deploy (`dist/nextsycl.bak-a50d5091`).

B70, pp (tok/s), drafts off:

| prompt tokens | INT4 (Q4_K) | NVFP4 | NVFP4 against INT4 |
|---|---:|---:|---:|
| 1,635 | 1,179 / 1,178 / 1,180 / 1,180 | 2,024 / 2,028 / 2,028 / 2,024 | +72% |
| 7,119 | 1,347 / 1,344 / 1,344 / 1,348 | 2,565 / 2,572 / 2,570 / 2,566 | +91% |
| 14,713 | 1,330 / 1,325 / 1,324 / 1,329 | 2,620 / 2,634 / 2,634 / 2,620 | +98% |
| 116,087 | 772 / 772 / 772 / 772 | 2,133 / 2,133 / 2,136 / 2,136 | +176% |

B70, pp (tok/s), drafts as production (DFlash2, trees of 16, the deep echo):

| prompt tokens | INT4 (Q4_K) | NVFP4 | NVFP4 against INT4 |
|---|---:|---:|---:|
| 1,635 | 1,143 / 1,163 / 1,166 / 1,165 | 1,913 / 1,988 / 1,990 / 1,980 | +70% |
| 7,119 | 1,336 / 1,341 / 1,341 / 1,344 | 2,455 / 2,513 / 2,517 / 2,506 | +86% |
| 14,713 | 1,324 / 1,324 / 1,323 / 1,328 | 2,542 / 2,575 / 2,580 / 2,561 | +94% |
| 30,495 | 1,227 / 1,224 / 1,224 / 1,226 | 2,508 / 2,540 / 2,549 / 2,526 | +107% |
| 116,087 | 770 / 772 / 772 / 772 | 2,082 / 2,097 / 2,102 / 2,096 | +171% |

B70, tg (tok/s), drafts off:

| text | INT4 (Q4_K) | NVFP4 | NVFP4 against INT4 |
|---|---:|---:|---:|
| chat | 31.0 / 31.0 / 31.0 / 31.0 | 35.5 / 35.5 / 35.5 / 35.5 | +15% |
| code | 31.0 / 31.0 / 31.0 / 31.0 | 35.5 / 35.5 / 35.5 / 35.5 | +15% |
| prose | 31.0 / 31.0 / 31.0 / 31.0 | 35.5 / 35.5 / 35.5 / 35.5 | +15% |
| Chinese | 31.0 / 31.0 / 31.0 / 31.0 | 35.5 / 35.5 / 35.5 / 35.5 | +15% |
| a 900-token edit | 30.6 / 30.6 / 30.6 / 30.6 | 34.8 / 34.8 / 34.8 / 34.8 | +14% |
| after 14,713 tokens | 28.1 / 28.1 / 28.1 / 28.1 | 31.5 / 31.5 / 31.5 / 31.5 | +12% |
| after 116,087 tokens | 21.5 / 21.5 / 21.5 / 21.5 | 23.5 / 23.5 / 23.5 / 23.5 | +9% |

B70, tg (tok/s), drafts as production (DFlash2, trees of 16, the deep echo):

| text | INT4 (Q4_K) | NVFP4 | NVFP4 against INT4 |
|---|---:|---:|---:|
| chat (accepted 187/1020, 177/1170) | 79.1 / 80.2 / 80.2 / 80.2 | 81.0 / 82.4 / 82.5 / 82.3 | +3% |
| code (accepted 218/766, 204/797) | 107.5 / 108.8 / 108.7 / 108.7 | 124.2 / 125.6 / 125.8 / 125.5 | +16% |
| prose (accepted 175/1200, 171/1260) | 67.5 / 68.2 / 68.2 / 68.3 | 76.3 / 76.8 / 76.9 / 76.8 | +13% |
| Chinese (accepted 186/1110, 170/1290) | 72.2 / 73.6 / 73.6 / 73.6 | 73.4 / 74.8 / 74.9 / 74.7 | +2% |
| a 900-token edit (accepted 836/1356, 852/1462) | 240.4 / 243.5 / 243.3 / 243.3 | 267.8 / 269.9 / 270.1 / 269.8 | +11% |
| after 14,713 tokens (accepted 183/1080, 187/1051) | 59.5 / 60.7 / 60.7 / 60.6 | 70.5 / 71.6 / 71.6 / 71.6 | +18% |
| after 116,087 tokens (accepted 178/1230, 183/1110) | 38.5 / 39.4 / 39.4 / 39.4 | 47.4 / 48.1 / 48.1 / 48.1 | +22% |

(B70: texts that differ between a file's runs, drafts off and on: none)

B65, pp (tok/s), drafts off:

| prompt tokens | INT4 (Q4_K) | NVFP4 | NVFP4 against INT4 |
|---|---:|---:|---:|
| 1,635 | 871 / 864 | 1,406 / 1,416 | +63% |
| 7,119 | 953 / 948 | 1,714 / 1,736 | +81% |
| 14,713 | 914 / 912 | 1,736 / 1,765 | +92% |
| 116,087 | 468 / 468 | 1,370 / 1,377 | +194% |

B65, pp (tok/s), drafts as production (DFlash2, trees of 16, the deep echo):

| prompt tokens | INT4 (Q4_K) | NVFP4 | NVFP4 against INT4 |
|---|---:|---:|---:|
| 1,635 | 870 / 854 | 1,384 / 1,387 | +61% |
| 7,119 | 956 / 944 | 1,682 / 1,697 | +78% |
| 14,713 | 916 / 907 | 1,705 / 1,713 | +88% |
| 30,495 | 817 / 813 | 1,662 / 1,670 | +104% |
| 116,087 | 467 / 467 | 1,354 / 1,354 | +190% |

B65, tg (tok/s), drafts off:

| text | INT4 (Q4_K) | NVFP4 | NVFP4 against INT4 |
|---|---:|---:|---:|
| chat | 22.0 / 22.0 | 34.5 / 34.5 | +57% |
| code | 22.0 / 22.0 | 34.5 / 34.5 | +57% |
| prose | 22.0 / 22.0 | 34.5 / 34.5 | +57% |
| Chinese | 22.0 / 22.0 | 34.5 / 34.5 | +57% |
| a 900-token edit | 21.4 / 21.4 | 33.0 / 33.0 | +54% |
| after 14,713 tokens | 19.6 / 19.6 | 28.8 / 28.8 | +47% |
| after 116,087 tokens | 14.4 / 14.4 | 18.8 / 18.8 | +31% |

B65, tg (tok/s), drafts as production (DFlash2, trees of 16, the deep echo):

| text | INT4 (Q4_K) | NVFP4 | NVFP4 against INT4 |
|---|---:|---:|---:|
| chat (accepted 190/1020, 177/1170) | 52.4 / 52.1 | 66.3 / 67.0 | +28% |
| code (accepted 191/991, 204/797) | 54.6 / 54.5 | 101.6 / 101.7 | +86% |
| prose (accepted 179/1215, 170/1275) | 44.2 / 44.2 | 61.6 / 61.7 | +39% |
| Chinese (accepted 178/1155, 171/1275) | 46.1 / 46.2 | 61.0 / 61.5 | +33% |
| a 900-token edit (accepted 831/1683, 852/1462) | 119.5 / 119.8 | 214.0 / 214.0 | +79% |
| after 14,713 tokens (accepted 181/1125, 187/1035) | 37.6 / 37.6 | 54.6 / 54.6 | +45% |
| after 116,087 tokens (accepted 183/1185, 183/1110) | 25.3 / 25.3 | 32.8 / 32.9 | +30% |

(B65: texts that differ between a file's runs, drafts off and on: none)

Reading them:

- "accepted a/b, c/d": drafts kept of drafts made, INT4 then NVFP4, the first run's. The two files write different texts, so a drafted tg depends on the text too; without drafts only the speed differs.
- Runs of one file repeat to within 2%, the first drafted server of each a little lower (4% at the shortest prompt); no run was left out.
- The pack writes the same text on both cards, drafted or not. The INT4 file's differs between the B70 and the B65 (why was not looked into; oneMKL's GEMM, in its prompt passes, is a guess), the same on each card drafted or not.
- From the B70 to the B65 the INT4 file loses 29% of its undrafted tg and about half of its drafted tg on code and the edit, the pack 3% and a fifth.

The pack's own drafter (`NS_MG_DRAFT=pack`: Meta's NVFP4 release of the same DFlash 2, in the pack) against production's drafter file, this build, B70, one server each in this order
(own, file, own; `bench/own.txt`), and once on the B65 (`bench/own65.txt`; the file's column from the bench above):

| text | tg, its own drafter | tg, production's drafter file | drafts kept of made |
|---|---:|---:|---|
| chat | 84.1 / 84.9 | 82.5 | 178/1155, 177/1170 |
| code | 125.2 / 125.8 | 125.8 | 203/796, 204/797 |
| prose | 82.2 / 83.0 | 77.0 | 177/1185, 171/1260 |
| Chinese | 76.3 / 77.0 | 74.8 | 170/1275, 170/1290 |
| a 900-token edit | 293.1 / 293.3 | 270.0 | 857/1387, 852/1462 |
| after 14,713 tokens | 76.3 / 77.4 | 71.6 | 190/975, 187/1051 |
| B65: chat | 71.1 | 66.3 / 67.0 | 178/1155, 177/1170 |
| B65: code | 105.3 | 101.6 / 101.7 | 203/796, 204/797 |
| B65: prose | 69.6 | 61.6 / 61.7 | 177/1185, 170/1275 |
| B65: Chinese | 64.5 | 61.0 / 61.5 | 170/1275, 171/1275 |
| B65: a 900-token edit | 237.8 | 214.0 / 214.0 | 857/1387, 852/1462 |
| B65: after 14,713 tokens | 60.0 | 54.6 / 54.6 | 190/975, 187/1035 |

It drafts no worse and its passes are shorter (5.3 ms a step against 6.0, B70, `out/gen-pd-prose-{p,g}.err`), so the cards name it; every text is the one the pack writes without drafts.

Memory, both sessions open, during the bench (sampled every second, `bench/mem-*.txt`): VRAM used at most 24.5 GiB (pack, drafter on) against 24.9 on the B70, of 31.9; 22.4 against 22.9 without the drafter; host
MemAvailable never under 56 GiB.

GPU time of the whole port: 172 minutes of the 240 allowed (`gpu-time.txt`), no hang, no reset.

Other hardware, for context only, from Basalt's documents: on an RTX 5090 (400 W) Basalt runs this pack at tg 91 without drafts, 199 (prose) to 999 (structured output) with the drafter, and reads prompts at pp 10,268 (16K) and 5,295
(128K). None of it was run here.

## Where the time goes

Every kernel timed with the queue drained around it (`NS_MG_PROFILE=1`), B70, no drafter unless said; production's binary on its file, this build on the Heretic pack
(`out/prof-prodF.txt`, `out/prof-packF.txt`).

A 10,337-token prompt, seconds:

| part | INT4 | NVFP4 |
|---|---:|---:|
| products | 3.62 (half) | 2.58 (int8; SwiGLU inside) |
| matrices to the products' form | 1.28 | 0.46 |
| rows to the products' form, norms, gates, SwiGLU | 1.13 | 0.36 |
| attention | 1.25 | 0.28 |
| rotations, caches | 0.08 | 0.09 |
| all | 7.5 (pp 1,372) | 3.9 (pp 2,646) |

One token, ms: products 29.7 against 26.2; attention 1.44 and 1.40; all 32.7 (tg 30.6) against 28.0 (tg 35.8). A drafted step (16 nodes): verify pass 41.0 against 34.3, draft 6.2 against 5.8.

The products over their own bytes, 4 layers' matrices in turn, GB/s of weights read (the file's bytes are the same 4.5 bits a weight for both; `out/kern-f1.txt`, `out/kern-b65.txt`):

| matrix | B70, 1 row | 16 rows | 32 rows | B65, 1 row | 16 rows | 32 rows |
|---|---:|---:|---:|---:|---:|---:|
| q k v gate, 8,704 x 6,656 | 567 | 522 | 468 | 547 | 438 | 354 |
| gate and up, 39,936 x 6,656 | 590 | 550 | 517 | 587 | 520 | 443 |
| down, 6,656 x 19,968 | 574 | 544 | 440 | 565 | 450 | 324 |
| o, 6,656 x 4,096 | 564 | 523 | 505 | 510 | 365 | 305 |
| head, 202,048 x 6,656 | 599 | 547 | 526 | 596 | 540 | 439 |

(The INT4 silo's products on production's file, B70, its large matrices, at 1 / 16 / 32 rows: gate 523 / 453 / 351, down 474 / 404 / 287, head 568 / 504 / 377; `out/kern-int4.txt`.) One row is bound by
memory on both cards, 608 GB/s on paper; 32 by the unit.

A prompt chunk (2,048 rows): W8A8 197 to 243 TOPS on the B70 and 119 to 131 on the B65, exact halves through oneMKL 152 to 158 and 83 to 94 TFLOPS; the weights to int8 317 to 326 GB/s written.
The prompt attention against the museglimmer silo's: 0.77 against 2.9 ms in a 2,048 window after 6,144 positions, 11.6 against 68 ms over 42,000 tq8 keys (B70), 22.5 against 135 (B65).

## What did not pay, and traps

- **The guess that a matrix is best read in slices that stay in cache** (a chunk's rows over a slice of the weights at a time): no gain; the products are bound by the
  unit, not by memory. Taken out.
- **Thread shapes of the int8 product**: 48x32, 40x32, 24x48 and 16x64 (rows x outputs) against the 32x32 kept; prefetches 2, 3, 8 and 16 steps ahead against 4; barriers every 2 or 4 blocks.
  All within noise or worse.
- **ESIMD with 256 registers.** An ESIMD kernel compiled ahead of time gets 128 registers whatever its `grf_size<256>` property says (`grf_count: 128` in the built library's `.ze_info`,
  and wide kernels spill); a sub-group kernel compiled by IGC gets the 256 it asks for. The same is true in the `qwen4nvfp4` silo. The wide kernels here (`gemm8.cpp`, `pattn.cpp`) are therefore
  sub-group code over the unit's built-ins (`xmx.hpp`); the few-row products stay in ESIMD within 128.
- **`sycl::ext::oneapi::experimental::prefetch` to L1** compiles to a message that does not fill L1 (`uc.ca`); IGC's own `__builtin_IB_lsc_prefetch_global_uint8(p, at, 4)` does (`ca.ca`).
- **Two earlier prompt attentions**: one in ESIMD (spilled), one in sub-groups with a lane a key (3.7 KB of spill a thread, as slow as the kernel it was to replace). What works
  has a lane a query row and multiplies the transposed problem.
- **A wrong turn**: the zeros above were first put down to half overflow in the shared GEMM and "fixed" by scaling the weights down; the score did not move by a digit, and the change was taken back.

A build trap: relinking the silo under a running server or test changes the code under it (one run failed that way, `ns_mgn_w8: a shape it does not take`; it passed after).

## What is left

- **The prompt side is not NVFP4's.** The W8A8 products take folded weights in half, which the INT4 file's Q4_K blocks can be widened to just as well, and the prompt attention never sees a weight. An estimate, not a
  measurement, from the two profiles above: the same two pieces on the INT4 file would read the 10K prompt at pp 2,500 or so, nearly all of the pack's gain. They would go into a silo of the INT4 card's, and W8A8 needs
  its own quality check there.
- The pack's own **vision tower** (its MXFP8 and NVFP4 matrices) is not read; pictures use production's GGUF tower.
- **Basalt's NVFP4 K / V** (3.7 KiB a position against tq8's 6.7) and **W4A4 prompts** (their FP4 tensor cores have no counterpart here) were not tried.
- **Two cards**: the engine's layer split should take the pack (each GPU gets its silo's kernels), not run.
- **The front door**: the cards were never registered; what was run is the chat server with their settings.
- Several requests at once: one at a time was measured.

## Running it

```sh
P=/var/mnt/4TBSSD/nextsycl-models/muse-glimmer-1.5-30b-heretic-nvfp4/Muse-Glimmer-1.5-30B-Heretic-NVFP4.basalt
NS_MG_DRAFT=pack nextsycl llm generate $P --prompt-file F --ctx 131072   # the pack's own drafter; a dflash GGUF's path: that one; NS_MG_DRAFTS=0: none
nextsycl llm kernels $P                                                # the silo against plain decodes and float32 products, times
NS_MGN_HASH=1 nextsycl llm kernels $P                                  # hashes for reference/museglimmernvfp4/decode.py
nextsycl llm quality $P ref_glimmer15_bf16_assistant.safetensors --rows 16 --max-ctx 36864 --out pack.tsv
```
