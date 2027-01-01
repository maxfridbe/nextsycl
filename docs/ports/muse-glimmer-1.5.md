# Muse Glimmer 1.5 30B (abliterated) on nextsycl

mrfakename's abliterated GGUFs of Meta's Muse Glimmer 1.5 30B
([mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF),
revision `765cb7ae`, Apache-2.0; the original: meta-models/Muse-Glimmer-1.5-30B, created 2026-12-10) on the
`museglimmer` engine, with Meta's DFlash2 drafter and the vision tower (mmproj). Tested on the B70 only. Meta's NVFP4 release of the same model (Basalt's
pack), measured against the INT4 file here: [muse-glimmer-1.5-nvfp4.md](muse-glimmer-1.5-nvfp4.md).

## What 1.5 changes against 1.0

Read from the files' metadata and tensor lists (the 1.0 engine's Q4_K_M file against the 1.5 INT4 file) and from
llama.cpp master (`src/models/muse-glimmer.cpp`, `dflash.cpp`, `dflash2.cpp`, `common/speculative.cpp`,
`tools/mtmd/models/muse-glimmer.cpp`; PR 35153 for 1.5's vision and video):

| | 1.0 (The-freezer's Abliterated) | 1.5 (mrfakename's abliterated) |
|---|---|---|
| layers, width, heads | 52 x 6656, 32 / 2 heads of 128, FFN 19968 | the same, every tensor the same shape |
| attention | SWA 2048 on 3 of 4 layers (NORM rope, base 5e5), full layers NoPE, q/k norms, sigmoid gate, post norms (eps 1e-8) | the same (`rope.freq_base_swa` written, equal) |
| logits | x 0.196, tanh cap 20 | the same |
| context | 131,072 | 1,048,576 |
| tokenizer | GPT-4o split (`llama4`), 202,048 | the same split (`inkling2` / `llama4`), the same vocabulary |
| chat template | ATEM with The-freezer's persona; `Reasoning strength: low..xhigh` | Meta's own: who the model is, cutoff 2026-02-28, a numeric strength (8 / 32 / 256 / 512), a `commentary` recipient, caller text escaped, `<|patch|>` / `<|video|>` for media |
| drafter | DFlash (5 layers, taps 2/14/26/38/50, mask 201818) | DFlash2: the same plus a grouped dynamic depthwise convolution (kernel 2, groups of 16) around each layer's attention and FFN and a candidate selector (rank 256, top-16) |
| vision | none in the GGUF repo | Meta's 50-block ViT (1536, 16 heads of 96, patch 14, windows of 32 x 32 patches, 2D rope), pixel shuffle, a 3-layer adapter to 6656; image and video |

Same engine, so `llm/museglimmer` was extended: a file with Meta's 1.5 template is `muse-glimmer.1.5` to the runtime
(`nextsycl_llm::engine_arch`; `kind_15()`), which differs from 1.0 only in its prompt
(`nextsycl_tok::muse15_chat`). The drafter and vision paths switch on what the files hold. The 1.0 cards are
unchanged: the 1.0 Q4_K_M's greedy text (plain and drafted, 200 tokens) is byte-identical between production's binary
and this build.

Some 1.5 GGUFs (the Q6_K and Q8_0 here) write every tensor with four dimensions (`[6656, 202048, 1, 1]`);
`nextsycl_gguf::Tensor::dims()` drops the padding and the engine reads shapes through it.

## Files (on hardac1)

`~/models/muse-glimmer-1.5-30b/` (the home drive; the 2 TB and 4 TB drives were near their 30 GB floor):
INT4-Q4_K 15.7 GB, Q6_K 22.9 GB, Q8_0 29.6 GB, dflash 1.9 GB, mmproj 1.7 GB (sha256 checked). Q4_K_M not fetched:
the INT4 file is Meta's QAT grid at a smaller size and quality at least as good.

## Reference and parity

llama.cpp master (7e99755, CPU, with `reference/llama-dump/ns-dump.cpp`, `ns-mtmd-dump.cpp`, `ns-ocr-dump.cpp`).

Text (INT4, `llm check`, every layer; the next token):

| prompt | tokens | result_norm cosine | worst | next token |
|---|---|---|---|---|
| tiny | 6 | 0.9986 | attn_out-48 0.9981 | the same (" Paris") |
| chat (Meta's template) | 211 | 0.9976 | result_norm | the same |
| p5k (ring wrapped) | 6,153 | 0.9948 | attn_out-48 0.9893 | the same |

Q8_0 (`llm check`, chat prompt, 211 tokens): every layer's output through l_out-50 at cosine 0.9995 or more, result_norm
0.9866 (llama.cpp's last layer keeps only the rows it outputs), the next token the same.

Perplexity of `bench/v1/long.txt` as `llama-perplexity -c 512` scores it (three chunks, the second half of each;
ours: `llm generate --ids <chunk's first half> --score-ids <its second half>`, the three combined):

| quant | llama.cpp (CPU) | nextsycl (B70) |
|---|---|---|
| INT4-Q4_K (QAT) | 5.3707 | 5.318 |
| Q6_K | 5.2906 | 5.223 |
| Q8_0 | 5.2282 | 5.200 |

The INT4 file is about 2.7% above Q8_0 here (its 104 abliteration-edited tensors are re-rounded off the QAT grid).

Drafter: `llm spec-check` 0 differences (126 verify rows); drafted greedy text equals plain text byte for byte (prose
400 tokens, code 382 tokens); 1.0's drafter path unchanged (above).

Vision (the chart, 812 x 560 -> 58 x 40 patches, 580 positions): every stage against llama.cpp's graph tensors -
the embedding 1.0000, block 0 0.99999, block 7-23 >= 0.9998 (min), then a few rows move: block 31 min 0.971, block 47
min 0.759 (median 0.9998). Those rows carry the tower's massive activations (channel 1082 reaches -190,000), and
which patches carry them is chaotic in the precision: llama.cpp's CPU products quantize activations to 8 bits, ours
are half. The final rows: median 0.9993 against llama.cpp, but against our own float32 run (`NS_MG_VISION_F32=1`) min
0.9943, median 1.0000 - the half path is right; llama.cpp's CPU path is the one off. (Gemm inputs are also scaled
per row into half's range: no row needed it on these pictures.)

End to end (INT4, the B70, greedy, through `/v1/chat/completions` with image_url):

| picture | asked | answer (first lines) | tower |
|---|---|---|---|
| bar chart (800 x 560) | the bars' values | Apples 12, Bananas 7, Cherries 15, Dates 4 - all right | 580 positions, 0.59 s |
| receipt (620 x 760, text) | line items and total | 2 x Cappuccino 9.00, Blueberry muffin 3.75, Avocado toast 11.50, 3 x Sparkling water 7.20, subtotal 31.45, tax 2.52, total 33.97 - all right | 594 positions, 0.44 s |
| photo (700 x 577) | animal, breed, colour | a yellow Labrador Retriever standing in profile on grass | 525 positions, 0.41 s |
| photo (1600 x 1598, JPEG) | the cat, its eyes, background | an orange tabby, greenish-hazel eyes with slit pupils | 1,024 positions, 0.68 s |
| chart + dog photo | compare | the chart's four values and the dog, each described | both |

(llama.cpp's own CPU run of the same chart prompt gives the same values; its receipt total 33.97.)

Prompt caching (directive 1): the chart asked twice - the second request reused 743 of its 745 prompt tokens.

Video: not done. The llm contract carries pictures only (`image_tokens`); 1.5's tower takes pairs of frames (both
temporal kernels), a 2 x 2 average pool before the shuffle and `<|vid_start|>Time: X.Xs<|video|>...` prompts
(llama.cpp `mtmd-helper.cpp`) - an open item.

## Memory on the B70 (32 GB) and context

Measured by loading (`llm generate --ctx N`, then each card's own server at its `ctx` for the bench): the engine plans
the layers, the drafter, the prompt arena (made at least as large as the largest picture's tower work: about 0.35 GiB
at 1,024 positions) and the sessions from what the card reports, and refuses a session that would leave less than
1.5 GiB free. One session's largest context on the B70 (vision on in every case):

| quant | weights on the card | with the drafter | with it, chunks of 2,048 kept | without |
|---|---|---|---|---|
| INT4-Q4_K | 13.9 GiB (+1.7 the drafter) | 1,048,576 (chunks of 1,024) | 983,040 | 1,081,344 (1M + 32K; 2,048) |
| Q6_K | 20.3 GiB | 524,288 (1,024); 589,824 drops the drafter | 491,520 | 655,360 (2,048); 786,432 does not load |
| Q8_0 | 26.2 GiB | 65,536 (512); 98,304 drops it | none (16K already drops it) | 196,608 (1,024); 163,840 with 2,048; 262,144 does not load |

A prompt chunk of 1,024 rows reads prompts about 15% slower than 2,048 (below), so the cards take the most context
that keeps chunks of 2,048 (`NS_MG_CHUNK: '2048'`), giving up 3-20% of the largest: INT4 + drafter 928K + 32K (of
992K + 32K), Q6_K + drafter 448K + 32K, Q8_0 plain 128K + 32K; the INT4 and Q6_K plain cards keep 2,048 at their
largest. The Q8_0 + drafter card stays at chunks of 512 (as 1.0's Q8_0 + drafter card).

The KV cache: 13 full layers x 2 heads x 128 x (k, v) half = 13 KiB a token (13 GiB at 1M); the 39 window layers keep
rings of 2,048 + a chunk. The token embedding stays in the file (rows read a token). The cards split this into a main
slot and a 32K (16K) second one. Trained context 1,048,576 (rope only on the window layers, the full layers NoPE), so
the INT4 cards reach it.

Needles (`llm bench --needle`, the INT4 + drafter card's server at 928K + 32K, greedy):

| prompt tokens | depth | found | read |
|---|---|---|---|
| 121,800 | 10% / 50% / 90% | yes / yes / yes | 164 s each (pp ~740) |
| 929,008 | 10% | yes ("falcon-harbor-1037") | 5,057 s (pp ~184 average) |

The 929K read at 90% was stopped (another 85 minutes of the B70); the 1M-class context reads and recalls.

## Speed on the B70

`nextsycl llm bench` (benchy v1: the 20-token request and the document at 2K / 8K / 37K; greedy, 256 new tokens; a
card's own server at its ctx; the 1.0 cards' prompts count more tokens because 1.0's template carries a long persona).
These runs predate the draft trees (2026-12-24), the verify products, round 3 (2026-12-25: edits +22-40% from the echo's deep tree, the 5 tasks +3% at temperature 0) and round 4 (the tree attention after long prompts: tg +6-14% past 5K): the drafted cards' tg is higher
now and plain decode on the K-quant cards up to ~10% higher (INT4 on a drafter card 27.7 -> 30.4; Q8_0 the same) (sections below); pp is unchanged (the prompt path's products are the same):

| card (B70) | ctx | ~0.2-0.6K pp / tg | 2.2-2.5K pp / tg | 6.8-7.6K pp / tg | 32-37K pp / tg |
|---|---|---|---|---|---|
| 1.5 INT4 + drafter (card: chunks of 2,048) | 928K + 32K | 232 / 122.2 | 1,273 / 70.3 | 1,375 / 63.8 | 1,207 / 61.1 |
| 1.5 INT4 + drafter, chunks of 1,024 | 992K + 32K | 232 / 122.1 | 1,119 / 69.4 | 1,177 / 74.7 | 1,060 / 60.4 |
| 1.0 Q4_K_M + drafter (muse-glimmer-30b-q4) | 128K + 32K | 616 / 109.2 | 1,333 / 62.0 | 1,341 / 64.3 | 1,244 / 53.0 |
| 1.5 INT4 plain | 1M + 32K | 238 / 29.0 | 1,274 / 28.0 | 1,380 / 27.3 | 1,205 / 24.8 |
| 1.5 Q6_K + drafter (card: chunks of 2,048) | 448K + 32K | 219 / 93.4 | 1,236 / 57.6 | 1,349 / 55.5 | 1,190 / 49.0 |
| 1.5 Q6_K + drafter, chunks of 1,024 | 480K + 32K | 222 / 95.6 | 1,086 / 60.1 | 1,149 / 64.6 | 1,039 / 51.4 |
| 1.0 Q6_K + drafter (muse-glimmer-30b-q6) | 128K + 32K | 596 / 85.5 | 1,309 / 49.7 | 1,323 / 49.4 | 1,232 / 45.3 |
| 1.5 Q6_K plain | 608K + 32K | 225 / 20.0 | 1,241 / 19.5 | 1,355 / 19.3 | 1,190 / 18.0 |
| 1.5 Q8_0 plain (card: chunks of 2,048) | 128K + 32K | 215 / 18.1 | 1,229 / 17.9 | 1,350 / 17.8 | 1,186 / 16.7 |
| 1.5 Q8_0 plain, chunks of 1,024 | 160K + 32K | 215 / 18.2 | 1,084 / 17.9 | 1,155 / 17.8 | 1,044 / 16.7 |
| 1.0 Q8_0 plain (muse-glimmer-30b-q8-b70) | 128K + 32K | 592 / 18.4 | 1,315 / 18.1 | 1,320 / 17.9 | 1,229 / 16.9 |
| 1.5 Q8_0 + drafter | 48K + 16K | 215 / 95.5 | 873 / 55.5 | 911 / 53.8 | 826 / 48.7 |
| 1.0 Q8_0 + drafter (muse-glimmer-30b-q8-b70-draft) | 64K + 16K | 441 / 110.3 | 841 / 52.0 | 884 / 53.8 | 840 / 45.1 |

The bench's prompts differ in length between 1.0 and 1.5 (the persona), so prompt speed is compared on the same token
ids at the same chunk (`llm generate --ids`, no drafter, no vision; `NS_MG_CHUNK`; pp tok/s):

| prompt | chunk | 1.0 Q4_K_M | 1.5 INT4 | 1.0 Q8_0 | 1.5 Q8_0 |
|---|---|---|---|---|---|
| 2,048 | 1,024 | 1,305 | 1,380 | 1,274 | 1,297 |
| 16,384 | 1,024 | 1,230 | 1,229 | 1,206 | 1,202 |
| 65,536 | 1,024 | 945 | 946 | 932 | 931 |
| 2,048 | 2,048 | 1,609 | 1,613 | 1,592 | 1,589 |
| 16,384 | 2,048 | 1,410 | 1,414 | 1,399 | 1,397 |
| 65,536 | 2,048 | 1,053 | 1,055 | 1,045 | 1,045 |

At an equal chunk the prompt pass is the same speed (the same kernels; prompts run as half GEMMs whatever the
quant): the 1.5 cards' slower prompts were their chunk of 1,024, now 2,048 on every card but Q8_0 + drafter.

Drafts accepted 74-86% (1.0: 72-89%). Plain greedy runs (`llm generate`, 300-400 tokens): INT4 tg 29.0 vs the 1.0
Q4_K_M's 25.8; drafted prose 47 (1.0: 42-43), code 140-158 (mean 7.6 tokens a step). Where a 1.5 card is slower at
prompts it is the prompt chunk (above). Q8_0 plain tg is level with 1.0 (17.9 / 18.1): the same 8-bit weights through the
same silo products (~570 GB/s of the B70's 608); 1.5 is faster there only with its drafter.

## Draft trees (2026-12-24: Sneo's four techniques)

The user asked to try the four decode techniques of Sneo's Muse Glimmer work (github.com/oscarsantanaarias/Sneo,
`linux-port`: `src/muse.h`, `src/drafttree.h`, `src/flash.h`, `src/draftodds.h`; MIT - read for the ideas, the code here
is our own; Sneo's reported numbers: 225 tok/s mean at temperature 1 on an RTX 3090, 54 without drafts). Each is behind
a switch (`--opt-NAME` / its variable):

| technique | what was built | switch | default |
|---|---|---|---|
| 1. selector lattice | `tree::Lattice`: any (row, predecessor) scored on the host from the selector's BF16 codebooks, `<prev[p] * gate[row], next[c]> + logit[c]` - the same arithmetic as before (the line drafts are bit-identical); the tree builder reads any node's children from it (an echoed predecessor gets scores too). Sneo's shortlist puts the target's multiplier (x 0.196) and cap (20) on the logits first: an A/B switch | `NS_MG_SEL_SCALE=1` | 0 (raw, as llama.cpp's `build_dflash2_selector`; the drafter's file has no cap key) |
| 2. tree verify | `tree::build` (best-first: a child's value = the chance of reaching its parent x the selector's softmax; at a temperature a node's first child is drawn from that q, decided before the draw), one pass over up to 32 nodes with tree attention (silo `ns_mg_attn_tree` / `ns_mg_tq_attn_tree`, positions by depth `ns_mg_tree_rope`), the path's rows moved down (`ns_mg_keep_path`), the drafter fed the path's features. Greedy: each node's argmax, down the child it names. A temperature: a drawn child kept with min(1, p/q), else a draw from the residual max(0, p - q) (p: plain sampling's top-256 / top-p distribution from `ns_mg_top256`) - every committed token is distributed as plain sampling's | `NS_MG_TREE=N` (0: the old line), `NS_MG_TREE_ACCEPT=match` (the old draw-and-match rule), `NS_MG_TREE_FLOOR` | 16 nodes, min(1, p/q) |
| 3. echo | `tree::Echo`: each pair of tokens' places in the conversation (kept in step with the session's tokens), the next token voted by the square of the match's length; a match of 3+ tokens adds a fixed child weighted 1 - 0.7^(len - 1) x its share | `NS_MG_ECHO=1`, `NS_MG_ECHO_BASE`; `NS_MG_ECHO_DEEP` | off in the usual trees; its 32-node deep tree for long copies on (round 3, "Edits" below) |
| 4. multi-row verify | the activations' layout as groups of 16 columns, the products up to 32 columns (`ns_mg_mmvq`, `ns_mg_kr_mmvq`): one launch whose neighbouring work-groups take the two groups of the same rows (the weights from memory once) | `NS_MG_WIDE=interleave|split` | interleave |

**Exactness.** A tree node's logits are its one-row pass's, bit for bit: the tree attention stages the chunks that hold
positions from p0 on a row at a time with that row's ancestors placed at their depths (its scores and its P V taken
alone, the other rows' P zero; the context's chunks shared as always), and the 32-column products are each column's
16-column product. `llm spec-check --tree` (a tree whose one path is the greedy text, side branches between its nodes):
0 of 64 path rows differ at 16 and at 32 nodes; linear `spec-check --rows 16` 0 of 400. Greedy text is byte-identical
to the old line's in every configuration below (5 tasks x 256 tokens, and edit / code at 900). `llm kernels`: 32 columns
== 2 x 16 for every matrix.

**The cost of rows** (the B70, the INT4 card, a verify pass a step as `llm generate` reports it, prose):

| rows | 1 (plain) | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 32 (`split`) |
|---|---|---|---|---|---|---|---|---|---|
| verify pass, ms | 34.7 | 37.0 | 37.7 | 39.1 | 42.5 | 43.6 | 63.8 | 64.6 | 70.0 |
| x one row | 1.00 | 1.07 | 1.09 | 1.13 | 1.22 | 1.26 | 1.84 | 1.86 | 2.02 |
| tokens kept a step | 1 | 1.79 | 2.63 | 3.31 | 4.06 | 4.09 | 4.37 | 4.37 | 4.37 |

(Sneo on the 3090: 8 rows ~1.9 x one.) Products (`llm kernels`, GB/s of weights, Q4_K): 16 columns ~400 (ffn), 32
columns interleaved ~235, two products of 16 ~210; 1-8 columns ~480. Past 16 the weight unpack (shifts and masks into
local memory a row of tiles at a time) bounds them, and both groups' work-groups unpack. Two attempts at unpacking once
for 32 tokens (a second group of A tiles in the same work-group; four tiles of 8) ran at ~50 GB/s: their accumulators
left the registers. So 32 nodes keep more tokens a step but cost more than they keep (below), and the default is 16.

**Speed** (`nextsycl llm serve` of the build copy, INT4-Q4_K + drafter, the B70 alone, tq8 caches, chunks of 2,048;
five tasks: code writing, an edit of a given 100-line file (reply = the whole file), prose, Q&A, a 10K-token document
question; 256 new tokens; temperature 0 once, temperature 1 (top_p 0.95) seeds 7, 8, 9 averaged; tg = generation
tok/s from the server's timings, "len" = mean accepted length, tokens committed a step; each configuration run twice
on different servers, the numbers within 1-2%):

| config | code | edit | prose | Q&A | long doc | mean tg |
|---|---|---|---|---|---|---|
| **temperature 0** | tg / len | | | | | |
| plain (no drafts) | 28.9 / 1 | 28.7 / 1 | 28.9 / 1 | 28.9 / 1 | 26.9 / 1 | 28.5 |
| the line (before) | 72.1 / 4.27 | 95.8 / 6.56 | 50.8 / 2.53 | 60.3 / 2.98 | 83.8 / 5.22 | 72.5 |
| tree 16 | 81.8 / 4.13 | 101.5 / 7.53 | 64.0 / 3.24 | 68.2 / 3.56 | 89.5 / 6.10 | **81.0** (+12%) |
| tree 16 + echo | 80.3 / 4.06 | 99.3 / 7.11 | 63.2 / 3.20 | 68.2 / 3.56 | 85.9 / 5.22 | 79.4 |
| tree 32 + echo | 55.6 / 4.57 | 71.9 / 8.53 | 43.1 / 3.51 | 43.7 / 3.66 | 56.9 / 6.56 | 54.2 |
| tree 16, `sel-scale` | 50.9 / 2.61 | 63.7 / 3.46 | 42.1 / 2.15 | 49.5 / 2.53 | 49.3 / 3.05 | 51.1 |
| the line, `sel-scale` | 49.6 / 2.81 | 70.1 / 3.82 | 41.6 / 2.05 | 46.5 / 2.33 | 57.8 / 3.46 | 53.1 |
| **temperature 1** | | | | | | |
| the line (before: draw, then match) | 51.8 / 2.67 | 84.5 / 4.54 | 46.8 / 2.36 | 65.5 / 3.43 | 62.2 / 3.57 | 62.2 |
| tree 16 (min(1, p/q)) | 74.0 / 4.06 | 100.6 / 6.19 | 61.4 / 3.11 | 75.7 / 4.11 | 73.2 / 5.22 | **77.0** (+24%) |
| tree 16, `tree-accept=match` | 66.1 / 3.52 | 94.0 / 5.26 | 53.4 / 2.87 | 73.5 / 3.90 | 76.5 / 5.02 | 72.7 |
| tree 16 + echo | 70.5 / 4.02 | 101.0 / 5.33 | 56.0 / 2.95 | 67.6 / 3.66 | 72.9 / 4.65 | 73.6 |
| tree 32 + echo | 48.9 / 4.06 | 62.0 / 6.74 | 40.9 / 3.37 | 45.3 / 3.82 | 46.5 / 4.88 | 48.7 |
| tree 16, `sel-scale` | 47.5 / 2.50 | 55.3 / 2.98 | 43.8 / 2.31 | 45.4 / 2.37 | 43.8 / 2.75 | 47.2 |

The edit and the code task again with 900 new tokens (the 256 above are half reasoning; the file's copy barely starts):

| config | code t0 | edit t0 | code t1 | edit t1 |
|---|---|---|---|---|
| the line | 78.3 / 3.93 | 183.7 / 10.34 | 82.4 / 4.26 | 166.2 / 9.54 |
| tree 16 | 91.1 / 4.74 | 186.7 / 11.11 | 103.3 / 5.40 | 186.8 / 10.98 |
| tree 16 + echo | 85.5 / 4.46 | 180.6 / 10.23 | 88.9 / 4.85 | 200.9 / 11.20 |
| tree 32 + echo | 59.3 / 5.00 | 155.5 / 13.43 | 58.6 / 4.96 | 137.0 / 11.07 |

What it says:
- **Trees** are the gain: +12% at temperature 0, +24% at temperature 1 (min(1, p/q) keeps more drafts than drawing p and
  matching: 77.0 vs 72.7 with the same tree).
- **The lattice**: llama.cpp's raw logits are right for this drafter; Sneo's scaled and capped ones halve the accepted
  length here (2.61 vs 4.13).
- **The echo** gains edits at a temperature (201 vs 187 at 900 tokens) and loses a few percent elsewhere: the DFlash
  drafter sees the target's features of the whole context and copies a file well already (the line alone reaches 10
  tokens a step on the edit), and in 16 nodes an echo child displaces a selector child. Off by default.
- **32 nodes** keep 5-30% more tokens a step (an edit 13.4 vs 11.1) but a 32-row pass costs 1.5 x a 16-row one: slower
  until the products unpack once for both groups (2026-12-25: they do, a 32-row pass 1.24 x a 16-row one, and 32 nodes
  still lose - "Verify products, planners and the echo" below).
- Against Sneo's 3090 numbers: our plain decode is 28.5 tg (Sneo 54: the 3090's 936 GB/s against the B70's 608, and its
  CUDA products), the tree 77 at temperature 1 (Sneo 225, with 32 cheap rows and a fitted planner).

The tree is built in 0.04-0.08 ms a step (host); the rows' move-down runs in ~half the steps (a path off the first
children). Runs: hardac1 `~/src/mgtree-bench` (run.sh, ask.py, table.py; results-*.jsonl).

## Verify products, planners and the echo (2026-12-25)

A round on the ideas of nextcuda's port of the same model (deepthought1's write-up; its code read for ideas only, nothing
copied): products that decode the weights straight into the matrix unit's operands, Sneo's fitted planner, the echo.
Every run below is from one UTC day (the template writes the date into the prompt), the B70 alone, the INT4-Q4_K card +
drafter unless named, tq8 caches, chunks of 2,048. pp = prompt, tg = generation (tok/s).

### The products at verify widths

The K-quant product (kq.cpp kmmvq) unpacked each lane's weight row into local memory and loaded it back as the DPAS's B
operand - an identity on the registers: the packed B layout holds a column's 32 values as 8 dwords, which is what the lane
already has. The new one (`kfrag`, the default; NS_MG_KQ_FRAG=0 the old) hands the registers to the instruction through
its built-in (`intel_sub_group_i8_i8_matrix_mad_k32`, cl_intel_subgroup_matrix_multiply_accumulate, declared in the
silo's dpas.hpp; joint_matrix only loads operands from memory) and the tokens' quants as block reads: no tile, no
barrier. Tokens in tiles of 8 rows, the last of 1, 2, 4 or 8 (a shorter instruction for fewer tokens: a 12-token pass is
8 + 4), two sets of sub-groups a work-group from 2 tokens on (the second reads the tokens' quants from the cache). Q8_0
(mmvq.cpp): 17-32 columns in one work-group, the weight tile loaded once for both groups of 16 (was two work-groups).

**Exactness.** The same groups a sub-group in the same order, the same float steps (fma(dot, row scale x token scale,
sum), the minimums apart, then the subtraction) and the same sum of the sub-groups' parts: every output is the old
kernel's bit for bit at every count of tokens. `llm kernels` now times every distinct matrix of a file and compares the
default to the reference (`ns_mg_kr_mmvq_ref`, `ns_mg_mmvq_ref`) at 1..32 columns: equal on every matrix of the INT4,
Q6_K and Q8_0 files. `llm spec-check`: trees of 16, 21 and 32 nodes 0 of 64 path rows differ; the line at 12 rows 0 of
348, at 16 rows 0 of 400. The greedy text of every run below (5 tasks x 256 tokens, edit and code x 900) is byte for byte
the same with the old products and the new and in every tree configuration.

`llm kernels` (GB/s of weights; kfrag / the old kernel, one session):

| matrix | 1 | 2 | 8 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| INT4 ffn_gate 19968 x 6656 | 522 / 482 | 527 / 480 | 500 / 472 | 453 / 403 | 379 / 236 | 350 / 233 |
| INT4 ffn_down 6656 x 19968 | 451 / 467 | 444 / 475 | 427 / 473 | 375 / 401 | 307 / 235 | 289 / 234 |
| INT4 output 202048 x 6656 | 569 / 522 | 570 / 521 | 545 / 513 | 502 / 430 | 415 / 235 | 377 / 232 |
| Q6_K ffn_gate | 542 / 477 | 537 / 475 | 514 / 471 | 466 / 405 | 402 / 235 | 364 / 232 |
| Q6_K ffn_down | 529 / 510 | 507 / 501 | 502 / 501 | 438 / 437 | 367 / 248 | 370 / 246 |
| Q8_0 ffn_down | 554 / 554 | 555 / 553 | 549 / 548 | 547 / 546 | 519 / 441 | 516 / 440 |

(The small matrices read faster than memory here: they stay in the cache over the bench's repeats.) The INT4 ffn_down
is the one matrix the old kernel reads faster up to 16 tokens, so Q4_K rows of 16,384+ inputs (the target's down, the
drafter's down and fc) keep it there (NS_MG_KQ_REF_K, default 16384; 0: kfrag everywhere; the same sums either way):
every verify pass 0.2-0.9 ms faster, tg +2% at both temperatures (below). Past 16 tokens the products are still ~35%
under one token's speed: per token and row the float steps (a conversion, the scale product, two fused multiply-adds)
are fixed by the bits.

**A verify pass** (`llm generate`, prose, a step's pass: 1 row without drafts, 2-16 the line, 24/32 trees grown full;
ms, the old products -> the new):

| rows | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| ms | 36.3 -> 33.1 | 36.9 -> 33.8 | 37.0 -> 34.7 | 38.0 -> 36.0 | 43.0 -> 38.6 | 44.2 -> 40.4 | 64.0 -> 47.2 | 64.8 -> 50.1 |
| x one row (new) | 1.00 | 1.02 | 1.05 | 1.09 | 1.17 | 1.22 | 1.43 | 1.51 |

(Rows past 1 also gain the pass's q and k normed straight from the stacked q/k/v/gate product, two copies a layer fewer.)
Plain decode on a drafter card (NS_MG_DRAFTS=0): tg 27.7 -> 30.4.

**Tried and dropped** (each checked bit for bit, timed in `llm kernels`): two row tiles a sub-group sharing the tokens'
loads (spills: 16 tokens 434 -> 333 GB/s); the minimums' sums in a second pass to free registers for that (32 tokens 184);
the scales read as words (5% slower to 16 tokens); the next step's weights loaded ahead (no gain to 16, spills past); four
sets a work-group (as two).

### Speed (5 tasks, 256 tokens, as "Draft trees" above; temperature 1 seeds 7, 8, 9)

| config | code | edit | prose | Q&A | long doc | mean tg |
|---|---|---|---|---|---|---|
| **temperature 0** | tg / len | | | | | |
| tree 16, the old products (the build before this round) | 77.0 / 5.33 | 101.0 / 7.76 | 59.7 / 3.32 | 72.1 / 3.76 | 86.3 / 5.95 | 79.2 |
| tree 16, the old products (NS_MG_KQ_FRAG=0), the rest of this round (run beside the final) | 78.8 / 5.33 | 101.5 / 7.76 | 60.5 / 3.32 | 72.9 / 3.76 | 89.3 / 5.95 | 80.6 |
| tree 16, the first new products (the rows below ran with them) | 80.1 / 5.33 | 103.0 / 7.76 | 61.5 / 3.32 | 74.1 / 3.76 | 90.4 / 5.95 | 81.8 |
| tree 16, the final products, down on the reference (NS_MG_KQ_REF_K=0) | 82.7 / 5.33 | 106.3 / 7.76 | 63.5 / 3.32 | 76.5 / 3.76 | 93.0 / 5.95 | 84.4 |
| **tree 16, the final products** | 84.3 / 5.33 | 108.3 / 7.76 | 64.8 / 3.32 | 78.0 / 3.76 | 94.4 / 5.95 | **86.0** (+8.6%) |
| tree 8 | 77.2 / 3.82 | 99.1 / 5.02 | 65.0 / 3.08 | 72.3 / 3.24 | 87.4 / 4.65 | 80.2 |
| tree 12 | 83.9 / 4.92 | 103.7 / 5.45 | 61.2 / 3.20 | 72.1 / 3.56 | 88.2 / 5.45 | 81.8 |
| tree 24 | 74.2 / 4.57 | 98.1 / 6.74 | 57.1 / 3.51 | 70.7 / 4.06 | 79.0 / 6.40 | 75.8 |
| tree 32 | 67.7 / 4.65 | 88.9 / 7.76 | 51.2 / 3.51 | 68.5 / 4.41 | 72.3 / 6.56 | 69.7 |
| tree 32, Sneo's planner + floors | 75.3 / 4.92 | 95.2 / 6.24 | 56.5 / 3.08 | 68.0 / 3.76 | 74.2 / 5.12 | 73.8 |
| tree 32 cut by measured costs | 80.3 / 4.41 | 105.8 / 7.31 | 60.5 / 3.32 | 74.4 / 3.88 | 87.0 / 5.95 | 81.6 |
| the same, Sneo's planner | 77.2 / 4.65 | 98.0 / 4.92 | 55.9 / 2.61 | 68.8 / 3.28 | 78.0 / 4.34 | 75.6 |
| tree 16 + echo (max) | 84.1 / 5.45 | 108.6 / 6.92 | 62.0 / 3.24 | 75.5 / 3.71 | 95.2 / 6.10 | 85.1 |
| **temperature 1** | | | | | | |
| tree 16, the old products (the build before this round) | 65.6 / 3.56 | 109.6 / 6.56 | 56.8 / 3.10 | 66.7 / 3.73 | 70.2 / 4.71 | 73.8 |
| tree 16, the old products (NS_MG_KQ_FRAG=0), the rest of this round | 67.5 / 3.56 | 111.1 / 6.56 | 57.9 / 3.10 | 67.3 / 3.73 | 71.8 / 4.71 | 75.1 |
| tree 16, the first new products | 68.6 / 3.56 | 112.6 / 6.56 | 58.8 / 3.10 | 68.4 / 3.73 | 72.7 / 4.71 | 76.2 |
| tree 16, the final products, NS_MG_KQ_REF_K=0 | 70.8 / 3.56 | 116.1 / 6.56 | 60.7 / 3.10 | 70.6 / 3.73 | 74.7 / 4.71 | 78.6 |
| **tree 16, the final products** | 72.2 / 3.56 | 118.4 / 6.56 | 61.9 / 3.10 | 71.9 / 3.73 | 75.8 / 4.71 | **80.0** (+8.4%) |
| tree 8 | 73.2 / 3.38 | 100.7 / 5.05 | 59.7 / 2.80 | 70.9 / 3.35 | 82.0 / 4.29 | 77.3 |
| tree 12 | 63.2 / 3.38 | 100.5 / 5.41 | 63.0 / 3.15 | 75.7 / 3.86 | 67.5 / 4.24 | 74.0 |
| tree 24 | 65.9 / 4.27 | 109.4 / 6.92 | 53.6 / 3.13 | 63.1 / 3.90 | 63.2 / 5.61 | 71.0 |
| tree 32 | 55.7 / 3.62 | 87.8 / 7.46 | 51.7 / 3.40 | 57.6 / 3.84 | 52.0 / 4.60 | 61.0 |
| tree 32, Sneo's planner + floors | 66.7 / 3.78 | 93.6 / 6.56 | 55.8 / 3.12 | 68.7 / 4.00 | 64.1 / 5.15 | 69.8 |
| tree 32 cut by measured costs | 74.1 / 3.94 | 83.8 / 5.37 | 49.8 / 2.61 | 64.0 / 3.48 | 73.8 / 4.54 | 69.1 |
| the same, Sneo's planner | 70.5 / 3.41 | 110.3 / 6.10 | 64.3 / 3.12 | 71.6 / 3.71 | 65.1 / 3.78 | 76.4 |
| tree 16 + echo (max) | 68.5 / 3.48 | 98.5 / 6.05 | 58.9 / 2.98 | 70.3 / 3.64 | 76.9 / 4.92 | 74.6 |

(The final products against the old ones run side by side: +6.7% / +6.5%; against the build before this round +8.6% /
+8.4%, the rest being the q / k copies gone. Two runs of tree 16 on different servers: 81.6 / 81.8 and 76.0 / 76.2; the
final build on two servers: every task within 0.02 tok/s. "The first new products" are kfrag before the
partial last tile: rewriting it with the last tile apart compiled faster - the 16-row pass 42.7 -> 41.2 ms with the q / k
copies gone - and the INT4 down on the reference added 2%.) At temperature 1 a task moves by 5-10% from one set of seeds
to the next (tree 8's long doc 82.0 against 72.7 is a seed effect, not the tree): only differences of several percent in
the mean count.

What it says:
- **The products** gain 8.6% at temperature 0 and 8.4% at 1 (the 16-row pass 44.2 -> 40.4 ms, the drafter's 16-row
  products alike), the text unchanged.
- **32 nodes still lose.** A 32-row pass now costs 1.24 x a 16-row one (was 1.47 x), but 32 nodes keep only ~5% more
  tokens a step (prose 3.51 against 3.32, Q&A 4.41 against 3.76, code 4.65 against 5.33 - a step's boundary moves the next
  draft), so 16 stays the default. Sizes 8-16 are within ~3%; 24 loses.
- **Sneo's planner** (NS_MG_PLAN=net: its 15-32-4 network on the lattice's 16 candidates, the echo's vote and the
  target's recent entropy, weights fitted for its own setup; floors 0.01 / 0.03 / 0.05 at 8 / 16 / 24 nodes) prices the
  children worse than the selector's softmax here: shorter accepted runs (edit 6.24 against 7.76) in bigger trees.
- **The cut by measured costs** (NS_MG_TREE_GROW=cost: grown to 32, cut at 8 / 16 / 24 / 32 rows where the expected
  tokens a millisecond are most, the passes' costs measured as it runs) ties the 16-node tree at temperature 0 and loses
  at temperature 1, where the drawn child's value (its acceptance guess) misprices the deeper nodes.

### The echo

Ours voted as nextcuda's (each earlier place of the last pair, by its match's length squared) but blended its token into
the selector's chances, from 3 tokens on. NS_MG_ECHO_MIX=max (new) offers it at the larger of its own chance (0.3 / 0.5 /
0.65 / 0.8 / 0.9 for a match of 2 / 3 / 4-5 / 6-11 / 12+ tokens, times its share of the votes) and the selector's, from a
pair on, the other children untouched. The edit and the code task at 900 new tokens (tg / len; temperature 1 seeds 7, 8,
9; the last two rows seeds 7 to 11):

| config | edit t0 | edit t1 | code t0 | code t1 |
|---|---|---|---|---|
| tree 16 | 193.0 / 11.25 | 171.1 / 10.23 | 99.5 / 5.03 | 85.3 / 4.49 |
| tree 16 + echo (blend) | 189.1 / 10.47 | 192.0 / 11.49 | 94.0 / 4.71 | 87.8 / 4.69 |
| tree 16 + echo (max) | 195.6 / 11.39 | 204.3 / 11.89 | 100.6 / 5.03 | 97.7 / 5.09 |
| tree 32 + echo (blend) | 200.5 / 13.43 | 150.7 / 9.93 | 81.4 / 5.17 | 79.8 / 5.20 |
| tree 32 + echo (max) | 204.1 / 14.75 | 172.6 / 11.79 | 83.9 / 5.33 | 85.3 / 5.59 |
| tree 32 cut by costs + echo (blend) | **220.4** / 13.04 | 181.7 / 10.76 | 90.7 / 4.86 | 92.6 / 4.83 |
| tree 32 cut by costs + echo (max) | 209.7 / 14.29 | 193.0 / 12.05 | 94.2 / 5.14 | 111.1 / 5.76 |
| tree 16 (seeds 7-11) | | 180.2 / 10.51 | | 88.4 / 4.62 |
| tree 16 + echo (max) (seeds 7-11) | | 168.4 / 9.64 | | 84.0 / 4.42 |

Why ours did not gain like nextcuda's (12-15 x on edits): their edits run echo chains up to 31 deep in 32-row passes, and
their ratios are against a plain decode held to their tile products' arithmetic. Here the DFlash drafter already copies
a file 11 tokens a step at 16 nodes; a chain past the drafter's 15 rows needs a 32-row pass (1.24 x), and the cut by costs
with the echo is the only configuration that turns it into speed on the edit at temperature 0 (220 against 193, +14%)
while it loses on code (91 against 100). With the max rule the echo gains 4% on the 5 tasks at temperature 0 (85.1 against
81.8) but loses at temperature 1 (73.7 against 75.9 over seeds 7-11; the 900-token edit 168 against 180): **the echo stays
off by default.** (Later the same day: those temperature-1 runs had an echo with no text - every request after a task's
first restored its prompt from the cache's checkpoint, which kept no tokens - and the 16-node cap, not the drafter, bounded
the copy. "Edits: the echo's deep tree" below.)

### Acceptance at temperature 1 (16-node tree, the new products, seeds 7-11)

| rule | code | edit | prose | Q&A | long doc | mean tg |
|---|---|---|---|---|---|---|
| min(1, p/q), a drawn child (default) | 68.3 / 3.44 | 102.7 / 5.59 | 60.9 / 3.14 | 70.7 / 3.74 | 76.7 / 4.92 | 75.9 |
| draw and match (NS_MG_TREE_ACCEPT=match) | 74.2 / 3.80 | 100.1 / 5.79 | 59.8 / 3.04 | 73.0 / 3.93 | 80.4 / 5.33 | 77.5 |
| min(1, p/q) + echo (max) | 65.7 / 3.36 | 106.6 / 6.50 | 59.9 / 3.08 | 67.4 / 3.45 | 68.7 / 4.32 | 73.7 |
| draw and match + echo (max) | 69.9 / 3.67 | 91.6 / 5.45 | 62.7 / 3.18 | 72.1 / 3.87 | 81.3 / 5.27 | 75.5 |

Over these five seeds draw-and-match keeps a little more (77.5 against 75.9, +2%); the round before measured the
opposite over seeds 7-9 (72.7 against 77.0) - within the seeds' spread. min(1, p/q) is exact in distribution; draw and
match draws each committed token as plain sampling draws it from the same logits. The default is unchanged (the user's
choice).

### The Q6_K and Q8_0 cards with trees (the open question of the 2026-12-24 deploy)

The B70, each card + drafter (Q8_0 at chunks of 512 as its card: at 2,048 the drafter does not fit beside a 32K
context), the new products, 5 tasks x 256 tokens (temperature 1 seeds 7, 8, 9), tg / len:

| card, config | code | edit | prose | Q&A | long doc | mean tg |
|---|---|---|---|---|---|---|
| **temperature 0** | | | | | | |
| Q6_K, the line (NS_MG_TREE=0) | 53.1 / 3.32 | 72.9 / 4.65 | 39.6 / 2.44 | 45.7 / 2.81 | 48.4 / 3.51 | 51.9 |
| Q6_K, tree 16 (default) | 67.3 / 4.34 | 92.6 / 6.10 | 45.8 / 2.94 | 54.3 / 3.51 | 55.2 / 4.27 | **63.0** (+21%) |
| Q8_0, the line | 41.7 / 2.78 | 100.9 / 7.31 | 53.3 / 3.56 | 50.3 / 3.37 | 54.1 / 4.06 | 60.0 |
| Q8_0, tree 16 (default) | 57.9 / 3.94 | 115.9 / 8.83 | 61.0 / 4.20 | 57.9 / 3.94 | 59.9 / 4.74 | **70.5** (+18%) |
| **temperature 1** | | | | | | |
| Q6_K, the line | 72.4 / 3.35 | 55.7 / 3.90 | 40.5 / 2.53 | 44.0 / 2.81 | 52.8 / 3.94 | 53.1 |
| Q6_K, tree 16 | 62.0 / 3.75 | 70.5 / 4.92 | 44.1 / 2.91 | 54.6 / 3.62 | 55.8 / 4.41 | **57.4** (+8%) |
| Q8_0, the line | 37.1 / 2.49 | 51.5 / 3.90 | 36.0 / 2.41 | 42.9 / 2.90 | 50.9 / 3.88 | 43.7 |
| Q8_0, tree 16 | 45.3 / 3.13 | 67.5 / 6.14 | 41.7 / 3.00 | 50.8 / 3.59 | 50.8 / 4.11 | **51.2** (+17%) |

Trees pay on both cards: they stay on everywhere. (The Q8_0 card without its drafter, the first attempt at chunks of
2,048: tg 18.2 / 17.9, plain decode; its line and tree runs equal, as they should.)

Runs: hardac1 `/var/mnt/4TBSSD/mgr2-work/bench` (run.sh, ask.py, table.py, ltable.py; results.jsonl, srv-*.log,
text-*.txt), the pass costs `/var/mnt/4TBSSD/mgr2-work/passcost-*.txt`, the kernel tables `kernels2-*.txt`.

## Edits: the echo's deep tree, joined kernels, the drafter's candidates (2026-12-25, round 3)

A third round, on edits (nextcuda reaches ~13 x its plain decode on a file edit, this engine ~6 x) and on a verify pass's
small kernels. As above: the B70 alone, the INT4-Q4_K card + drafter, tq8 caches, chunks of 2,048, every run in one UTC
day, the baseline (ec392162) and the new build run interleaved; pp = prompt, tg = generation (tok/s). A step's parts
come from the new step log (`NS_MG_STEPLOG=FILE`: a line a step - tree size and depth, tokens kept, the root's echo
match, the wall time of the tree's building, the verify pass, the rows' move-down, the drafter's injection and the draft).

### Why the echo did not pay for edits

The 900-token edit at temperature 0, the step log of the 16-node tree: the reasoning (190 tokens) takes 42 steps of 4.5
tokens (tg 65); the file's copy (719 tokens) 47 steps of 15.3 tokens (tg 291), **44 of the 47 keeping all 16 rows**. The
copy was bound by the tree's size, not by the drafter. With 32 nodes and the echo (max) the copy took 27 steps of 26.6
tokens (18 of them all 32 rows; tg 384) - but every other step paid for 32 rows too (the reasoning tg 55 against 65, the
code task 80 against 97: the round above's "32 nodes lose").

And at temperature 1 the echo had nothing to copy: a request whose prompt came from the prompt cache's checkpoint (every
bench request after a task's first, any regenerate) started with no tokens - `restore` cleared the session's text and
checkpoints kept none - so the root's echo match was 0 on nearly every copy step. The round above's temperature-1 echo
numbers were measured so.

nextcuda's echo is the same index and vote (every place of the last pair over prompt and generated text, the latest 64,
each by its match's length squared, asked at every node with that node's path, the only offer past the drafter's rows);
what differed was its default of 31 nodes (32 rows) - a 31-token copy a pass - and that its checkpoints keep the tokens.

### The echo's deep tree (NS_MG_ECHO_DEEP, default 12)

Each tree step first grows a 32-node tree with the echo (the max rule, every child fixed: no draws spent on it). Its nodes
past the drafter's 15 rows can only come from the echo, so their count says whether this is a long copy; at least K of
them and that tree is verified, else the step's usual 16-node tree (built as before, the echo off). Verification decides
every token, so the output is exact by construction (greedy: the argmax walk; a temperature: a node without a drawn child
draws from p and follows the child naming the token - exact in distribution like the drawn children's min(1, p / q)).
Checkpoints now keep the session's tokens (one buffer after the rings; a checkpoint without it restores as before), so a
restored prompt has its text.

Which steps a deep tree pays on (the 32-node echo tree on the 900-token edit and code, t0; nodes past the 15 rows against
the tokens the step kept):

| nodes past row 15 | steps | tokens kept a step | steps keeping more than 16 |
|---|---|---|---|
| 0 | 199 | 4.91 | 0 |
| 1-3 | 10 | 8.70 | 1 |
| 4-7 | 7 | 12.71 | 2 |
| 8-11 | 3 | 14.33 | 1 |
| 12+ | 21 | 30.62 | 20 |

K = 12 and 8 took the same steps on the edit at temperature 0 (231.6 both); 12, the stricter, is the default.
In prose, Q&A and the long document a deep tree was taken in 2 of 2,135 tree steps (10 seeds at temperature 1).

### Speed (the final build against the baseline, two interleaved rounds)

The 900-token edit and code (t0; t1 seeds 7-12), tg / tokens a step:

| build | edit t0 | edit t1 | code t0 | code t1 |
|---|---|---|---|---|
| baseline, round 1 | 197.0 / 11.25 | 185.8 / 10.55 | 102.5 / 5.03 | 87.8 / 4.46 |
| **this round, round 1** | **239.6** / 14.06 | **242.0** / 16.36 | 105.9 / 5.06 | 100.0 / 5.00 |
| this round, round 2 | 239.7 / 14.06 | 242.0 / 16.36 | 105.9 / 5.06 | 100.1 / 5.00 |
| baseline, round 2 | 196.8 / 11.25 | 185.9 / 10.55 | 102.5 / 5.03 | 87.8 / 4.46 |
| nextcuda (1,100-token edit, laptop RTX A5000, IQ3_XXS, plain ~17) | 228 | 249 | | |

Plain decode (`llm generate`, no drafts, 300 tokens, twice each interleaved): tg 30.3 -> 30.5 (a pass 33.1 -> 32.9 ms:
the joined kernels at one row). The edit is now 7.9 x plain decode at both temperatures (was 6.5 / 6.1).

The deep tree is a default on every card, so the Q6_K and Q8_0 cards + drafter (Q8_0 at chunks of 512, as its card) ran
the 900-token edit and code at temperature 0 too (tg / tokens a step; the greedy text the baseline's):

| card | edit, baseline | edit, this round | code, baseline | code, this round |
|---|---|---|---|---|
| Q6_K | 160.7 / 11.54 | **199.3** / 20.93 | 101.2 / 7.03 | 105.3 / 7.09 |
| Q8_0 | 172.1 / 14.75 | **241.3** / 21.43 | 82.7 / 5.73 | 85.6 / 5.73 |

The 5 tasks at 256 tokens (t0; t1 seeds 7-11):

| build | code | edit | prose | Q&A | long doc | mean tg |
|---|---|---|---|---|---|---|
| **temperature 0** | tg / len | | | | | |
| baseline, round 1 | 84.3 / 5.33 | 108.3 / 7.76 | 64.8 / 3.32 | 78.0 / 3.76 | 94.4 / 5.95 | 86.0 |
| **this round, round 1** | 87.5 / 5.45 | 114.2 / 16.00 | 66.5 / 3.32 | 80.0 / 3.76 | 95.9 / 5.95 | **88.8** (+3.3%) |
| this round, round 2 | 87.6 / 5.45 | 114.2 / 16.00 | 66.5 / 3.32 | 80.0 / 3.76 | 95.9 / 5.95 | 88.9 |
| baseline, round 2 | 84.3 / 5.33 | 108.3 / 7.76 | 64.8 / 3.32 | 78.0 / 3.76 | 94.4 / 5.95 | 86.0 |
| **temperature 1** | | | | | | |
| baseline, round 1 | 69.6 / 3.44 | 104.9 / 5.59 | 62.3 / 3.14 | 72.2 / 3.74 | 78.0 / 4.92 | 77.4 |
| **this round, round 1** | 75.9 / 3.64 | 110.6 / 8.21 | 58.6 / 2.84 | 73.4 / 3.63 | 73.4 / 4.51 | **78.4** |
| this round, round 2 | 75.9 / 3.64 | 110.7 / 8.21 | 58.6 / 2.84 | 73.4 / 3.63 | 73.4 / 4.51 | 78.4 |
| baseline, round 2 | 70.5 / 3.47 | 110.2 / 5.92 | 61.9 / 3.10 | 71.9 / 3.73 | 75.8 / 4.71 | 78.1 |

At temperature 1 a draft tree's acceptance draws from the server's own random numbers (one stream for every request), so
a build that spends a different number of draws gets different texts from the same seeds: a task moves 5-10% from one set
of texts to another (prose's per-request tg runs 48-79). Pooled over 15 independent texts each (seeds 7-16 and a second
set), the baseline against this round: prose 58.8 / 61.5, Q&A 71.0 / 73.0, the long document 75.2 / 74.1 - no loss
beyond that noise.

Where the edit's time goes (t0, the step log; ms a step):

| build | part | steps | tokens a step | verify | draft | step | tg of the part |
|---|---|---|---|---|---|---|---|
| baseline | reasoning (190 tokens) | 42 | 4.52 | 44.1 | 6.2 | 50.9 | 64.8 |
| baseline | the file (719) | 47 | 15.30 | 45.7 | 6.3 | 52.5 | 291 |
| this round | reasoning (190) | 42 | 4.52 | 42.1 | 6.0 | 48.7 | 67.4 |
| this round | the file (715) | 27 | 26.48 | 56.4 (32 rows, 17 of 27 steps all kept) | 6.1 | 63.2 | 419 |

The reasoning is now half the edit's time; what is left there is the drafter's acceptance (4.5 tokens a step), as in prose.

### A verify pass's small kernels

`NS_MG_PROFILE=1` (each kernel timed, the queue drained around it), prose, 160 tokens, 16-node trees; ms a step (a
kernel's time over the tree steps; the products include the drafter's and the head's):

| kernel | baseline | this round |
|---|---|---|
| the products (the target's, the drafter's, the head) | 41.2 | 41.0 |
| post norms (with the next norm's quantize) | 2.25 | 2.32 (in registers: no gain) |
| tree attention (window + TurboQuant layers) | 2.34 | 2.31 |
| columns copied out of the stacked products (4 a layer) | 1.52 | - |
| q / k norms + rotations, the caches' store | 0.96 | 0.59 (joined) |
| SwiGLU's quantize | 0.73 | 0.78 (strided reads) |
| the gate's quantize | 0.44 | 0.46 |
| TurboQuant store + rotations | 0.34 | 0.34 |
| rows moved down | 0.14 | 0.12 (35% of steps, was 42%) |
| the drafter's 16 candidates | 0.29 | 0.07 |
| **the small kernels above** | **6.67** | **4.68** |
| the verify pass (profiled / not) | 46.8 / ~42.5 | 43.1 / ~41 |
| the draft (profiled) | 7.1 | 6.5 |

The joined kernels (fuse.cpp, `NS_MG_FUSE`, default on):
- `ns_mg_qkv_rope`: the q and k norms with their rotations (at depths for a tree's rows), v, and the keys and values as
  halves into the caches, from the stacked q / k / v / gate product's rows in place - one launch for the five a layer
  had (two columns copied out, q norm, k norm, the store); a TurboQuant layer gets k and v out for its own store;
- `ns_mg_xq_s`: the activations' quantize from strided rows - the attention's gate and SwiGLU's gate and up read where
  the stacked products left them (the two copies of SwiGLU's columns a layer gone: 2.5 MB at 16 rows);
- `ns_mg_post_rms_xq_r`: the post norm with a row's elements in registers and the updated row in local memory for the
  quantize (no second read of the output, no read back of x).

Each gives the bits of the launches it replaces (`llm kernels`: 1, 16 and 32 rows, every rotation and the depths, the
caches' slots wrapping: all equal). Engine A/B (t0, 5 tasks, the same build with `NS_MG_FUSE=0 NS_MG_TOP16=0` interleaved):
86.0 -> 88.3 tg (+2.6%), the greedy texts the same.

Trees line first (`tree::line_first`, `NS_MG_TREE_LINE`, default on): the line of first children first, node k at depth k,
the rest after it. A block of 8 such rows sees the positions p0 .. p0 + depth exactly as a plain pass's rows do, so the
tree attention (attn.cpp / tq.cpp: `chain`) stages its tail chunks once for the block instead of a row at a time, and a
step that keeps a prefix of the line moves no rows. The same logits (`spec-check --tree --line-first`); 88.3 -> 88.3 on
the 5 tasks, the 900-token edit 238.0 -> 239.9: within noise, kept as it costs nothing.

### The drafter

| | baseline | this round |
|---|---|---|
| the draft (step log, ms a step) | 6.1-6.3 | 5.8-6.0 |
| its 16 candidates a row (`llm kernels`, 12 logits-like rows of 202,048) | 0.231 ms (ns_topk + ns_mg_pick) | 0.049 ms (ns_mg_top16) |
| its block attention (profile, ms a step) | 0.16 | 0.16 |

`ns_mg_top16` (tree.cpp; `NS_MG_TOP16`, default on): the chunks' maxima (128 a row), the row's threshold the 16th largest
of them (at least 16 values reach it, so every one of the 16 does), the values at or above it gathered and sorted by
(value, the lower position), the first 16 in position order - ns_topk's selection exactly (`llm kernels` compares the ids,
their order and the values on random rows, tied rows and a row of one value: equal). The drafter's attention is 0.16 ms of
a ~6 ms draft (its 5 layers' products and the head over 15 rows are the rest), so it was not moved to XMX.

### Long context (the default tree after a 4K and a 16K prompt)

`llm generate` (a summary of a 4K / 16K-token document, 256 tokens, greedy, the default tree), the verify pass and tg; the
attention's share of a pass from the profile (window layers + the 13 full layers' TurboQuant tree attention):

| prompt | build | verify pass, ms | tg | attention, ms a step (share of the pass) |
|---|---|---|---|---|
| 5,100 tokens | baseline | 50.4 | 79.1 | 9.6 (18%) |
| 5,100 tokens | this round | 48.4 | 82.5 | 9.8 (19%) |
| 21,755 tokens | baseline | 57.3 | 79.0 | 16.8 (28%) |
| 21,755 tokens | this round | 56.2 | 80.9 | 17.7 (30%) |

(The "4K" and "16K" documents read as 5,100 and 21,755 tokens; the profiled passes run 2-3 ms longer.) The windowed layers'
tree attention stays at ~5.8 ms a step past 4K (2,048 keys); the full layers' grows with the context (3.9 ms a step at
5K, 11 ms at 22K). This round changed neither kernel's work; the passes are 1-2 ms shorter for the joined kernels.
nextcuda halved its 16K verify attention by staging each tile of keys once for 4 rows (64 queries) a block; here a
work-group holds 8 rows, so a 16-row pass stages the context twice - the next step for long contexts (exact: the matrix
unit's rows are independent).

### Exactness

- `llm kernels`: every matrix's default == reference at 1..32 columns; ns_mg_top16 == ns_topk + ns_mg_pick; the joined
  kernels == the launches they join (every case).
- `llm spec-check --tree`: 16 and 32 nodes, the path interleaved and the path first (`--line-first`): 0 of 64 path rows
  differ, each time.
- The greedy text of every run (5 tasks x 256 tokens, the 900-token edit and code; the edit and code on the Q6_K and
  Q8_0 cards too) byte for byte the baseline's.
- `nstest.sh`: clippy clean, 208 test groups OK.

### Tried and dropped

- The echo (max) in the usual 16-node trees as well (`NS_MG_ECHO=1 NS_MG_ECHO_MIX=max` beside the deep tree): the edit
  235 / 245 against 232 / 233, the 5 tasks 87.6 / 77.9 against 86.9 / 76.0 - within noise; off by default.
- K = 8: the same steps as 12 at temperature 0; at temperature 1 lower on three seeds (166 against 186), measured before
  the checkpoints kept their tokens, so not telling.

Runs: hardac1 `/var/mnt/4TBSSD/mgr3-work/bench` (run.sh, ask.py, table.py, ltable.py; results.jsonl, steplog-*.txt,
text-*.txt; b1.sh .. b9.sh), plain decode `plain-1.txt`, the profiles and long-context runs `/var/mnt/4TBSSD/mgr3-work/prof-*.txt` (p2.sh), the
kernel checks `kernels-*.txt`, spec-check `spec-*.txt`, the step-log reader `stepana.py`.

## Long contexts, post norms, wider passes and the B65 (2026-12-25, round 4)

A fourth round: the tree verify attention after long prompts, the post norms, what 48- and 64-row passes cost, and the
first runs on the B65. As above: the INT4-Q4_K card + drafter unless named, tq8 caches, chunks of 2,048, every run in one
UTC day, the baseline (c39b150b, the build production runs) and this round's build interleaved; pp = prompt, tg =
generation (tok/s).

### Why a tree pass's attention was slow

`llm kernels` now checks and times the tree attention (part `attn`: random queries and caches of this model's shapes, a
windowed layer of half caches and a full layer of tq8 caches after 300 .. 65,000 positions, trees of 1 .. 32 nodes - a
line, a line with branches - the default against `ns_mg_attn_tree_ref` / `ns_mg_tq_attn_tree_ref`, the kernels of before,
bit for bit). Two findings:
- The decode kernel (attn_flash without TREE: the same chunks, splits and arithmetic) took 16 rows after 65,000 positions
  in 1.40 ms, the tree kernel 2.05 ms - and one row 0.61 against 0.84 ms, with the tree's per-row tail never taken (a
  line's rows; every chunk before p0). Reading the rows' positions once instead of in every chunk (the reference read a
  row's depth from the tree's table in each chunk's softmax), the line test a row a work-item instead of every ancestor
  in turn, and the tree kernel's local memory down to the decode kernel's (the masked P over the scores) bought 3-5%:
  the code of the tail itself (a row at a time: its staging, its scores through joint_matrix_apply, a masked P) slows
  the kernel holding it by ~40%, where it never runs too.
- So a long pass's splits before the one holding p0 (none of their keys is a tree node: every row sees them as plain
  context) run on attn_flash TREE LIGHT - the tail compiled out - and only the last one or two splits on TREE (FAST: the
  above, and the rows off the line two a round: the second row's keys in the V words, its values in the K words, half
  the barriers). Under 8 context splits a pass keeps one launch (the second costs more than the tail code there). The
  splits' partials go where the reference writes them and are merged as before: the same bits (`NS_MG_ATTN_TREE=ref`:
  the old kernel).

Tree attention, ms a call (`llm kernels`, the B70; this round / before):

| layer | positions | 1 row | 16 (a line) | 16 (a tree) | 32 (a tree) |
|---|---|---|---|---|---|
| windowed (half) | 300 | 0.027 / 0.027 | 0.032 / 0.039 | 0.065 / 0.070 | 0.070 / 0.077 |
| windowed (half) | 6,000 | 0.053 / 0.049 | 0.087 / 0.112 | 0.105 / 0.123 | 0.173 / 0.250 |
| full (tq8) | 5,100 | 0.102 / 0.108 | 0.199 / 0.249 | 0.239 / 0.281 | 0.494 / 0.614 |
| full (tq8) | 21,755 | 0.271 / 0.332 | 0.674 / 0.880 | 0.694 / 0.871 | 1.285 / 1.709 |
| full (tq8) | 65,000 | 0.709 / 0.887 | 1.511 / 2.040 | 1.546 / 2.029 | 2.877 / 3.945 |

After long prompts (`llm generate`, a summary of a 5,100 / 21,755 / 79,281-token document, 256 tokens, greedy, the
default tree; the verify pass and tg unprofiled, the attention's share from the profile: the window layers' and the
13 full layers' tree attention over the tree steps; the round's first commit, before the tail's two rows a round):

| prompt | verify pass, ms | tg | attention, ms a step (share of the pass) |
|---|---|---|---|
| 5,100 tokens | 49.4 -> 46.4 | 80.4 -> **85.4** (+6.2%) | 9.8 (19.3%) -> 8.3 (16.9%) |
| 21,755 tokens | 57.5 -> 52.3 | 79.2 -> **86.3** (+9.1%) | 17.7 (30.1%) -> 14.2 (25.8%) |
| 79,281 tokens | 74.0 -> 64.3 | 51.0 -> **58.1** (+13.9%) | 35.9 (47.6%) -> 27.1 (40.6%) |

The greedy texts the baseline's, byte for byte, at every length. Per call the full layers' tree attention went 0.31 ->
0.26 ms (5.1K), 0.91 -> 0.71 (21.8K), 2.32 -> 1.70 (79K); the windowed layers' 147 -> 125 µs.

**Reading the context once.** The round's first try was a kernel of its own (rf: a sub-group a head, 8 rows and all 128
features, S and the online softmax in registers - the reference's sums in their order by shuffles - P straight into the
DPAS's A operand, 16 rows a work-group staging and decoding each chunk once for all of them, splits several a
work-group, the next chunk's loads ahead, a row off the tree's line from registers without barriers). It was exact on
every case and never faster where it counts: 16 rows a work-group against 8 changed it by at most 2% - the passes are
bound by each row's work a chunk (the softmax step every 16 keys, O's rescale, the DPAS operands through local memory),
not by reading the context (tq8 and half caches cost the same a key). "Tried and dropped" below.

### The post norms

ns_mg_post_rms_xq_r (already the post norm, the residual add, the next RMS norm and its quantize in one launch, round 3):
every load issued before the first reduction, and the quantize from the work-item's own elements (block b's 32 elements
are sub-group b mod 32's lanes' element b / 32): no local memory, no barrier but the reductions'. The sums (a work-item's
elements in turn, then the work-group's reduction) are the same, so the bits (`llm kernels`). A launch in the profile
(16-row tree passes): 22.5 -> 18.0 µs, 2.34 -> 1.87 ms a step; `llm kernels`, 16 rows: 11.7-11.9 µs against the
two-pass ns_mg_post_rms_xq's 12.4-12.6. What is left is the shape the bits fix: a row's reduction over 1,024
work-items, so a 16-row pass runs 16 work-groups on 32 Xe-cores.

### 48- and 64-row passes

The products at 48 and 64 columns as they would run today (`llm kernels`: a 32-column launch and one of the rest, the
weights read and decoded twice), GB/s of weights:

| matrix | 16 | 32 | 48 | 64 |
|---|---|---|---|---|
| INT4 ffn_gate 19968 x 6656 | 453 | 355 | 195 | 177 |
| INT4 ffn_down 6656 x 19968 | 401 | 290 | 163 | 144 |
| INT4 output 202048 x 6656 | 504 | 378 | 214 | 189 |

A 48-column pass's products cost ~1.8 x a 32-column pass's, a 64-column ~2.0 x (a 32-row verify pass ~50 ms of which
~45 the products: ~87 and ~95 ms); the tree attention doubles with the rows too (0.07-0.17 ms a layer at 32 rows below
6K positions). The 900-token edit (t0, round 3's step log): 21 deep steps carried 649 of the 905 tokens, in copies of
95, 30, 192, 28 and 304 tokens; 64-row deep passes would take them in 12 steps instead of 21 and 48-row in 15 - at
~1.7 x / ~1.55 x a 32-row step that is ~1% on the edit for 64 rows and a loss for 48. They would pay (~+9% on the edit)
only with a product that decodes the weights once for 64 tokens at about 1.5 x the 32-column cost; with every small
kernel's, the tree table's and the drafter's injection's limit of 32 rows to raise as well, not built.

### The B65

Production's build (c39b150b) on the B65 (GPU 1), each card + drafter (Q8_0 at chunks of 512, its card's), 5 tasks x
256 tokens (t0; t1 seeds 7, 8, 9 - single seeds of the shared stream: only the means of several tasks count) and edit +
code x 900; "deep off" = NS_MG_ECHO_DEEP=0:

| card, config | t0 mean tg | t1 mean tg | edit 900 t0 / t1 | code 900 t0 / t1 |
|---|---|---|---|---|
| INT4, the line (NS_MG_TREE=0) | 49.2 | 43.5 | 117.9 / 115.2 | 54.3 / 49.0 |
| INT4, tree 16 + deep (default) | **54.5** (+11%) | **55.0** (+26%) | **137.2** / **157.0** | 64.1 / 65.2 |
| INT4, tree 16, deep off | 55.3 | 53.5 | 122.6 / 115.3 | 65.0 / 59.4 |
| Q6_K, the line | 38.3 | 37.2 | 100.6 / 81.4 | 62.5 / 54.5 |
| Q6_K, tree 16 + deep (default) | **45.0** (+17%) | **40.4** (+9%) | **118.8** / 93.8 | 70.6 / 57.3 |
| Q6_K, tree 16, deep off | 45.5 | 42.9 | 107.7 / 89.9 | 71.5 / 57.7 |
| Q8_0, the line | 47.0 | 41.7 | 121.6 / 108.8 | 69.3 / 56.4 |
| Q8_0, tree 16 + deep (default) | **55.0** (+17%) | **47.3** (+13%) | **146.9** / **134.2** | 78.9 / 58.9 |
| Q8_0, tree 16, deep off | 55.2 | 56.9 | 126.0 / 111.4 | 80.3 / 70.3 |

Trees pay on the B65 as on the B70 (t0 +11-17%), and the deep tree on the 900-token edit (t0 +10-17% against deep off).
At t0 the deep tree costs the 5 tasks 0.4-1.4% here (a 32-node echo tree built each step, the odd deep step taken);
the t1 rows move with their texts. The B65 runs at ~0.6 x the B70 (INT4 t0 54.5 against 88.8).

This round's build on the B65 (INT4, interleaved, t0, texts identical): 5 tasks 55.2 -> 56.3, the 900-token edit 137.4 ->
141.1, after 5,100 tokens tg 55.8 -> 58.2, after 21,755 tg 51.8 -> 56.0. Both cards (the Q8_0 + drafter card,
`--gpu 0,1`: 28.0 GiB over the B70 and the B65, the drafter on the B70; ctx 32K for the bench; t0, texts identical): 5
tasks 57.1 -> 58.9, the 900-token edit 163.9 -> 168.7. No silo variant: nothing measured asked for other tiles on the
B65.

### Speed (5 tasks and the edit, the B70; two interleaved rounds)

| build | code | edit | prose | Q&A | long doc | mean tg |
|---|---|---|---|---|---|---|
| **temperature 0** | tg / len | | | | | |
| baseline, round 1 | 86.2 / 5.45 | 112.8 / 16.00 | 65.5 / 3.32 | 79.3 / 3.76 | 94.2 / 5.95 | 87.6 |
| **this round, round 1** | 88.6 / 5.45 | 114.8 / 16.00 | 67.0 / 3.32 | 81.0 / 3.76 | 100.1 / 5.95 | **90.3** |
| this round, round 2 | 88.6 / 5.45 | 114.9 / 16.00 | 67.3 / 3.32 | 81.0 / 3.76 | 100.7 / 5.95 | 90.5 |
| baseline, round 2 | 87.6 / 5.45 | 114.1 / 16.00 | 66.5 / 3.32 | 80.0 / 3.76 | 95.9 / 5.95 | 88.8 |
| **temperature 1** (seeds 7-11) | | | | | | |
| baseline, round 1 | 75.0 / 3.64 | 108.8 / 8.21 | 57.6 / 2.84 | 72.6 / 3.63 | 72.9 / 4.51 | 77.4 |
| **this round, round 1** | 76.7 / 3.64 | 111.5 / 8.21 | 59.1 / 2.84 | 74.1 / 3.63 | 77.1 / 4.51 | **79.7** |
| this round, round 2 | 76.8 / 3.64 | 111.7 / 8.21 | 59.3 / 2.84 | 74.3 / 3.63 | 77.2 / 4.51 | 79.9 |
| baseline, round 2 | 75.9 / 3.64 | 110.7 / 8.21 | 58.6 / 2.84 | 73.4 / 3.63 | 73.4 / 4.51 | 78.4 |

| build | edit 900 t0 | edit 900 t1 | code 900 t0 | code 900 t1 |
|---|---|---|---|---|
| baseline (rounds 1, 2) | 239.7 / 239.7 | 255.6 / 257.5 | 105.2 / 105.9 | 105.0 / 106.8 |
| this round (rounds 1, 2) | 243.5 / 243.6 | 262.5 / 262.6 | 105.6 / 105.7 | 106.6 / 107.0 |
| Q6_K: baseline / this round | 199.4 / 198.7 | | 105.2 / 104.7 | |
| Q8_0: baseline / this round | 241.8 / 242.7 | | 85.6 / 84.7 | |

+2.5% on the 5 tasks at both temperatures (the same texts: both builds draw the same numbers), the long document +5%
(10K tokens); the edit +1.6-2.3%; short contexts and the Q6_K / Q8_0 copies within noise (their attention is small). The
tail's two rows a round (the second commit): tree attention 0.450 -> 0.426 ms a token in a prose profile, the 5 tasks
89.1 -> 89.5.

### Exactness (the final build)

- `llm kernels`: every matrix's default == reference at 1..32 columns; ns_mg_top16 == ns_topk + ns_mg_pick; the joined
  kernels (the post norm among them) == the launches they join; the tree attention == the kernels of before at every
  case (windowed and tq8, 300 .. 65,000 positions, 1 .. 32 nodes, lines and trees).
- `llm spec-check --tree`: 16 and 32 nodes, the path interleaved and first: 0 of 64 path rows differ, each time.
- The greedy and seeded texts, byte for byte the baseline's: 5 tasks x 256 (t0, t1 seeds 7-11), the 900-token edit and
  code (t0, t1 seeds 7-9), the Q6_K and Q8_0 edit and code (t0) - 42 texts; the long-context summaries (5.1K, 21.8K,
  79.3K); the B65 and both-card runs above.
- `nstest.sh`: clippy clean, 208 test groups OK.

### Tried and dropped

- rf (above): v1 (one sub-group a head, 256 registers a lane) 20-30% slower than the reference at long contexts; v2 (two
  a head, the softmax turned through the sub-group's own words, O's rescale skipped when every factor is exactly 1)
  0.9-1.1 x the reference and below the final form everywhere but short lines (8/16-row lines at 300 positions 1.4-1.6 x,
  trees 0.8-1.1 x); as the decode kernel 0.6-0.75 x; as the kernel of the tail's splits only, no gain. All exact.
- Splits several a work-group (the queries loaded once for them): slower (fewer work-groups).
- The gate's and SwiGLU's quantize (ns_mg_xq_s) and the q / k norms (ns_mg_qkv_rope) with 8 blocks / heads a work-group
  instead of one: no change in the profile.

Runs: hardac1 `/var/mnt/4TBSSD/mgr4-work` - bench (run.sh with GPU / PORT, ask.py, table.py, ltable.py, g1.sh (B65),
ab.sh (the A/B rounds), g1ab.sh, both.sh, fin.sh; results.jsonl, srv-*.log, text-*.txt), the attention checks
`attn-t*.txt` (attn.sh), the long-context runs `lc-*.txt` (lc.sh), the kernel checks and spec-check `kernels-fin*.txt`,
`spec-fin*.txt` (chk.sh), the copy-run reader `runs.py`, the profiles `prof-*.txt`.

## Cards

`model-cards/llm/museglimmer_museglimmer_30b_<quant>_muse-glimmer-1.5-abliterated-<placement>[-nodraft].yml`, every
card with the vision tower (`NS_MG_VISION: '{vision}'`), the drafter by `NS_MG_DRAFT: '{draft}'`:

| quant | b70 (run) | b70-nodraft (run) | b65, b65-nodraft (run) | both |
|---|---|---|---|---|
| int4q4k | 1M + 32K (was 928K) | 1M + 32K | as the B70's (run) | - (one card holds the trained context) |
| q6k | 768K + 32K (was 448K) | 1M + 32K (was 608K) | as the B70's (run) | - |
| q80 | 128K + 32K (was 48K + 16K; chunks of 512) | 160K + 32K (was 128K) | as the B70's (run) | 1M + 32K with the drafter (planned; run at 32K in round 4: tg 57-59 on the 5 tasks at t0) |

The B65 has the B70's 32 GB, so its plan is the same; each B65 card was run at its length too (the table under "What fits with tq8"). None is registered with the live server.

## KV quantization (TurboQuant, 2026-12-20)

The user's directive: TurboQuant KV caches on every LLM engine, the default where they pass the quality gate
(docs/kv-quant.md). **Result for Muse Glimmer 1.5: no width passes the noise-relative gate on any quant (its noise floor is zero);
the user chose tq8 as the default anyway (2026-12-21: `DEFAULT_KV_QUANT = Some("tq8")`; `NS_KV_QUANT=off` restores the
exact caches)** - the paragraphs below record the gate as run, when every card still kept the exact caches (`NS_KV_QUANT=off`; `DEFAULT_KV_QUANT = None` in `llm/museglimmer/src/engine.rs`, no card sets
the variable). The caches are there behind the switch (`NS_KV_QUANT=tq8` etc., `--opt-kv-quant`) and they are very close:
8 bits moves the next-token distributions by KL 0.0002-0.001 (top-1 the same 98-100%), 40x under the first gate's
bound - but this engine's own rounding noise is smaller still (below). The user's call (docs/kv-quant.md "Phase 2a").

**What was built** (`llm/museglimmer/src/engine.rs` `layer_tq` / `layer_rows` / the TurboQuant branch of `attention`,
the silo's `kernels/llm/museglimmer/silo/tq.cpp`, the host side in `crates/kvquant`):
- only the 13 **full-attention layers** (3, 7, ..., 51: no positions) - the 13 KiB a token of context; the 39 windowed
  layers' rings (2,048 + a chunk) stay half;
- a key or value row of 128 as a TurboQuant row at 2-6 or 8 bits (keys and values the same, or 8/6, 6/8, 6/4, 4/6,
  5/4, 4/5); the store from the normed keys and the values as the engine caches them; the queries rotated by the keys'
  rotation and the output rotated back by the values' (`ns_mg_tq_rotate`, two launches a full layer); the attention a
  copy of the silo's `attn.cpp` flash attention - prompt rows and the split form for decode rows (the same splits,
  chunks and merge: a verify row is still its one-row pass's, bit for bit) - whose staging decodes a tile's codes;
- every layout: one card, two cards (each GPU its tables), the vision tower's pictures (their positions cached like any
  other), sessions, `copy_session`, checkpoints and the prompt cache's fingerprint (`museglimmer tq8-kv nsmg-2 ...`;
  exact caches keep the old `f16-kv` string); the DFlash drafter's own caches stay half (its context is injected target
  features, and its drafts are verified exactly) - with tq8 the drafted text is the exact build's (96 of 96 tokens after
  4K of code, drafts 92 of 102 accepted, as exact);
- `NS_MG_KV_EXACT=LAYERS`: full layers kept exact under a width (the per-layer idea below);
- `off`: the old path untouched - greedy records (2 x 128 tokens) and drafted generations (96 tokens after 4K of docs
  and of code) identical to main's build (INT4, the B65).

A token of context: exact 13.00 KiB, tq8 6.70, tq6 5.08, tq4 3.45.

### The gate

As docs/kv-quant.md "The gate" (and inkling2's: the same texts, this model's tokenizer with its BOS first): each cell KL
mean / top-1 the same / perplexity (worst row's KL); one card (the B65, no drafter, the vision tower loaded).

**The noise floor is zero on the other card.** This engine's exact caches give the same logits bit for bit on the B70
as on the B65 (INT4: KL 0.00000, top-1 100% at every length of both texts), so "the exact caches on the other card",
the one-card noise run, cannot hold any width. The other rounding-only runs (the exact caches, the same card):

| INT4-Q4_K, exact caches run another way | docs 4K | 32K | 128K | code 4K | 32K | 128K |
|---|---|---|---|---|---|---|
| on the B70 (the gate's noise run) | 0 / 100% | 0 / 100% | 0 / 100% | 0 / 100% | 0 / 100% | 0 / 100% |
| prompt chunks of 1,024 (the cards' 2,048) | 0.00029 / 99.2% | 0.00027 / 99.6% | 0.00022 / 99.2% | 0.00031 / 99.6% | 0.00018 / 100% | 0.00022 / 99.6% |
| the scored text through the prompt path (`NS_SCORE_ROWS=32`) | 0.00021 / 99.6% | 0.00020 / 99.6% | 0.00019 / 98.8% | 0.00025 / 98.8% | 0.00018 / 100% | 0.00017 / 100% |
| Q6_K, prompt chunks of 1,024 | 0 / 100% | 0 / 100% | 0 / 100% | 0 / 100% | 0 / 100% | 0 / 100% |

Even against the largest of these, nothing passes:

**INT4-Q4_K, docs** (exact perplexity 8.4516 / 6.4789 / 3.7463):

| caches | 4K | 32K | 128K | greedy code; story (agreement) |
|---|---|---|---|---|
| tq4 | 0.00641 / 96.5% / 8.4514 (0.0475) | 0.00669 / 97.7% / 6.5572 (0.0745) | 0.00352 / 97.7% / 3.7595 (0.0536) | 20 (0.288); 24 (0.242) (97.41%) |
| tq6 | 0.00113 / 98.8% / 8.4506 (0.0114) | 0.00079 / 99.6% / 6.4781 (0.0050) | 0.00049 / 99.2% / 3.7359 (0.0079) | 168 (all); 118 (0.081) (98.82%) |
| tq8 | 0.00052 / 98.8% / 8.4619 (0.0069) | 0.00034 / 99.2% / 6.4776 (0.0018) | 0.00027 / 99.2% / 3.7409 (0.0058) | 168 (all); 118 (0.081) (99.76%) |

**INT4-Q4_K, source code** (exact perplexity 2.4905 / 1.5360 / 3.3501):

| caches | 4K | 32K | 128K |
|---|---|---|---|
| tq4 | 0.00885 / 95.7% / 2.4743 (0.1626) | 0.00449 / 98.4% / 1.5236 (0.2820) | 0.00619 / 94.9% / 3.3407 (0.1449) |
| tq6 | 0.00157 / 98.8% / 2.4833 (0.0748) | 0.00053 / 99.6% / 1.5333 (0.0106) | 0.00064 / 100.0% / 3.3445 (0.0074) |
| tq8 | 0.00064 / 98.4% / 2.4853 (0.0181) | 0.00025 / 100.0% / 1.5365 (0.0093) | 0.00024 / 99.6% / 3.3530 (0.0018) |

**Q6_K, docs** (exact perplexity 8.1018 / 6.0707 / 3.6840):

| caches | 4K | 32K | 128K | greedy code; story (agreement) |
|---|---|---|---|---|
| tq4 | 0.00978 / 93.4% / 8.1629 (0.1523) | 0.01192 / 95.7% / 5.9938 (0.6075) | 0.00579 / 96.9% / 3.7182 (0.1666) | 38 (0.129); 44 (0.250) (97.28%) |
| tq6 | 0.00190 / 98.0% / 8.1533 (0.0402) | 0.00137 / 98.4% / 6.0645 (0.0282) | 0.00089 / 98.8% / 3.6984 (0.0120) | 149 (all); 169 (0.088) (99.51%) |
| tq8 | 0.00096 / 98.4% / 8.0975 (0.0398) | 0.00058 / 98.0% / 6.0354 (0.0082) | 0.00043 / 99.6% / 3.6867 (0.0042) | 149 (all); 91 (0.059) (99.51%) |

**Q6_K, source code** (exact perplexity 2.3924 / 1.4969 / 3.3013):

| caches | 4K | 32K | 128K |
|---|---|---|---|
| tq4 | 0.01076 / 95.3% / 2.3551 (0.1724) | 0.00598 / 97.3% / 1.5059 (0.1840) | 0.00728 / 97.3% / 3.2867 (0.1566) |
| tq6 | 0.00177 / 98.4% / 2.3990 (0.0312) | 0.00089 / 99.6% / 1.4908 (0.0475) | 0.00126 / 97.7% / 3.2846 (0.0216) |
| tq8 | 0.00080 / 98.8% / 2.3809 (0.0178) | 0.00042 / 100.0% / 1.4958 (0.0085) | 0.00078 / 98.8% / 3.3037 (0.0249) |

**Q8_0, docs** (exact perplexity 8.1145 / 6.0361 / 3.6643):

| caches | 4K | 32K | 128K | greedy code; story (agreement) |
|---|---|---|---|---|
| tq4 | 0.00921 / 95.3% / 8.2280 (0.0840) | 0.01052 / 97.3% / 6.0831 (0.5911) | 0.00557 / 96.9% / 3.7588 (0.1335) | 12 (0.326); 17 (0.008) (98.00%) |
| tq6 | 0.00174 / 97.7% / 8.0834 (0.0524) | 0.00115 / 99.2% / 6.0447 (0.0135) | 0.00105 / 99.2% / 3.6705 (0.0201) | 21 (0.009); 17 (0.008) (98.25%) |
| tq8 | 0.00099 / 98.0% / 8.0917 (0.0449) | 0.00064 / 99.2% / 6.0575 (0.0104) | 0.00061 / 98.8% / 3.6705 (0.0286) | 21 (0.009); 82 (0.161) (99.00%) |

**Q8_0, source code** (exact perplexity 2.3759 / 1.5151 / 3.2993):

| caches | 4K | 32K | 128K |
|---|---|---|---|
| tq4 | 0.00962 / 94.9% / 2.3824 (0.1876) | 0.00664 / 96.9% / 1.5052 (0.2750) | 0.00636 / 96.5% / 3.3243 (0.0705) |
| tq6 | 0.00249 / 99.2% / 2.3853 (0.0734) | 0.00143 / 98.8% / 1.5074 (0.0749) | 0.00125 / 98.8% / 3.3047 (0.0315) |
| tq8 | 0.00163 / 99.2% / 2.3784 (0.0694) | 0.00051 / 99.6% / 1.5047 (0.0253) | 0.00046 / 99.2% / 3.3096 (0.0081) |

**Verdict.** Against the larger INT4 noise run (chunks of 1,024; bounds at 1.25x: KL <= 0.00036 / 0.00034 / 0.00028 on
the docs, 0.00039 / 0.00023 / 0.00028 on the code), tq8 is within them at 128K only: over at 4K (0.00052 docs, 0.00064
code: 1.4-1.6x the bound), at the code's 32K (0.00025 against 0.00023) and at the docs' 32K by a hair (0.00034 against
0.00034); tq6 is 2-4x the bounds, tq4 10-20x.
Q6_K and Q8_0 move more (tq8 0.0004-0.0016) and their noise floors are zero. **No width passes; every card stays
exact.** Against the first gate (KL <= 0.02, top-1 >= 95%, perplexity +1%) tq8 and tq6 would pass on every quant with
room to spare (tq8: KL 0.0002-0.0016, top-1 98-100%, perplexity within 0.6%); tq4 fails top-1 there too.

**Per-layer widths do not help here** (`sensm.sh`: tq8 on one full layer at a time, the twelve others exact, INT4 docs,
KL at 4K / 32K): layer 3 0.00036 / 0.00026, 7 0.00052 / 0.00029, 11 0.00027 / 0.00027, 15 0.00027 / 0.00028, 19 0.00023 at
4K - any one layer quantized moves the distributions about as much as all thirteen (0.00052 / 0.00034) and as much as
the prompt chunk does: ~0.0003 is this model's floor for *any* change to the context's caches, and the gate's 1.25x of
a rounding-only run sits right on it. (Inkling's sensitivity was concentrated in one slot; Muse's is not.) Keys at 8
with values exact was not tried: a single quantized layer already reaches the floor. The question for the user: whether
Muse's bit-reproducible numerics should hold it to a floor no other change to its caches can meet (docs/kv-quant.md
"Phase 2a").

### Speed, memory and the live checks (tq8, not the default; pp = prompt, tg = generation, tok/s)

Paired runs (`spd.sh`, INT4-Q4_K on the B65, no drafter, as inkling2's: n = 4 rounds, the mean paired difference and its
95% t interval):

| context | pp off | pp tq8 | pp change | tg off | tg tq8 | tg change |
|---:|---:|---:|---|---:|---:|---|
| 4K | 1,051 | 1,045 | -0.6% [-1.1, -0.0] | 18.05 | 17.99 | -0.1% [-1.1, +1.0] |
| 32K | 831 | 812 | -2.2% [-2.7, -1.8] | 16.16 | 16.04 | -0.7% [-0.9, -0.6] |
| 128K | 470 | 440 | -6.5% [-6.6, -6.3] | 12.97 | 12.60 | -2.8% [-2.9, -2.7] |

**What fits with tq8** (a test server at each card's shape, a request served, the 1.5 GiB spare kept; the B65, which
has the B70's 32 GB):

| quant | exact (the cards until 2026-12-21) | tq8 (the cards now) |
|---|---|---|
| INT4-Q4_K + drafter, chunks of 2,048 | 928K + 32K | **1,048,576 + 32K** (the trained context; 15.6 GiB loaded) |
| Q6_K + drafter, chunks of 2,048 | 448K + 32K | **768K (786,432) + 32K** (22.0 GiB loaded); 1M + 32K drops the drafter |
| Q6_K plain | 608K + 32K | **1,048,576 + 32K** |
| Q8_0 + drafter, chunks of 512 | 48K + 16K | **128K (131,072) + 32K** (28.0 GiB loaded) |
| Q8_0 plain, chunks of 2,048 | 128K + 32K | **160K (163,840) + 32K**; 192K, 224K and 256K do not load |

**Each card at its new length, 2026-12-21/22** (`nextsycl llm serve --ctx` of the card, tq8, vision on; one request filled to
the prompt context less ~3K tokens with three passphrases at 10 / 50 / 90% depth, asked for together; a request that is
not read before it generates, so pp is the whole read's average and tg the generation straight after it; the cards
shared the box with other runs, which is why the B65 reads slower than the B70):

| card | ctx (prompt, reply) | prompt tokens | VRAM free at peak | needles | pp | tg |
|---|---|---|---|---|---|---|
| INT4 + drafter, B70 | 1,048,576, 32,768 | 1,040,255 | 7.2 GiB | 3 of 3 | 153 | 18.0 |
| INT4 + drafter, B65 | 1,048,576, 32,768 | 1,040,254 | 6.9 GiB | 3 of 3 | 84 | 11.2 |
| Q6_K + drafter, B70 | 786,432, 32,768 | 779,238 | 2.9 GiB | 3 of 3 | 196 | 27.1 |
| Q6_K + drafter, B65 | 786,432, 32,768 | 779,241 | 2.9 GiB | 3 of 3 | 110 | 14.0 |
| Q6_K plain, B70 | 1,048,576, 32,768 | 1,040,255 | 3.0 GiB | 3 of 3 | 152 | 6.8 |
| Q6_K plain, B65 | 1,048,576, 32,768 | 1,040,254 | 3.2 GiB | 3 of 3 | 84 | 3.9 |
| Q8_0 + drafter, B70 | 131,072, 32,768 | 128,883 | 2.1 GiB | 3 of 3 | 561 | 52.6 |
| Q8_0 + drafter, B65 | 131,072, 32,768 | 128,883 | 2.1 GiB | 3 of 3 | 334 | 39.3 |
| Q8_0 plain, B70 | 163,840, 32,768 | 161,361 | 2.3 GiB | 3 of 3 | 639 | 13.9 |
| Q8_0 plain, B65 | 163,840, 32,768 | 161,361 | 2.3 GiB | 3 of 3 | 382 | 10.9 |

(The INT4 plain cards already had the trained 1M + 32K and are unchanged. Free VRAM is the card's 32 GiB less the most
the box's gpustat sampler saw used during the run, every 15 s. The B65 has the B70's 32 GB, so both cards take the same
lengths. The DFlash drafter stayed loaded on every drafter card.)

**Live with tq8** (a test server, INT4-Q4_K + drafter + vision on the B65 at 262144,32768): a tool call right
(`get_weather` `{"city":"Paris"}`), the chart read right (Apples 12, Bananas 7, Cherries 15, Dates 4), a second turn
reused 229 of its 246 prompt tokens, drafts accepted as usual (70/76, 100/107 on the short requests), and the needles
**3 of 3 at 248,717 prompt tokens** (pp 283, tg 18-32; each vault's request read the document again - its checkpoint,
with the DFlash drafter's whole-context caches, is over the prompt cache's 4 GiB, as with exact caches: the exact INT4
card's needles above, at 121,800 tokens, read 164 s each too).

**Toward 4 bits** (the user's request after these numbers): asymmetric widths, key centring (`NS_MG_KV_CENTER`), the
outlier split and per-layer widths, each measured - docs/kv-quant.md "Toward 4 bits". None reaches tq8's quality near 4
bits; the best ~4.75-bit point (keys 5, values 4) is about tq5's.

## Open items

- Draft trees past 16 nodes: the products decode once for 32 tokens now (2026-12-25), a 32-row pass 1.24 x a 16-row one,
  and 32 nodes keep only ~5% more tokens: still slower (a long copy takes the echo's 32-node deep tree, round 3). What is left in a 16-32-token product is the float steps a token
  and row (fixed by the bits) and, for ffn_down (6656 rows), the last of its 3.25 waves of work-groups (a work-group's 16
  rows and its K split are fixed by the bits too). A cheaper pass past 16 rows would need other arithmetic (opt-in).
- Planners: Sneo's network and the cut by measured costs are in (NS_MG_PLAN, NS_MG_TREE_GROW) and lose to the fixed
  16-node tree; a planner fitted on this engine's own lattice and costs is not done.
- The echo: its deep tree is on for long copies (NS_MG_ECHO_DEEP=12, round 3); in the usual 16-node trees it stays off
  (NS_MG_ECHO, within noise). Copies past 31 tokens a pass: 48- and 64-row passes cost ~1.8 / 2.0 x a 32-row pass's
  products with today's kernels (two launches) and would gain ~1% / lose on the 900-token edit (round 4); they need a
  product decoding the weights once for 64 tokens at about 1.5 x the 32-column cost, plus every 32-row limit raised.
- The edit's reasoning is now half its time (4.5 tokens a step, as prose): the drafter's acceptance, not the echo.
- The small kernels of a 16-row pass: the post norms 2.34 -> 1.87 ms a step (round 4: every load first, the quantize
  from registers); what is left is their shape (a row's reduction on 1,024 work-items: 16 work-groups a pass). The
  gate's and SwiGLU's quantize and the q / k norms with more work a work-group: no change.
- Long contexts (round 4): a tree pass's context splits run on the tree kernel without its tail code (tree attention
  1.16-1.37 x after 5K-65K; tg +6% / +9% / +14% after 5.1K / 21.8K / 79K); the attention is still 17% / 26% / 41% of a
  pass there. 16 rows a work-group (the context staged once) measured no gain: the passes are bound by each row's work a
  16-key chunk (the softmax step and O's rescale the bits fix), and the tail's per-row rounds (~20-40 µs a call) remain.
- The B65 (round 4): trees +11-17% at t0 on the INT4, Q6_K and Q8_0 cards, the deep tree +10-17% on the 900-token edit,
  the both-card Q8_0 card runs (57-59 tg on the 5 tasks at t0); the deep tree costs the other tasks 0.4-1.4% there - a
  larger NS_MG_ECHO_DEEP on the B65 is untested.
- Video input (above).
- Meta's top_k 64: the server takes temperature (1.0) and top_p (0.95), Meta's defaults; the engine samples from the
  top 256 then top-p, so top_k 64 is not applied.
