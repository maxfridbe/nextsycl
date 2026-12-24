# Muse Glimmer 1.5 30B (abliterated) on nextsycl

mrfakename's abliterated GGUFs of Meta's Muse Glimmer 1.5 30B
([mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF),
revision `765cb7ae`, Apache-2.0; the original: meta-models/Muse-Glimmer-1.5-30B, created 2026-12-10) on the
`museglimmer` engine, with Meta's DFlash2 drafter and the vision tower (mmproj). Tested on the B70 only.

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
card's own server at its ctx; the 1.0 cards' prompts count more tokens because 1.0's template carries a long persona):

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
| 3. echo | `tree::Echo`: each pair of tokens' places in the conversation (kept in step with the session's tokens), the next token voted by the square of the match's length; a match of 3+ tokens adds a fixed child weighted 1 - 0.7^(len - 1) x its share | `NS_MG_ECHO=1`, `NS_MG_ECHO_BASE` | off (below) |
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
  until the products unpack once for both groups (open).
- Against Sneo's 3090 numbers: our plain decode is 28.5 tg (Sneo 54: the 3090's 936 GB/s against the B70's 608, and its
  CUDA products), the tree 77 at temperature 1 (Sneo 225, with 32 cheap rows and a fitted planner).

The tree is built in 0.04-0.08 ms a step (host); the rows' move-down runs in ~half the steps (a path off the first
children). Runs: hardac1 `~/src/mgtree-bench` (run.sh, ask.py, table.py; results-*.jsonl).

## Cards

`model-cards/llm/museglimmer_museglimmer_30b_<quant>_muse-glimmer-1.5-abliterated-<placement>[-nodraft].yml`, every
card with the vision tower (`NS_MG_VISION: '{vision}'`), the drafter by `NS_MG_DRAFT: '{draft}'`:

| quant | b70 (run) | b70-nodraft (run) | b65, b65-nodraft (not run) | both (not run) |
|---|---|---|---|---|
| int4q4k | 1M + 32K (was 928K) | 1M + 32K | as the B70's (run) | - (one card holds the trained context) |
| q6k | 768K + 32K (was 448K) | 1M + 32K (was 608K) | as the B70's (run) | - |
| q80 | 128K + 32K (was 48K + 16K; chunks of 512) | 160K + 32K (was 128K) | as the B70's (run) | 1M + 32K with the drafter (planned, not measured) |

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

- Draft trees past 16 nodes: a product that unpacks the weights once for 32 tokens (two attempts spilled their
  accumulators to memory, ~50 GB/s); then 32 nodes (and the echo's long chains) would pay. A fitted planner (Sneo's
  draftodds MLP) instead of the hand rule; the echo kept only where it helps (edits at a temperature).
- Draft trees on the Q6_K / Q8_0 cards and the B65: built (the same paths; Q8_0's 32 columns through `ns_mg_mmvq`) and
  not measured.
- Video input (above).
- Meta's top_k 64: the server takes temperature (1.0) and top_p (0.95), Meta's defaults; the engine samples from the
  top 256 then top-p, so top_k 64 is not applied.
- B65 and two-card cards are built like the B70's and not run.
