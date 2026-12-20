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

## Cards

`model-cards/llm/museglimmer_museglimmer_30b_<quant>_muse-glimmer-1.5-abliterated-<placement>[-nodraft].yml`, every
card with the vision tower (`NS_MG_VISION: '{vision}'`), the drafter by `NS_MG_DRAFT: '{draft}'`:

| quant | b70 (run) | b70-nodraft (run) | b65, b65-nodraft (not run) | both (not run) |
|---|---|---|---|---|
| int4q4k | 928K + 32K | 1M + 32K | as the B70's | - (one card holds the trained context) |
| q6k | 448K + 32K | 608K + 32K | as the B70's | - |
| q80 | 48K + 16K (chunks of 512) | 128K + 32K | as the B70's | 1M + 32K with the drafter (planned, not measured) |

The B65 has the B70's 32 GB, so its plan is the same; it was not run. None is registered with the live server.

## Open items

- Video input (above).
- Meta's top_k 64: the server takes temperature (1.0) and top_p (0.95), Meta's defaults; the engine samples from the
  top 256 then top-p, so top_k 64 is not applied.
- B65 and two-card cards are built like the B70's and not run.
