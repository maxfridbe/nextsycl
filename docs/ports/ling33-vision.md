# Ling-3.3-flash: pictures in (port notes)

Engine: `llm/ling3` (docs/ports/ling33.md, docs/ports/ling3.md), its picture code in `llm/ling3/src/vision.rs` (the host
side) and `llm/ling3/src/vit.rs` (the cards' side), its picture kernels in `kernels/llm/ling3/l3v.cpp` (`l3v.h`). File:
Xylolabs' `mmproj-Ling-3.3-flash-F16.gguf` (909,250,496 bytes, MIT, unchanged in mrfakename's repository at 32119a42, at its
root beside the quant folders), at `/var/mnt/4TBSSD/nextsycl-models/ling-3.3-flash-abliterated-iq2s/` on hardac1. Card:
`model-cards/llm/ling-3.3-flash-abliterated-iq2s.yml` (its `vision` file, `NS_L3_VISION: '{vision}'`; not registered).

## The tower (from the file's metadata and tensors, read against llama.cpp-xylo's mtmd)

- `clip.projector_type ling3vl`, 334 tensors: **Qwen3-VL's ViT without its deepstack** - 27 blocks of 1152 (16 heads of
  72, MLP 4304 with GELU in its tanh form - `clip.use_gelu`, layer norm 1e-6), 16-pixel patches with two temporal
  kernels (`v.patch_embd.weight`, `.1`: a still picture is the same frame twice, summed), a learned 48 x 48 position
  table mixed bilinearly to the picture's grid (corners aligned), the 2-D rotary positions of Qwen3-VL (a head's first
  quarter of frequencies by the patch's row, the second by its column, NEOX halves, base 10000), full attention over the
  picture. No `v.post_ln`: the merger is `mm.input_norm` (a layer norm a patch), a 2 x 2 unit's four patches as one row of
  4608, `mm.0` to 4096, GELU (erf), `mm.2` to 4096 - the trunk's width (mtmd's `models/ling3vl.cpp`: "the merger is
  norm-only, the projector MLP at the top level").
- Preprocessing (mtmd's `mtmd_image_preprocessor_ling3vl`, "the released processor's limits and resize order"): at most
  200 : 1; Qwen3-VL's smart_resize to multiples of 32 in doubles, round half to even, the area within the file's
  `image_min_pixels` 4,096 and `image_max_pixels` 4,194,304 (4,096 positions); bicubic; mean / std the file's (CLIP's
  0.481 / 0.458 / 0.408 and 0.269 / 0.261 / 0.276, not Qwen's 0.5).
- The chat template's picture is `<|vision_start|><|image_pad|><|vision_end|>`; the processor puts **one newline after
  each picture** (mtmd: `add_text("\n")` after a Ling picture). The engine's `image_tokens` gives `<|vision_start|>`
  (157158), the span (one cell a merged unit, reading order), `<|vision_end|>` (157159) and the newline (198); its marker
  is `<|image_pad|>` (157157), which serve's `content_of` puts where an `image_url` part was.

## A picture's positions in the trunk

- **Ling-VL's positions, not Qwen-VL's** (llama.cpp-xylo's `MTMD_POS_TYPE_LING3VL`, its test table generated from the
  original model's `get_rope_index`): the whole picture takes ONE temporal position t (the position its first cell would
  have as text); a cell's height and width positions are centred on it - h = t + row - (rows - 1) / 2, w = t + column -
  (columns - 1) / 2 (integer halves; negative near a prompt's start) - and the text after the picture goes on from t + 1.
  `vision::rope_of` (tests: `picture_positions_follow_ling_vl` checks 14 of llama.cpp-xylo's cases - first and last
  cells, the next word, an FNV-1a hash over every cell's (t, h, w) - against its table).
- **The sections.** The file's `rope.dimension_sections` [8, 12, 12, 0]: the original model turns the first h + w = 24
  rotated pairs alternately by h (even pairs) and w (odd), the last 8 by t, each pair at its own frequency
  (`bailingmoe3-mrope.h`: ggml's contiguous sections reached by moving the pairs, every slot's frequency corrected back to
  its pair's). The engine's rotated values are adjacent pairs (q_b / kv_a rows reordered at load: pair i of the halves is
  adjacent pair i; the indexer's leading 64 are adjacent pairs in the file and llama.cpp moves them into halves before the
  same M-RoPE), so the picture kernels turn adjacent pair i by h (i < 24, even), w (i < 24, odd) or t (i >= 24), the angle
  pos x base^(-2i / 64) by repeated products as deepseek2's rope computes it (`vision::pair_section`; test
  `pairs_take_their_sections` against bailingmoe3_mrope_pair's slots).
- **The kernels** (`l3v.h`): `ns_llm_ling3_rope3` (the MLA queries and the indexer queries), `ns_llm_ling3_kv_store3`
  (the latent cache's rows: the norm and the rotated part), `ns_llm_ling3_pool_keys3` (the indexer's pooled keys), each the
  text kernel's arithmetic in the same order with a row's / pool's position read from a [n][3] table - a row with t = h =
  w comes out bit for bit as the text kernel's (checked on the card, below).
- **What a pass uses** (`vision::RopeAt`): a session without pictures runs the text code path unchanged (no span: the
  same calls with the same arguments). With pictures, a pass whose rows are all text at consecutive positions runs the
  text kernels at the shifted start (decode after a picture: deepseek2's rope at cell - shift); the latent cache's rows
  take `kv_store3` whenever the rotation position is not the cache row; a pass holding picture cells takes the tables.
- **Causality and the indexer.** Attention stays causal by order: llama.cpp-xylo's Ling-3.3 has the indexer on every MLA
  layer and builds its cells by rank (`kpool_by_order`), and a picture's cells are in reading order (its 2-D causal check,
  `is_2d_gt` on (h, w), is the same order) - the engine's cells by index are those. **The indexer with picture cells**
  (llama.cpp-xylo `llama-memory-hybrid-idx.cpp`, `set_input_kpool`): pools are 4 consecutive cells by order whatever they
  hold, a pooled key is rotated at **the M-RoPE position (t, h, w) of the pool's first cell** (the KV cell's position and
  its stored 2-D (y, x): a picture cell's (t, h, w), a text cell's (p, p, p)), a pool straddling a picture's edge included;
  the queries at their own row's (t, h, w); visibility and the tail by rank. `vision::pool_rows` gives the same.
- Sessions keep the pictures' spans (`Session::spans`; cleared by a reset, copied by `copy_session`, trimmed by a
  rollback or a read stopped early); a checkpoint of a session with pictures carries them as one part after the layers'
  (a text-only checkpoint keeps its old form).

## Memory: no VRAM of its own

The tower runs on the first card (the B65 in the two-card layout: the embedding is there) in **the prompt arena** a prompt
pass has anyway (3.00 GiB at 4,096-row chunks), before the pass's layers touch it: each block's weights are copied into the
arena, the patches go through it, and the picture's rows (float32 [span][4096]) come back to the host, kept with the picture
(8 pictures). So the cards' peak is the text peak - the trunk's VRAM tiers give nothing up. Its weights (0.84 GiB: half
matrices, float32 vectors, the summed patch kernel) are **held in pinned host memory** from the first picture until
`NS_L3_VISION_IDLE_S` (default 300) passes with none (a watcher gives them back; 0: never held - each picture reads them
from the file), the copies into the arena on the card's queue. A pass of a few rows holding a picture's cells takes the big
arena too. A picture's positions are bounded by the arena (`VIT_FIXED` 192 MiB + 36 KiB a patch) and `NS_L3_IMAGE_TOKENS`.

A VRAM-resident tower was not built: at the card's peak the B65 has 1.81 GiB and the B70 1.70 GiB free (docs/ports/ling33.md),
so 0.84 GiB of resident weights would take the cards under the 1.5 GiB floor unless 0.84 GiB of experts gave way; the
arena already has the room, and the copy of the weights from pinned memory into it costs little: with the weights held a
300-position picture's whole encode is 0.10 s on the B65 (`llm kernels`, below), where Qwen4's VRAM-resident tower took
0.12 s for the same size on the same card (docs/ports/qwen4-35b-a3b.md). Holding them takes 1.2-1.4 s the first time (the
file read; 0.26 s from the page cache).

## Reference

llama.cpp-xylo d26bab5 (MIT) at `~/src/llama.cpp-xylo` on hardac1, CPU only, **built out of the checkout**:
`reference/ling3/l3-vis-ref.sh build` writes a CMake project into `/var/mnt/4TBSSD/l33-vision/xylo-build` that
`add_subdirectory()`s the checkout mounted read-only (static, `llama-common` + `mtmd`), and the tool
`reference/ling3/l3-vis-ref.cpp` (written against llama.cpp's public API: mtmd to tokenize and encode, `llama_batch_ext`
to run **the whole prompt as one batch** - text rows by id, picture rows by embedding with their (t, h, w) - so its dumps
hold every row of the engine's one pass). Jobs (picture, prompt, greedy count) share one load; per job: the picture's rows,
the tower's stages (`l3v_tower_re`), the ids with the picture's rows as `<|image_pad|>` (`llm check` and `generate --ids
--image` put the engine's cells of the same picture there: `splice_pictures` in cli/nextsycl/src/main.rs), each row's
position, the pass's tensors, the last logits and the greedy tokens with their gaps. `l3v_tower_only=1` loads the text
model's vocabulary only (no trunk: a 4 GiB container). The trunk's runs held both cards' GPU locks (its RAM), in a 28 GiB
container.

Pictures (drawn with PIL by `reference/ling3/l3-vis-pics.py`, nothing downloaded): **apple** 640 x 480 (20 x 15 positions,
no resize), **sign** 1024 x 320 ("NO PARKING / 8 AM - 6 PM", 32 x 10), **tall** 384 x 768 (a blue square above a green
triangle, 12 x 24), **car** 500 x 375 (resized to 512 x 384: 16 x 12), **street** 1280 x 960 (a house, a red car, a green
"MAPLE STREET" sign; 40 x 30 = 1,200 positions).

## Parity (2026-12-30, hardac1)

### The tower (B65 alone, `nextsycl llm kernels <shard 1> --gpu 1` with `NS_L3_TOWER_CHECK`: no trunk loaded)

The engine's rows against llama.cpp-xylo's mtmd (the same file, F16 weights; preprocessing included - the car is the
only picture resized: PIL's bicubic here, llama.cpp's own there), per picture the cosine over all rows, each row's
(mean, lowest):

| picture | positions | all rows | per row mean | lowest row |
|---|---:|---:|---:|---:|
| apple 640 x 480 | 20 x 15 = 300 | 0.9999931 | 0.9999844 | 0.9979951 |
| sign 1024 x 320 | 32 x 10 = 320 | 0.9999953 | 0.9999969 | 0.9997159 |
| tall 384 x 768 | 12 x 24 = 288 | 0.9999959 | 0.9999918 | 0.9988160 |
| car 500 x 375 (to 512 x 384) | 16 x 12 = 192 | 0.9999970 | 0.9999975 | 0.9998706 |
| street 1280 x 960 | 40 x 30 = 1,200 | 0.9999954 | 0.9999944 | 0.9996501 |

The apple's stages (`NS_L3_VISION_DUMP` against the reference's `l3v_tower_re` dumps; 1,200 patch rows of 1152):

| stage | all rows | lowest row | relative L2 |
|---|---:|---:|---:|
| patches + bias + learned positions | 1.0000000 | 1.0000000 | 4.4e-6 |
| block 0 | 1.0000000 | 1.0000000 | 1.3e-4 |
| block 13 | 0.9999997 | 0.9999675 | 8.8e-4 |
| block 26 | 0.9999903 | 0.9997684 | 4.4e-3 (the stream's outlier channels: max diff 116) |
| the merger's norm | 0.9999880 | 0.9985621 | 4.9e-3 |
| rows (`mm.2`) | 0.9999931 | 0.9979951 | 3.7e-3 |

The half products (oneMKL fp16 with float32 accumulation) against ggml's F16 x F32 on the CPU: the same size of
difference as Qwen4's tower against mtmd (docs/ports/qwen4-35b-a3b.md: 0.99989-0.99996). A picture encoded twice gives
the same bits. The reference's rows from its vocabulary-only run and from its trunk run are the same bytes.

The picture kernels on the same card: `rope3` at text positions (t = h = w = 1000..1006) against `ns_ds2_rope` - **0 of
4,032 values differ**; `kv_store3` against `ns_ds2_kv_store` - **the same bytes**; `pool_keys3` at (4j, 4j, 4j) against
`pool_keys` - **0 of 32,384 differ**; `rope3` at picture positions against a float64 rotation on the host - largest
difference 2.5e-7.

### Picture prompts through the trunk (B65 + B70, `nextsycl llm check` / `generate --ids --image`, pinned 12 GiB, no warm tier)

The reference's prompts are the chat template (thinking off) with the picture first and a question; the engine was fed
the reference's own ids with its own cells of the same picture in the picture's place (the markers around it the
reference's: `<|vision_start|>`, the span, `<|vision_end|>`, the newline - the same ids `image_tokens` gives).

| check | result |
|---|---|
| teacher-forced (`NS_L3_FORCE`), apple: 342 rows, 300 of them the picture's | `attn_norm-0` (the input rows, the picture's from the tower) 0.999987, every `kda_out` >= 0.99995, every `mla_out` >= 0.99992, every `l_out` >= 0.99994, routers and `indexer_k` 1.000000; result_norm 0.999988, **logits 0.999980** |
| teacher-forced, street: 3,160 rows (the picture's 1,200 first, then a ~1.9K-token document and the question; 1,109 rows past the indexer's threshold) | every `kda_out` >= 0.99995, every `mla_out` >= 0.99991, every `l_out` >= 0.99993, `indexer_k` and the head weights 1.000000 on all 9 MLA layers; result_norm 0.999983, **logits 0.999976** |
| the indexer, teacher-forced, street (`reference/ling3/idxcmp.py`) | pool scores cosine **>= 0.999997** on every MLA layer (1,247,410 each); the same cells in 890-1,002 of the 1,109 selecting rows per layer, mean overlap 0.9996-0.9998, the worst row 0.9941 (layer 7; 0.9961 on the others: 2-3 pools of 512 traded at near ties). Picture pools are 301 of the 790 and **32-41% of the 512 picked** (layers 7, 39, 71, the selecting rows' mean): the selection runs over picture cells |
| free-running (each layer on its own output), apple | `l_out` 0.99991 at layer 9, 0.9992 at 20, drifting to 0.974 at 40 and 0.853 at 71 (`kda_out-52` 0.817 at its worst); result_norm 0.849, logits 0.912, the same next token ("The", 25.34 against 19.84). Larger than the text prompts' drift (0.93-0.96, docs/ports/ling33.md) - the 2-bit experts' noise over 342 rows; teacher-forced every layer is within 1e-4 |
| greedy against the reference's, all five pictures | **the same ids to the end of the turn, every one**: apple 10 + end ("The fruit in the picture is a red apple."), sign 20 + end ("The sign says:\n\n**NO PARKING**\n**8 AM - 6 PM**"), tall 13 + end ("The shape at the top of the picture is a blue square."), car 1 + end ("Car"), street 16 + end ("The green sign reads "MAPLE STREET", and the car is red." - the 3,160-token prompt, the indexer selecting) |
| the reference's greedy tokens teacher-forced (`--score-ids`, 8-row decode passes) | apple: the likeliest token the reference's at 10 of 11 (the miss at its near tie, position 3: gap 0.186), perplexity 1.135; street: 17 of 17, perplexity 1.038 |

The reference's own greedy texts are the right answers to each question (the fruit and its colour, the sign's words, the
top shape and its colour, the vehicle, the street sign's text and the car's colour), so the engine's are too.

## Through `llm serve` (the card's settings)

Two sessions of 64K, pinned 44 GiB, warm tier 8, the expert profile copied fresh, the prompt cache on (its default 4 GiB),
`NS_L3_VISION_IDLE_S=45` so the weights come and go inside the run; OpenAI requests with `image_url` parts (data URLs),
greedy, thinking off (`visreq.py` in the work dir). The final build:

| request | prompt | pp | tg | answer |
|---|---:|---:|---:|---|
| apple (an `image_url` part + the question) | 342 | 25.0 | 6.14 (10 tokens) | "The fruit in this picture is a red apple." |
| the follow-up turn ("Is it a fruit or a vegetable? Answer in one word.") | 379: **352 reused** (the slot's live session), 27 read in 4.1 s | | | "Fruit" |
| sign | 350 | 26.3 | 5.36 (20) | "The sign says:\n\n**NO PARKING**\n**8 AM - 6 PM**" |
| street + the ~1.9K-token document | 3,160 | 73.8 (three prompt passes: below) | 4.89 (16) | "The green sign reads "MAPLE STREET," and the car is red." |
| tall and a text request at once (the two sessions) | 333 / 31 | 26.1 / - | 3.14 / 0.66 (the text's steps waited on the picture's prompt pass) | "The shape at the top of the picture is a blue square." / "Red, blue, and yellow are three primary colours." |
| car, 55 s after the last picture (the weights given back) | 228 | 21.4 | (1 token) | "Car" |
| (another run) street, another question: **2,420 tokens from a cached checkpoint** (the picture's spans restored with it) | 3,152, 732 read | | | "I can see 2 wheels on the car in the image." |

The server's log: the weights held at the first picture (1.38 s from the drive), **given back after the idle time** (twice:
during the street's decode and in the wait), held again for the tall picture (0.76 s, the page cache), and given back once
more when MemAvailable fell to 8.5 GiB (under the 9 GiB floor) - the car then read them from the file for its encode
(0.27 s). The first build's run gave the same answers. Against the reference ids' greedy answers (above) two near ties
fall the other way here - "this picture" for "the picture" (the reference's gap 0.186 at that token) and the comma inside
the quotes: serve reads each prompt in two passes (its checkpoint stops), and a split prompt is not bit for bit the
one-pass prompt (docs/ports/ling33.md: the last token after the rest, 0.95-0.98).

## Speed (B65 + B70; pp = prompt tokens a second, tg = generated tokens a second)

- **The tower** (the B65): with the weights held 0.10 s (apple, 300 positions), 0.07 s (car, 192), 0.11 s (sign, 320),
  0.10 s (tall, 288), 0.74 s (street, 1,200); the first picture adds the hold (1.2-1.4 s from the drive, 0.26-0.76 s from
  the page cache); read from the file each picture: 0.27 s (192 positions). The attention is over every patch: 4,800
  patches take 7x 1,200's.
- **A long picture prompt against text of its length** (`ppab2.py`: a document without the template's marks, the card's
  serve): text 3,195 tokens **pp 123.7** and 123.1; the street picture + the document, 3,190 tokens, **pp 111.5** - 28.6 s
  of which the tower 2.07 s (1.30 s the first hold): 26.5 s without it, the text's rate. The parity prompt's document
  (the start of docs/ports/ling3.md) quotes `<role>HUMAN</role>` and `<|role_end|>`, which the tokenizer reads as turn
  marks (in llama.cpp-xylo too: the parity is over the same ids); serve then stops at that mark for a checkpoint - a third
  prompt pass, each re-reading the experts off the cards - so its 3,160 tokens read at pp 73.4-73.8, not a picture's cost.
- **Short picture prompts** (220-350 tokens) read at pp 21-26: a prompt pass reads every expert that is off the cards
  about once whatever its length (~13 s here), as text prompts of that length do (the text card's 43-token prose: pp 9-11).
- tg with a picture in the session: 4.9-6.1 on these 10-20-token answers - not comparable with the text card's tg 8-10
  over 128 tokens (a short answer's first steps after a prompt pass are slower); a long answer after a picture was not
  timed. Decode after a picture runs the text kernels at the shifted positions, the latent cache's rows through `kv_store3`.

## Memory (DRM fdinfo every 50 ms, of 32,656 MiB a card; MemAvailable over each window)

| run | B65 peak | B70 peak | MemAvailable low |
|---|---:|---:|---:|
| serve, the card's settings with pictures (the final build) | 30,747 MiB (1.86 GiB free) | 30,863 MiB (1.75 GiB free) | **8.52 GiB** |
| serve, the pp runs (pictures and ~3K text prompts) | 30,754 / 30,769 MiB | 30,870 / 30,886 MiB (1.73 GiB free) | 9.19 / 10.15 GiB |
| serve, the first build (weights held whatever MemAvailable, read whole before pinning, no `checkpoint_bytes`) | 30,747 MiB | 30,863 MiB | 7.67 GiB (under the 8 GiB floor: fixed below) |
| `generate`, one session (pinned 12), the picture checks | 30,456-30,553 MiB | 30,457-30,560 MiB | 43.3 GiB |
| the text card (docs/ports/ling33.md, serve, the prompt cache off) | 30,801 MiB | 30,915 MiB | 12.4 GiB |

The cards' peaks with pictures are the text card's (the tower is in the arena). Host memory was the tight side: the first
build's serve run fell to 7.67 GiB - the 4 GiB prompt cache filling with the requests' checkpoints (the text card's 12.4 GiB
was measured with the cache off), the held weights (0.84 GiB), and a second 0.84 GiB while they were read (each tensor kept
until all were pinned). Three changes: the weights go into the pinned block a tensor at a time; they are held only when
`NS_L3_VISION_RAM_GIB` (9) stays available beside them and given back when MemAvailable falls under it; and the engine
gives the prompt cache its checkpoints' size (`Engine::checkpoint_bytes`: the cache makes room before the checkpoint, so
the one in flight is inside its budget). The same run then kept **8.52 GiB**.

## Text unchanged

`dist/nextsycl-base` (main 88809aa6's ling3 and CLI, built over the same kernel libraries) against the final build, one
`llm serve` each on both cards, the prompt cache off, greedy, thinking off: the capital question (16 tokens), the
cartographer story (128) and the code explanation after its 2,491-token prompt (64) - **the same text, byte for byte, all
three, on Ling-3.3** (md5 4804f8d3, dec63411, cad51569; the mmproj beside the model, the tower opened and unused) **and on
Ling-3.1** (4804f8d3, 866749e7, 8179e77a - the text port's md5s). A session without pictures takes the old calls with the
old arguments; a checkpoint without pictures keeps its form.

## GPU time (2026-12-30, owner claude-l33v, `gpu-time.txt` in the work dir)

GPU windows 60.8 GPU-minutes (a window on both cards counted twice): the tower alone 6 s on the B65, the trunk's checks
11.2 min, serve 3.6 + 3.7 min, the text check 6.9 min, the two pp runs 2.8 + 2.3 min. The CPU references that load the
trunk held both cards' locks for their RAM: 23.2 + 8.4 min (63.3 card-minutes; no GPU work).

## What did not work, what is not done

- The first serve run's MemAvailable low 7.67 GiB (under 8): fixed as above; measured again at 8.52 GiB.
- Free-running, the picture prompt drifts more than text (logits 0.912 against 0.93-0.96): the 2-bit experts' noise;
  teacher-forced every layer is within 1e-4 of the reference and the greedy answers are the reference's to the end.
- The car (the one resized picture) goes through PIL's bicubic here and llama.cpp's own there: its rows 0.999997 all the
  same. Pictures whose sides round differently in the two resizes were not looked for.
- Not done: video (the template's `<|video_pad|>`; the mmproj's temporal kernels would take two frames), more than one
  picture in a prompt (the code handles it - a span each, the text after each from t + 1 - but no run checked it against
  the reference), `add_vision_id` ("Picture N:" before each), pictures past 1,200 positions (the tower's attention grows
  with the square of the patches: a 4,096-position picture takes 16,384 x 16,384 scores a head - the arena holds it, the
  time was not measured), a VRAM-resident tower (above), and the DSpark drafter with pictures.
- Only the B65 + B70 pair was measured.
