# Unlimited-SVG (image/unlimitedocr, arch unlimited-svg)

Baidu's Unlimited-SVG (baidu/Unlimited-SVG @ b6398465, released 2026-12-01, **MIT**: commercial use allowed) redraws a
picture as a structured, editable SVG - groups with ids, paths, `<text>` - and the SVG often runs past 10,000 tokens.
It is the DeepSeek-OCR architecture, the same as Unlimited-OCR's, so it runs on that engine (`image/unlimitedocr`) as a
second kind (`svg_kind()`, arch `unlimited-svg`), not a fork. Card `model-cards/image/unlimited-svg.yml` (the release's
own files: one bf16 safetensors shard, tokenizer.json, config.json); method `image.svg` (and `image.vectorize`); page
`wfe/svg`; test `tests/api/test-svg.py`; reference `reference/unlimitedsvg/ref.py`.

## Pipeline, and what differs from Unlimited-OCR

```text
  picture -> alpha composited onto white (the README's flatten_alpha: PIL's paste through the alpha)
          -> ImageOps.pad to 2048 x 2048 (bicubic, grey 127), no tiles                       prep::svg_view
          -> SAM-B (128 x 128 patches; position grid 64 -> 128 bicubic antialiased, the global blocks' relative
             tables 127 -> 255 linear) -> neck -> 32 x 32 x 1024
          -> CLIP-L ([CLS] + 1024 tokens, positions 16 -> 32) -> [CLIP | SAM] -> linear 2048 -> 1280
          -> 32 rows of 32 + the newline, then the view separator: 1057 image tokens
  prompt  [BOS] <1057 image tokens> " SVG:"           (conversation "plain": the content itself)  1060 tokens
  decode  greedy (the README forces do_sample False); a temperature samples. No repetition rule (the README sets
          no_repeat_ngram_size 0, repetition_penalty 1). Up to 30000 tokens (max_new_tokens), 32768 positions.
          Attention: transformers' LlamaAttention over the whole sequence - every written token kept (Unlimited-OCR's
          decoder keeps a ring of the last 128 written: `Cache::ring` None here).
```

Read from the release's code: `modeling_unlimitedsvg.py` (`infer` with base_size = image_size = 2048, crop_mode False:
the global view only, `ceil(2048 / 16 / 4)` = 32 queries a side), `deepencoder.py` (identical to Unlimited-OCR's),
`modeling_deepseekv2.py` (the `mha_eager` path: LlamaAttention, no MLA; MoE softmax gate, top 6, not renormalized,
routed_scaling 1), `conversation.py`, `processor_config.json` (mean / std 0.5), config.json. The weights are read under
llama.cpp's GGUF names (`src.rs`: the release's names for each, an expert's tensors by expert), so the vision tower and
the decoder load the same way from the GGUF pair or the safetensors; the decoder is expanded to half at load as
Unlimited-OCR's (bf16 -> half), the tower float32.

The tokenizer: the release's tokenizer.json has DeepSeek-V3's three Split pre-tokenizers in a Sequence;
`Tokenizer::from_hf_json` read only the first (digits), so " SVG:" encoded to nothing. `from_hf_json_sequence` (crates/tok,
additive) applies them all in turn, as llama.cpp's deepseek-v3 pre-type (tested).

## Parity (reference: ref.py - the release's own deepencoder.py and modeling_deepseekv2.py with transformers 4.46.3, float32 on the CPU)

`nextsycl image vectorize PICTURE --svg-dir DIR --check DUMP` (check.rs `run_svg`), the flow diagram (1200 x 800):

| stage | against the reference |
|---|---|
| the view (2048 x 2048 x 3, on white, padded) | **exact**: 0 of 12,582,912 values differ (the logo's alpha too) |
| SAM's output (32 x 32 x 1024), the tower fed the reference's view | rel 3.3e-5, cos 1.000000 |
| CLIP's last block | rel 1.0e-3, cos 1.000000 |
| the projector / the 1057 image tokens from our own view | rel 1.6e-3 / 3.6e-3, cos 1.000000 |
| the prompt's tokens | the same 1060 |
| decoder layers 0 - 10 over the whole prompt (the reference's image tokens) | rel 4e-4 - 1.4e-3, cos >= 0.99999 |
| decoder layer 11 / the final norm / the logits | rel 1.5e-2 / 1.4e-3 / 6.9e-4, cos 0.999973 / 0.999999 / 0.999998; argmax the same |
| the reference's 200 greedy tokens fed back | 199 of 200 picked the same; the other is a near tie (its top two 0.10 apart) |
| our own greedy run from our own view | **200 of 200 tokens the same** (silo, B65); shared kernels and the B70: 137, then a near tie (0.032) |
| the q8 card (Q8_0 experts and head) | logits cos 0.999977; teacher-forced and greedy 200 of 200 |

(Layer 11's larger relative error is one large residual entry; the norm after it is 1.4e-3.)

The silo is checked the same way (the rows above are with it); `NS_SILO=0` gives the same logits and 199/200
teacher-forced.

## Speed

### What was slow, what changed

- **SAM's global attention at 2048** (four blocks over 128 x 128 = 16,384 positions, relative positions added to every
  score): Unlimited-OCR's kernel (a work-group a query, the scores in local memory) stops at 64 x 64; the plain
  online-softmax version (`uocr.cpp sam_attn_big`, the engine's fallback) took **9.4 s** to see a picture. The silo
  first got a tiled SIMT flash kernel (64 queries a work-group: 3.4 s), then a joint_matrix (XMX, half) one - slower
  (1.2 s a block) and less exact (image tokens 1.9e-2) - and finally the global blocks go as **two float32 products on
  oneDNN** (S = Q K^T, O = P V, a head and 4,096 queries at a time) with the silo's row softmax between them
  (`sam_softmax_rows`: the relative terms added by the key's row and column): **191 ms a block, the picture seen in
  1.27 s** and closer to the reference (image tokens 3.6e-3). Windows keep the tiled kernel.
- **Host MoE routing**: Unlimited-OCR read the router's scores back and waited after every expert (8 waits a layer,
  15 allocations a token). A written token now routes on the GPU (`route`: softmax and top 6 in one work-item) and runs
  the experts from the chosen ids (`moe_gate_up`, `moe_down`: a sub-group a row, the activations and the weighting
  fused, the shared experts and the dense layer through the same two kernels): no read-back, no wait inside a token.
  The prompt pass keeps the host's routing (one read-back a layer) but no longer waits per expert (one upload of every
  expert's rows, the scratch kept for the pass).
- **Decode attention over a long cache**: flash-decoding (`decode_attn`: chunks of 256 keys across work-groups, a
  work-item a key, a combine pass) and the whole-sequence cache in **half** (`kv_store`, `decode_attn_half`: 1.2 GB a
  token at 20K keys instead of 2.5); the prompt's own attention reads its rows from the qkv product.
- A written token's buffers are kept from one token to the next (15 allocations a token before).

All of it is in the engine's silo (`kernels/image/unlimitedocr/silo`, `dist/silo/libnextsycl-unlimitedocr.so`), so
Unlimited-OCR takes it too (the MoE, routing and attention ops; its ring cache stays float32); `NS_SILO=0` runs the
engine's own kernels and the host's routing as before.

### Numbers

`nextsycl image vectorize PICTURE --svg-dir DIR --bench` (the end of sentence never taken, so the writing runs to the
length; tg at N = the rate over the 256 tokens before N); a photo (1024 x 1024, temperature 0.6, seed 1). pp = the
picture seen and the 1060-token prompt read.

Each card's GPU lock taken (production's video and chat were running on the cards between runs, not during).

| card, weights | the picture seen | pp (picture + 1060-token prompt) | tg @1K | tg @5K | tg @10K | tg @20K | 21000 tokens |
|---|---|---|---|---|---|---|---|
| **B70**, half (unlimited-svg) | 0.93 s | 1.12 s, 949 tok/s | 252 | 222 | 183 | 141 | 116 s (181 tok/s) |
| **B70**, q8 (unlimited-svg-q8) | 0.94 s | 1.11 s, 952 tok/s | 287 | 249 | 201 | 152 | 106 s (198 tok/s) |
| **B65**, half | 1.28 s | 1.56 s, 680 tok/s | 236 | 195 | 156 | 114 | 137 s (153 tok/s) |
| **B65**, q8 | 1.28 s | 1.56 s, 680 tok/s | 244 | 199 | 159 | 115 | 135 s (156 tok/s) |
| B65, `NS_SILO=0` (the engine's own kernels, host routing) | 9.42 s | 9.69 s, 109 tok/s | 152 | 93 | - | - | (5100: 42 s) |

(tg in tok/s, sampled at temperature 0.6 - the host's sampling over the 129K vocabulary costs a little: greedy on the
same B65 build writes ~256 tok/s at 1K, q8 ~264.) The steps, B65, same workload:

| B65 | tg @1K | @5K | @10K | @20K |
|---|---|---|---|---|
| the silo's routing and experts, flash-decoding a sub-group a key, float32 cache | 219 | 159 | 113 | 76 |
| + the cache in half | 222 | 168 | 124 | 84 |
| + a work-item a key (no reduction a key) | 237 | 194 | 156 | 114 |
| + a written token's buffers kept | 236 - 256 | 195 | 156 | 114 |

The tower (B65, the queue drained after each stage): SAM's window blocks 45 ms each (8: float32 oneDNN linears over
16,384 rows), its global blocks 191 ms each (4: 146 ms the attention's two products and softmax), CLIP 24 x ~3 ms, the
neck 10 ms.

Unlimited-OCR on the same silo (its routing, experts, decode attention and SAM attention; its ring cache stays float32):
tests/api/test-ocr.py through the build's own front door (unlimited-ocr-q8, B65) - **PASS** all three: cairn words 100%
of 147, facts 9/9; wtamu words 93.0% of 244, facts 12/12; hslda facts 25/25 (the same counts as before the port).

## API, page, test

- **image.svg** (front door, a job like image.vectorize: wait, label, image.status, image.cancel) `{image, temperature,
  max_tokens, seed, render, render_size, model}`: picks Unlimited-SVG (before StarVector) when no model is named, and
  relays to the image server's own route **POST /internal_api/svg** (the same handler as its older
  /v1/images/vectorize). The answer: `data[0].svg` (closed and checked: `closed`, `truncated`, `repaired`), **`valid`
  and `parse_error`** (roxmltree, on every answer, whatever the engine), `tokens`, and `run.{prompt_tokens,
  prompt_seconds, pp_tok_s, tok_s, seconds, wh}`; `render: true` adds `png` (the SVG drawn by resvg on the server,
  `render_size` the longer side; the server's container mounts the machine's fonts, the generic families mapped to
  ones present). While it writes, the image server's `/api/progress` (image.status's progress) carries `text` - the
  SVG so far - and `tokens`.
- **The standard path**: `POST /v1/chat/completions` with `model: "unlimited-svg"` and the picture as an `image_url`
  part of the last user message (a data: URL, or `upload:<name>` read in by the front door; its text is ignored - the
  model's instruction is its own): the SVG is the assistant's content - whole (`finish_reason` stop, or length when
  max_tokens stopped it; `usage`; `nextsycl.valid` / `parse_error`) or with `stream: true` as server-sent chunks as
  it is written, `[DONE]` last. temperature, max_tokens (max_completion_tokens) and seed are the drawing's. The image
  server answers it itself (`chat_svg`); the front door passes it on for a vectorizer.
- **The page** (`wfe/svg`, served at `/` of an image server whose engine vectorizes - StarVector's too): drop or paste a
  picture, temperature presets (exact 0, diagram 0.3, photo 0.6), max tokens, seed; the picture and its SVG side by
  side (or overlaid, or the code), the SVG drawn live from the progress as it is written (cut back to its last whole tag
  and closed in the browser); validity, tokens, pp / tg, a Save .svg button, the drawings made in the page.
- **tests/api/test-svg.py**: four pictures (a flow diagram, a logo with transparency and a chart drawn by the script,
  and a photo), each through image.svg with render: true; checks the SVG is valid and closed, has drawing elements,
  ended by itself without a run of repeated lines, and looks like the picture (32 x 32 grey layout correlation and
  colour-histogram intersection of the picture against the drawing's picture area); then the logo through
  /v1/chat/completions, whole and streamed. `reference/unlimitedsvg/shot-svg.py` drives the page headlessly.

Results (B65, through the build's own front door - its registry, ports 180xx, containers svgtest-*, the card's lock;
`tests/api/test-svg.py --photo fox.png`, outputs in hardac1:~/src/svg-out/test-svg3/):

| picture | T | tokens | elements | valid | layout | colour | pp / tg tok/s | how it looks |
|---|---|---|---|---|---|---|---|---|
| diagram 1200 x 800 | 0 | 466 | 16 | yes | 0.950 | 0.979 | 471 / 260 | boxes, arrows and the arrowheads exact; labels as `<text>` (the script's block letters read as text: "C EECK" where the font has no H) |
| logo 800 x 800 (alpha) | 0 | 559 | 11 | yes | 0.999 | 0.997 | 699 / 260 | ring, triangle and lettering indistinguishable from the picture |
| chart 1000 x 700 | 0 | 572 | 22 | yes | 0.959 | 0.996 | 700 / 260 | axes, ticks, bars and figures exact |
| photo (fox, 1024 x 1024) | 0.6 | 13,696 | 140 | yes | 0.930 | 0.912 | 695 / 176 | a stylised fox in layered strokes on the snow: pose, colours and composition right, fur as hatching |
| chat, logo, whole | 0 | 559 | - | parses | - | - | - | finish stop, usage 1060 + 559 |
| chat, logo, streamed | 0.3 | 568 chunks | - | - | - | - | - | to [DONE], finish stop, an SVG |

The page (reference/unlimitedsvg/shot-svg.py through /open/unlimited-svg/, hardac1:~/src/svg-out/shot*.png): the chart
side by side with its SVG, the same to the eye; validity, 601 tokens, pp 693 / tg 260 tok/s. A second reference dump
(the logo: the alpha composited onto white) checks the same as the diagram: the view exact, image tokens 3.0e-3,
logits cos 0.999998, teacher-forced and free greedy 200 of 200.

## Licence

Unlimited-SVG's weights and code are MIT (the repository's LICENSE: Copyright (c) 2026 Baidu). Its README cites
`unlimitedsvg2026` (Baidu ERNIE, Multimodal Team). No restriction on commercial use; the card says `commercial: true`.

## Left

- **The short-context step is launch-bound**, not bandwidth-bound: ~250 launches a token (Q8_0 halves the bytes for
  +3-14%). Fusing the norm into the half conversion, rope into the cache store, and a recorded SYCL graph of the
  step are the next steps.
- **SAM's global blocks** (191 ms each at 2048) run as float32 oneDNN products; half products would be faster but
  moved the image tokens to 1.9e-2 in the joint_matrix attempt. The window blocks' linears are float32 too.
- The prompt pass still routes experts on the host (one read-back a layer; ~0.3 s of the 1.1 - 1.6 s pp).
- The picture's EXIF orientation is not applied (the README's ImageOps.exif_transpose): a phone photo shot rotated
  is drawn as stored.
- A streamed chat answer is the model's own text (a cut-short SVG is not closed there); the whole answer and image.svg
  close and check it.
- Not deployed, not registered: production's image servers must restart with the new binary (the route rename:
  a new front door asks /internal_api/ocr of an old server, which only has /v1/ocr).
