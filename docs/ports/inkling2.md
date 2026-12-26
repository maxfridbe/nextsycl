# Inkling-2-Mini (Unsloth GGUFs): port notes

Engine `llm/inkling2` (architecture `inkling2_loop`), kernels `kernels/llm/inkling2/ink.cpp` (its own, in the llm
library) and its silo `kernels/llm/inkling2/silo/` (`dist/silo/libnextsycl-inkling2.so`: `mv.cpp` repacked products,
`fmv.cpp` float products, `dec.cpp` fused decode steps, `attn.cpp` decode attention). Cards
`model-cards/llm/inkling-2-mini-q4kxl.yml` (the fast one) and `inkling-2-mini-q8kxl.yml` (reference quality). Files
on hardac1: `/var/mnt/4TBSSD/nextsycl-models/inkling-2-mini/`.

## Which GGUF layout

Unsloth publishes the same tensors twice: the root files (`general.architecture = inkling2`, 48 `blk` slots with the
loop's per-pass queries in Unsloth's own names - `loop_res_query`, `loop_kv_res_query`, `loop_attn_*`) and
`Mainline_Support/*.gguf_file` (`inkling2_loop`: 24 physical layers, the loop in metadata `loop.start / end / count /
gate_rank`, its controllers as `blk.N.loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` and `loop_msg_query`). The engine
reads **Mainline_Support**: it is the layout mainline llama.cpp's graph (`src/models/inkling2.cpp`, `inkling2-loop.cpp`
after PRs 32694 + 32704) is written against, so the reference and the engine name every tensor the same way, and the
weights are stored once (24 layers, not 48 slots). The card renames `.gguf_file` to `.gguf` (`path`).

## The model (read from the metadata, the llama.cpp graph and Thinking Machines' modelling code)

Sources: llama.cpp 690b87d (PR 32694 merged 2026-11-20, PR 32704 2026-11-21), transformers'
`models/inkling2_loop/modeling_inkling2_loop.py`, SGLang's `models/inkling2*.py` (for the drafter).

- 24 layers of 2,304; layers 6-17 run three times with the same weights (48 applications a token, each its own KV
  cache and convolution state: slots 0-23 the physical layers and pass 1, 24-35 pass 2, 36-47 pass 3; the order a
  token runs them is 0-5, 6-17, 24-35, 36-47, 18-23).
- **Attention** (24 query heads, 8 key heads of 128; layers 5, 11, 17, 23 full, the rest a window of 1,024 - a key
  less than 1,024 positions back): logit = q.k / sqrt(128) + r . relbias[distance] (r [16] a head from its own
  projection, relbias [extent = 1,024][16]; 0 past the extent), plus a per-row sink logit (its own projection) with no
  value; q, k and r clipped to an L2 norm (22.63, 8) after a per-channel scale (k without), v RMS-normed without a
  weight; the full layers scale q and r by 1 + 0.1 ln(max(1, (pos + 1) / 8192)). The output is gated by sigmoid of its
  own projection of the input. No RoPE.
- **Short convolutions** (4 taps, a state of the last three inputs): on k and v after their projections (the full
  layers add input-dependent taps a key head, `attn_{k,v}_conv_proj`), on the attention's output and on the FFN's output;
  out = (x + conv(x)) / sqrt(taps + 1) (sqrt(2 taps + 1) with the dynamic taps).
- **Attention over the depth** (block residuals, blocks of 6): the stream restarts at layers 0, 6, 12, 18 (the old one
  joins the blocks); each layer's attention input and FFN input are softmax mixes of the blocks and the stream, each
  RMS-normed (no weight), by learned queries (3 for a full layer's q / k / v inputs, 1 otherwise; none on layer 0);
  the head's input the same with `output_res_query`.
- **The loop's messages**: passes 2 and 3 start from the prelude's output again; each looped layer mixes the previous
  pass's blocks after its first and its output by `loop_msg_query` (4 messages: q, k, v, FFN) and a controller per
  input: out = x - tanh(F u) x + tanh(G u) msg, u = D [rms(x) | rms(msg)] (rank 64, F32 weights).
- **MoE** (128 experts of 1,152, 8 a token, no shared expert): p = sigmoid(router . x) (router F32), the 8 largest of p
  + bias, weights p / sum x 8; gate | up one matrix, both scaled by the expert's `.scale` (NVFP4's per-expert factor),
  SiTU: 4 tanh(g / 4) sigmoid(g) x 25 tanh(u / 25); down scaled likewise.
- Embedding RMS-normed with a weight (`token_embd_norm`); logits soft-capped at 30, the padded vocabulary (201,024)
  cut to the tokenizer's 200,058.
- Types in UD-Q4_K_XL: experts NVFP4 (layers 0-19; Q8_0 in 20-23), attention / embedding / head Q8_0, sink and
  convolution-tap projections BF16, norms / queries / controllers / router F32. NVFP4: blocks of 64 - four UE4M3 scales
  (one a 16 values; ggml halves them, its E2M1 table being doubled), then 32 bytes of codes, sub-block s's value j in
  the low nibble of byte 8s + j and value j + 8 in its high nibble.
- Tokenizer: byte-level BPE, pre `inkling2` = GPT-4o's split. Chat template: `<|message_ROLE|><|content_text|>...
  <|end_message|>`, the effort as a system message before the first other message, no generation prompt (the model
  opens its turn with `<|message_model|>`, thinks in `<|content_thinking|>`, answers in `<|content_text|>`, ends with
  `<|content_model_end_sampling|>` = eos); tool calls `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":..}`.
  `nextsycl_tok::inkling_chat` / `inkling_channels` (the server splits `reasoning_content` and turns the calls into
  `tool_calls`); the user-turn marker `<|message_user|>` is in `USER_TURNS` (prompt cache checkpoints).

## Parity

Reference: llama.cpp 690b87d built for the CPU (`reference/inkling2/ink-dump.cpp`: one pass's named tensors as float32,
then greedy tokens with each one's top-1 / top-2 gap; `-fa off`, one ubatch of up to 2,048), UD-Q4_K_XL. Engine:
`nextsycl llm check` (B70).

| prompt | tokens | layer outputs (`l_out`, cosine) | logits (cosine) | next token | greedy run against llama.cpp's |
|---|---|---|---|---|---|
| short | 27 | 0.9987 - 0.99998 | 0.99998 | same | 48 of 48 the same |
| medium | 315 | drift to ~0.983 in the coda (result_norm 0.96) | 0.9967 | same | the same to token 35, where the reference's own top-1 / top-2 gap is 0.061 (a near tie) |
| short, UD-Q8_K_XL | 27 | 0.9992 - 0.99998 | 0.99999 | same | 48 of 48 the same |
| long | 2,410 (last 362 rows compared) | from layer 7, to ~0.83-0.86 in the coda (result_norm 0.929) | 0.9936 | same | 32 of 32 the same |

The long prompt's drift is the model's sensitivity, not a fault: two numeric paths of this engine (the silo's - XMX
flash attention in half, Q8_0-quantized activations - and its own kernels' - float32 throughout) differ from each
other by about as much (layer 29's output cosine 0.970, the coda's 0.85-0.92, result_norm 0.985, the logits 0.998),
and each is as far from llama.cpp (0.937 / 0.934 at layer 29, result_norm 0.929 / 0.929). The 48 applications a token
- the same weights three times, the loop's messages, the depth mixes - amplify a rounding difference; a 512-row chunk
instead of 2,048 changes nothing (not the chunking). Both cards give the same tokens (B70 and B65: 48 / 128 / 32 rows,
the medium prompt's near tie at 35 on both).

- **Kernels against ggml**: every expansion (Q8_0, NVFP4, BF16 - `llm kernels` with `NS_INK2_DEQ_REF` =
  `reference/inkling2/deq-ref.cpp`'s rows of ggml's `dequantize_row_*`) bit for bit; the silo's repacked products
  within the Q8_0 activation rounding (rel err 4.5e-4 / 6.3e-4 on NVFP4 experts, the float products 1e-8), and a
  16-row pass's columns bit for bit its 1-row passes.
- **spec-check** (a verify pass of [token, draft] against one-row decode): 0 difference, the top token the same in 46
  of 46 rows, on both cards and both quants.
- **Paths against each other** (`llm generate --score`, 256 tokens of prose, KL of one against the other): the silo's
  decode against its own kernels 0.11 (top-1 89%), the silo's prompt rows (64 a pass) against its decode rows 0.07 -
  the same sensitivity again; 8-row passes against 1-row passes 0.00000 (bit for bit). UD-Q4_K_XL against
  UD-Q8_K_XL (512 tokens, both on the silo): KL 0.142, the same top token 92.8%, perplexity 35.4 against 34.4 - within
  the paths' own spread on this text, so the bigger file buys little here (Unsloth's own KLD 0.0107 is measured on one
  numeric path).

## Speed

UD-Q4_K_XL, one card, greedy, the prompt then 128 generated tokens (`llm generate --ids`: `pp` the prompt's
tokens a second, `tg` the generated tokens a second after it). No drafter (see below), so prose and code
generate at the same tg (nothing in a decode step depends on the text).

| card | pp 512 | pp 4K | pp 32K | tg after 512 | tg after 4K | tg after 32K | tg, short chat |
|---|---|---|---|---|---|---|---|
| B70 | 1,138 | 2,085 | 1,657 | 57.3 | 54.6 | 41.8 | 57.6 |
| B65 | 832 | 1,470 | 1,080 | 51.7 | 45.7 | 33.1 | 52.4 |
| B70, UD-Q8_K_XL | 925 | 1,931 | - | 46.9 | 45.0 | - | 47.4 |
| llama.cpp 690b87d, CPU (Ryzen 7 7700X, 12 threads) | 39.1 | - | - | 10.6 (tg128) | - | - | - |

Both cards together: the model fits one card with 256K of context, so a split would only add a hop a layer
application (48 a token); the cards serve two conversations instead (`gpus: '0|1'`). Not measured.

**The bound.** A token reads 4.00 GB (UD-Q4_K_XL; the loop counted three times): attention, router and tap projections
1.43, 8 experts x 48 applications 1.85, the controllers 0.23, the head 0.49. At the silo's measured DRAM rate on the
B70 (the head product, 548 GB/s) that is 7.3 ms = 137 tok/s (152 at 608 GB/s); tg 57 is ~42% of it. Where the 17.4 ms
go (device time, `NS_INK2_PROFILE=gpu NS_PROFILE=gpu`): the experts' gate | up 3.6 ms and down 1.8 (~330 GB/s), the
dense products 2.1 (five a layer in one launch) + 1.8, the depth mixes 1.8 (117 a token, one work-group a row), the
attention 1.2, the controllers 0.9 + 0.6, the post-projection step 0.8, the remaining small launches; ~2 ms of launch
gaps (about 1,000 launches a token). UD-Q8_K_XL reads 5.77 GB a token (bound 95 tok/s).

What moved it (B70 tg on the short chat): the engine on its own kernels 20 -> the silo's repacked products and a
sub-group router 41.7 -> fused decode steps (depth mix + norm + quantization; convolutions + clip / norm + cache
write; merge + gate + quantization; convolution + residual) 44.5 -> the controllers' down product rewritten (z in
local memory, 4 rows a sub-group) 57.1. pp: XMX flash attention for prompts (museglimmer's, with the relative bias
and the sink) took pp 4K from 945 to 2,100 and pp 32K from 517 to 1,657.

Tried and dropped: the router's choice made inside the experts' gate | up launch (every work-group recomputing it:
gate | up 3.6 -> 4.8 ms for 0.6 saved); loading an NVFP4 line's raw bytes before the row loop (3.6 -> 4.0 ms); a
512-wide depth mix (no change).

## Round 2: decode toward the bound, and the drafter

**Where a token's time goes** (B70, UD-Q4_K_XL, `NS_INK2_PROFILE=gpu NS_PROFILE=gpu`, 256 tokens; device ms a token).
The device time adds up to the wall time (17.3 ms against 1 / 58.0 tok/s): the host stays ahead and the launches run
back to back, so SYCL graphs or fewer launches alone buy nothing here (the kernels' own time is the cost).

| kernel | before | after | what changed |
|---|---|---|---|
| experts gate / up | 3.66 | 3.69 | (unchanged; a two-way split of the lines was slower: 4.9 on the B65) |
| experts down | 1.80 | 1.82 | |
| dense products (q k v r gate in one launch / the rest) | 2.14 + 1.84 | 2.22 + 1.86 | |
| depth mixes (117 a token) | 1.83 | 1.18 | templated on its states and queries, 576 threads |
| decode attention | 1.39 | 0.99 | a lane a key, the split's softmax at once (no reduction a key) |
| router product + choice | 0.44 + 0.65 | 0.75 | rows in quarters; the K largest by a parallel rank |
| controllers (down, apply, norms) | 0.94 + 0.63 + 0.61 | 0.44 + 0.40 + 0.43 | three controllers a launch each |
| post-projection step | 0.84 | 0.84 | (the sink and tap projections folded in) |
| B70 tg, short chat | 58.0 | 66.1 | (device time 15.8 ms) |

B65 the same way: tg 52.4 -> 59.4. The bound is unchanged (4.0 GB a token, 7.3 ms on the B70): tg 66 is ~48% of it.
pp is unchanged (B70 1,147 / 2,089 / 1,655 at 512 / 4K / 32K; tg after them 65.9 / 58.9 / 43.4).
The rest is in the expert products (~330 GB/s of the ~550 the dense ones reach): with the NVFP4 decoding table
removed (a wrong-answer experiment) they stream at 465 GB/s, so the code decode costs ~30%; the rest is latency.

**The DSpark drafter** (`dspark-Inkling-2-Mini-Q8_0.gguf` beside the model, 470 MB with the fold). Reference: SGLang's
`models/inkling2_mtp.py`, `dspark.py`, `dflash.py`, `kernels/ops/speculative/inkling2_mtp.py` (llama.cpp's mainline
and Unsloth's fork b12588 have DSpark, but neither captures Inkling's looped features); the original repository
ships only the weights. The target keeps four BF16-rounded features a position (the stream going into applications 5,
23, 41 and the head's normed input); each drafter layer's context is their softmax(`dspark_fuse`) mix normed, its k
(normed, NEOX at theta 1e6) and v cached; a draft is one non-causal pass of [last token, MASK x n] (layers 0 and 2
over a 1,024 window), the drafter's norm, the target's head; the Markov head's RNN then runs a position at a time
(state, w1[previous token], hidden row, f_rnn) and its latent goes through `dspark_hidden_out` folded into the head at
load (vocab x 256 BF16) as a bias; drafts are the argmaxes of softcap(base + bias). A draft the drafter gives less
than `NS_INK2_DRAFT_PMIN` (default 0.7) ends the block. Verify passes keep the engine's identity: greedy text drafted
= plain (short / medium / long the same tokens), sampled text drafted = plain (the same seed, the same 200 tokens),
spec-check 0.

What a verify costs (B70, `--score` passes of the model's own text): 1 row 16.4 ms, 2 rows 21.3, 3 rows 24.9, 4 rows
28.4, 5 rows 32.2, 8 rows 42.0 - ~4 ms a row. The experts the rows choose (`NS_INK2_UNION=1`, distinct experts a
layer application; prose and code alike): 8.0 / 12.6 / 16.2 / 19.2 / 22.0 / 28.5 for 1 / 2 / 3 / 4 / 5 / 8 rows. A
verify reads each distinct expert once for all its rows (`moe_union`, `moe_gu_union`, `moe_down_union`; bit for bit
the per-pair kernels' sums) - little faster in practice (the pairs of a shared expert already met in L2).

tg on the B70 (400 tokens, the chat template; `drafts` 3 and p_min 0.7 the defaults):

| text | temperature | plain | 2 drafts | 3 drafts | 5 drafts | 3 drafts, no p_min |
|---|---|---|---|---|---|---|
| prose | 0 | 64.6 | 66.7 | 66.9 | 65.1 | 56.6 |
| code | 0 | 65.0 | 85.1 | 88.4 | 89.8 | 86.3 |
| prose | 1.0 | 62.3 | 68.2 | 67.5 | 64.8 | 58.2 |
| code | 1.0 | 62.0 | 94.3 | 99.2 | 104.2 | 98.2 |

UD-Q8_K_XL on the B70: prose 51.5 -> 53.4 greedy, 49.7 -> 52.5 at 1.0; code 51.5 -> 87.7, 49.6 -> 90.2; pp 876 / 1,892.

and on the B65:

| text | temperature | plain | 2 drafts | 3 drafts | 5 drafts | 3 drafts, no p_min |
|---|---|---|---|---|---|---|
| prose | 0 | 58.5 | 60.1 | 59.6 | 57.7 | 49.8 |
| code | 0 | 58.7 | 78.0 | 80.1 | 80.8 | 76.0 |
| prose | 1.0 | 55.8 | 56.8 | 56.6 | 55.0 | 45.9 |
| code | 1.0 | 55.6 | 77.7 | 83.8 | 85.7 | 79.6 |

UD-Q8_K_XL on the B65: plain 46.8 / 45.4 (prose, greedy / 1.0), drafted 49.3 / 45.9; code 46.8 -> 65.4 greedy, 44.9 ->
68.9 at 1.0; pp 725 / 1,374 at 512 / 4K. Acceptance at temperature 1.0 with the defaults: code 90%, prose 65% of
the drafts verified (the gate verifies about half as many prose drafts).

GPU sampling (`ns_ink2_sample`): the 256 likeliest are now found among the values within 1 .. 64 of the largest
(6 scans of the vocabulary, not 34); the same draws (a 200-token sampled run identical before and after).

## Round 3: the NVFP4 products without a table, the drafter retuned

**The expert products.** The decode table in local memory was the cost, not the reads: 18 gathers a 32-code line
(16 code bytes, 2 scales) per row. Filling it per work-group was only 2.5% (B65: 283 against 276 GB/s without the
fill); a register table read by sub-group shuffles was 4x slower (66 GB/s). The codes are now decoded in the word's
arithmetic - four codes a 32-bit word: magnitude c = code & 7 is the value up to 4, and from 4 on c + (c & 3) +
2 b0 b1 gives 4 6 8 12; the sign by a borrow-free subtraction ((m | 0x80) - 2m when negative, ^ 0x80) - and the UE4M3
scales by their bits; the same bytes and floats as ggml's table (all 65,536 code quads and 256 scales checked), so
every product is bit for bit what it was (spec-check 0, the silo-against-own-kernels KL unchanged to the digit).

| | B70 before | B70 after | B65 before | B65 after |
|---|---|---|---|---|
| 8 experts' gate / up + down, streamed (GB/s) | 329 | 382 | 276 | 314 |
| without any decode (the bound of this kernel shape) | 465 | - | - | 446 |
| experts, device ms a token | 5.50 | 5.05 | 6.35 | 5.82 |

What else was tried: rows a sub-group (2 / 4 / 8 values of gate | up, 2 / 4 / 8 down rows: within 4%); unrolling the
line loop by 2 or 4 (no change); a two-way split of the lines (slower). Dense products of few rows (under 16K a
launch: q k v r gate, the output projection) now take a row a sub-group - the attention output (2,304 rows of 3,072)
still streams at ~220 GB/s alone, latency-bound; mv-many 2.2 -> 2.06 ms, mv 1.86 -> 1.77.

GPU sampling: the windows are now 1/8 .. 22.6 by factors of sqrt 2 and up to 8K candidates (the K-th largest is the
same for any window): temperature 1.0 plain tg on the B70 65.3 -> 67.4.

**The drafter.** A draft below p_min now stops its block on the GPU: the later steps' fold products and picks do
nothing (a 103 MB read each). That made longer blocks nearly free when unsure; retuned at temperature 1.0 (B70 /
B65, tg, 400 tokens):

| drafts, p_min | prose B70 | code B70 | prose B65 | code B65 |
|---|---|---|---|---|
| plain | 67.2 | 65.1 | 59.6 | 57.3 |
| 3, 0.7 (round 2) | 71.7 | 102.0 | 59.2 | 84.6 |
| 4, 0.8 | 71.9 | 107.7 | 60.0 | 87.9 |
| **5, 0.8 (default)** | 71.7 | 110.7 | 59.7 | 89.4 |
| 5, 0.6 | 70.4 | 108.1 | 57.4 | 85.4 |

A first version left the stopped picks' tokens unwritten, and the next Markov step indexed w1 by arena garbage: a GPU
page fault on both cards (15:14, the runs stopped by name). The stopped pick now writes token 0 and the Markov input
clamps its token to w1's rows.

What a 4-row verify costs (28 ms against 16): the experts the rows choose (19 distinct a layer application against 8)
- the union kernels decode each expert's lines once for all its rows, so the cheaper decode helps there in full.

**Round 3 tables** (400 tokens, the chat template, plain / drafted with the defaults):

| card, quant | prose, 0 | code, 0 | prose, 1.0 | code, 1.0 | pp 512 / 4K / 32K |
|---|---|---|---|---|---|
| B70 Q4 | 68.7 / 69.3 | 68.7 / 91.3 | 67.4 / 71.8 | 65.1 / 110.8 | 1,135 / 2,056 / 1,648 |
| B65 Q4 | 61.3 / 61.5 | 61.2 / 83.5 | 59.7 / 59.8 | 57.3 / 89.5 | 836 / 1,477 / 1,084 |
| B70 Q8 | 52.9 / 54.9 | 52.1 / 95.1 | 51.6 / 54.0 | 50.3 / 95.4 | 859 / 1,851 / - |
| B65 Q8 | 47.5 / 49.9 | 47.7 / 66.2 | 46.7 / 47.7 | 45.1 / 71.8 | 719 / 1,362 / - |

Short chat tg (256 tokens, greedy): B70 66.1 -> 70.0, B65 59.4 -> 62.0. The greedy references unchanged (short 48 / 48,
medium the near tie at 35, long 32 / 32), spec-check 0 on both cards and quants, drafted text = plain text greedy and
sampled.

## Round 4: a shorter decode; what did not pay

**The NVFP4 decode in 16 operations a word** (from 20): the repacking now stores -0 (code 8) as +0 (code 0) - the same
value - so a decoded magnitude negates as (m ^ 0xFF) + 1 with no carry out of its byte, and the b0 b1 term takes one
fewer step. The same bytes, so every product is what it was (the silo-against-own-kernels KL and the sampled tokens
of round 3 reproduced to the bit on both cards). Experts a token: B70 5.05 -> 4.83 ms (gate | up 3.33 -> 3.22, down
1.71 -> 1.62; 383 GB/s by the profile), B65 5.82 -> 5.49 (337 GB/s).

Tried and dropped (each measured, then reverted):

| change | what happened |
|---|---|
| the attention-output product (2,304 rows of 3,072) with its row's lines split over 4 sub-groups and an SLM sum | slower: the projections 2.1 -> 2.9 ms (B65) - four times the work-groups, each too short |
| two lines in flight a lane (separate sums) for one-row products | no change (2.12 / 1.70 ms) |
| the attention's convolution and residual made inside the FFN's depth-mix launch (one row) | the convolution's launch saved 0.11 ms, the mix grew 0.18 (one work-group a row doing 2,304 channels serially) |

The depth mixes (1.2 ms, 117 a token) and the post-projection step (0.83) stay latency-bound single-work-group launches;
neither fusion above nor more threads helped. The 4-row verify still reads 19 distinct experts a layer against 8 (the
union kernels decode each once for all its rows).

**Round 4 tables** (400 tokens, the chat template, plain / drafted with the defaults; short chat tg greedy):

| card, quant | short chat | prose, 0 | code, 0 | prose, 1.0 | code, 1.0 | pp 512 / 4K / 32K |
|---|---|---|---|---|---|---|
| B70 Q4 | 71.0 | 69.8 / 70.3 | 70.1 / 93.3 | 67.6 / 72.5 | 65.7 / 112.0 | 1,134 / 2,095 / 1,650 |
| B65 Q4 | 63.1 | 61.8 / 62.0 | 61.8 / 85.5 | 59.7 / 60.7 | 57.9 / 90.9 | 831 / 1,458 / 1,084 |
| B70 Q8 | - | 53.7 / 55.6 | 53.8 / 95.2 | 52.2 / 54.5 | 50.9 / 96.1 | 1,013 / 1,910 / - |
| B65 Q8 | - | 48.4 / 50.5 | 48.5 / 67.2 | 46.9 / 48.3 | 45.6 / 73.2 | 720 / 1,361 / - |

## Round 5 (2026-12-03): the drafter's standing cost (docs/drafters.md applied)

The method of docs/drafters.md sections 2-3 (MiniMax round 10's four cuts), on UD-Q4_K_XL. Build copy from main 0a31870;
"main" below is main's binary (6093e10, the same inkling2 code), "new" this round's.

**Bound first.** The fixed 300-token text fed a token a pass (`NS_SCORE_ROWS=1 --score t300`, B70), the drafter loaded and
never drafting, two runs each:

| | no drafter (`--no-mtp`) | main | new, `NS_INK2_DRAFT_LAZY=0` | **new (lazy feed)** |
|---|---|---|---|---|
| ms a pass | 14.39, 14.41 (14.40, 14.75 a run earlier) | 14.50, 14.49 (14.52, 14.51) | 14.51, 14.49 | **14.40, 14.38** |

The standing cost was 0.10 ms a pass (0.7%), against MiniMax's 8 ms of 68: the drafter's cache feed is 16 small launches
(3 layers x context mix, k and v products of 1,024 x 2,304, norm + rotation, store; f_rnn) that the host keeps ahead
of, and its 0.47 GB of weights cost the target nothing (it has no expert slots to lose). The lazy feed takes it to 0.

The drafter pass itself (wall, `generate`, the new `[drafter: ...]` profile line): 2.5-2.7 ms on the B70 against a
14.4 ms one-row pass - mostly the target's head for 5 rows (490 MB), up to 5 fold products (103 MB each, stopped by the
p_min gate), the drafter's own weights (263 MB Q8_0, ~0.5 ms) and ~75 launches. With the lazy feed the pass also feeds
what waits (2.65 against 2.53 ms), the same total.

**The four cuts:**

| cut | here | kept? |
|---|---|---|
| lazy cache feed (`NS_INK2_DRAFT_LAZY`, default 1) | a decode pass (up to 8 rows) copies its features [t, 4, C] into the session (64 rows at most, 2.4 MB a session); the next drafter pass feeds them first, a decode pass's width (8 rows) at a time so the products are bit for bit a pass's own, then f_rnn from the last committed row; a rollback trims what waits, a prompt pass feeds it and then its own rows, `save` / `copy_session` feed it first, `reset` / `restore` drop it | **kept**: standing cost 0.10 -> 0 ms; two sessions decoding together (no drafts) 0.7-0.8% faster; single-session tg the same (a drafter pass follows every step) |
| ring caches | layers 0 and 2 were rings already (1,024 window + chunk + block); layer 1 attends to the whole context (the file's `sliding_window_pattern` [1, 0, 1]), so its cache cannot be a window | already done where it applies |
| scratch in the prompt arena | the features buffer is [chunk, 4, C] = 75 MB; on MiniMax the arena's VRAM is expert slots between prompts, here nothing would use it (every expert is resident, 256K + 32K fit) | not done: nothing to gain |
| requantize the drafter smaller | the silo multiplies Q8_0 and NVFP4 only (a q4_K drafter needs new silo products, or an NVFP4 quantizer ported to `requant-draft`); bound: 263 -> ~140 MB a drafter pass, <= 0.24 ms of 2.6 (<= 1.5% of a drafted step); VRAM buys nothing (2.86 GiB free at the card's peak) | not done: does not pay; no card `make` step |

Also tried: MiniMax's **backoff** (`NS_INK2_DRAFT_BACKOFF=N`: after N passes in a row that drafted nothing, skip the
next 1, 3, 7, 15 steps' passes). With N = 2 it lost: Inkling's drafts come in short runs after quiet steps, an empty pass
costs 2.6 ms and an accepted draft saves ~11, so the skipped passes cost as many drafts as they saved time (B70 server:
code 102.1 -> 99.5, 8K 66.9 -> 63.8, prose / free prose / 2K the same; prose drafts 101 -> 67 accepted). Default 0 (off),
kept as a switch.

**Through the server** (the build copy's `llm serve`, 127.0.0.1, `--ctx 262144,32768 --parallel 2`, prompt chunks of 2048
in every mode, the prompt cache cleared and both sessions holding something else before each request; `dr.py` in
`~/src/ink2dr` on hardac1). tg, drafts accepted / proposed; pp for the 2K / 8K documents (2,215 / 8,990 tokens). Code c1
(300), prose c2 (Roman history, 300), free prose (the lighthouse story, greedy, 300), sampled = c2 at temperature 1.0
seed 7, documents summarized (200). "pair": c1 and c2 at once, seconds for both.

| B70 Q4 | code | prose | free prose | sampled | 2K doc | 8K doc | pp 2K / 8K | pair (s) | VRAM free at peak |
|---|---|---|---|---|---|---|---|---|---|
| plain (no drafter) | 73.0 | 72.9 | 73.0 | 70.6 | 64.9 | 59.8 | 1,833 / 1,896 | 8.80 | 4,697 MiB |
| main drafted | 102.2 (159/180) | 78.9 (101/134) | 75.9 (83/111) | 73.6 (85/122) | 80.0 (90/108) | 66.9 (79/90) | 1,838 / 1,980 | 8.87 | 2,863 MiB |
| **new drafted** | **102.1** (159/180) | **78.9** (101/134) | **75.9** (83/111) | **73.5** (85/122) | **81.0** (90/108) | **66.9** (79/90) | 1,831 / 1,980 | **8.81** | 2,860 MiB |
| new, backoff 2 | 99.5 (139/154) | 79.0 (67/83) | 75.3 (43/60) | 72.9 (51/76) | 79.7 (68/78) | 63.8 (40/46) | 1,838 / 1,976 | 8.80 | 2,860 MiB |

| B65 Q4 | code | prose | free prose | sampled | 2K doc | 8K doc | pp 2K / 8K | pair (s) | VRAM free at peak |
|---|---|---|---|---|---|---|---|---|---|
| plain | 64.2 | 63.9 | 63.7 | 61.4 | 55.2 | 48.3 | 1,259 / 1,348 | 10.03 | 4,697 MiB |
| main drafted | 83.5 (160/179) | 68.2 (105/136) | 66.9 (85/105) | 62.4 (88/131) | 60.9 (86/105) | 48.3 (74/87) | 1,256 / 1,343 | 10.13 | 2,864 MiB |
| **new drafted** | **83.5** | **68.7** | **66.9** | **62.8** | **60.9** | **49.0** | 1,255 / 1,343 | **10.05** | 2,860 MiB |

The drafter wins on every prompt kind here, free prose included (+4% B70, +5% B65): the gate keeps a pass's cost small
when unsure, and the standing cost was already small. The cuts change nothing a single request sees (a drafter pass
follows every step, which feeds the same rows the eager feed did); they take back the drafter's cost where no draft
follows - two requests at once (B70 8.87 -> 8.81 s, B65 10.13 -> 10.05 s, plain 8.80 / 10.03). MemAvailable lows
56.5-57.0 GiB in every run, swap unchanged.

**Exact.** Every mode gives the same text on each card: md5 of reasoning + answer through the server, B70 code
c990bcea8d, prose e991ec950a, free prose a09cd50493, sampled 87d1dd3821, 2K 003d831505, 8K f71d33105a; B65 1f1981fd24 /
2015b169f1 / f988e4823e / ed3e878cc5 / 04fea001ba / a59d3d09fe (plain, main, new, backoff alike; the pair's two texts
the same as alone). `generate` (300 tokens, `--ignore-eos`, B70, chunks of 2048) in plain / main / new eager / lazy /
lazy + backoff: generated ids md5 code cf872ca58d, prose 7694587d7a, free c6589a390e, sampled (seed 7) 8e14309fbb in
all five.
`spec-check` (5-row verify passes against one-row decode, 220 rows): 0 difference, top-1 the same in all.

UD-Q8_K_XL on the B70 (`generate`, 300 tokens; plain / main / new): code 54.5 / 85.8 / 86.5, prose 54.4 / 60.7 / 61.5, free
prose 54.6 / 58.0 / 58.5, sampled 52.9 / 55.2 / 55.8; the drafter pass 3.3-3.7 ms (its head is the BF16 one); ids md5 the
same in all three (c49af74df7, bd90636d72, 46dcc999ed, 431bc00ff1).

No card change: the lazy feed is the engine's default and needs no file; the drafter stays Unsloth's Q8_0.

## KV quantization (TurboQuant, 2026-12-20)

The user's directive: TurboQuant KV caches on every LLM engine, the default where they pass the quality gate
(docs/kv-quant.md: the design, the switch, the gate; phase 1 was NemoChonk). **Result here: 6 bits with slot 5 kept
exact passes the noise-relative gate on both cards, so it is the engine's default** (`DEFAULT_KV_QUANT = Some("tq6")`,
`DEFAULT_KV_EXACT = &[5]` in `llm/inkling2/src/engine.rs`; no card sets anything). `NS_KV_QUANT=off` brings back the
exact half caches bit for bit, `NS_INK2_KV_EXACT=none` quantizes slot 5 too, `NS_KV_QUANT=tq8` etc. pick other widths.

**What was built** (`llm/inkling2/src/engine.rs` `slot_tq` / `slot_rows` / `tq_slot`, the silo's
`kernels/llm/inkling2/silo/tq.cpp`, the host side in `crates/kvquant`):
- only the **full-attention slots** (layers 5, 11, 17, 23; slots 5 11 17 23 29 35 41 47 with the loop's passes) - the
  32 KiB a token of context; the 40 windowed slots' rings (1,024 + a chunk) stay half, they do not grow with the context;
- a key or value row of 128 as a TurboQuant row (randomized Hadamard rotation, Lloyd-Max code a coordinate, one float32
  scale): 2-6 or 8 bits, keys and values the same or 8/6, 6/8, 6/4, 4/6, 5/4, 4/5 (`ns_ink2s_tq_supported`);
- the store from the rows as cached (prompt rows: after the clip and the v norm; decode rows: `post_qkv`'s float rows -
  it writes no halves for a TurboQuant slot, `kc` null); prompt rows' attention a copy of `pattn.cpp` (XMX flash with the
  relative bias and the sink) whose staging decodes a tile's codes, the queries rotated before and the output rotated back
  after (`ns_ink2s_tq_rotate`); decode rows' attention a copy of `attn.cpp`'s split kernel with the same staging change,
  the queries rotated first and the merged rows rotated back inside a copy of `merge_gate_xq`
  (`ns_ink2s_tq_merge_gate_xq`: merge, sink, rotation, gate, quantization in one launch);
- sessions, `copy_session`, checkpoints (`save` / `restore` size each buffer by the slot's rows) and the prompt cache's
  fingerprint (`inkling2 tq6-kv-exact[5] conv-state ...`; exact caches keep the old `f16-kv` string, so old
  checkpoints still mount); the DSpark drafter's own caches stay half (its full-context layer is 4 KiB a token, and its
  drafts are verified exactly);
- `off`: the old path untouched - the greedy records (2 prompts x 128 tokens) and generated ids (96 tokens after 4K of
  docs and of code, drafter on: drafts 24 of 26 and 75 of 79 accepted, as before) identical to main's build (`t1.sh`, B65), every
  exact run deterministic.

A row of 128 is 100 bytes at 6 bits (+ 4 the scale), 132 at 8, 68 at 4, against 256 as half. A token of context:

| caches | a full slot (8 key heads, K + V) | a token (8 full slots) | x |
|---|---:|---:|---:|
| exact (off) | 4,096 B | 32.00 KiB | 1 |
| tq8 | 2,112 | 16.50 | 1.94 |
| tq8, slot 5 exact | - | 18.44 | 1.74 |
| **tq6, slot 5 exact (default)** | 1,600 | **14.94** | **2.14** |
| tq6 | 1,600 | 12.50 | 2.56 |
| tq4 | 1,088 | 8.50 | 3.76 |

**The 6-bit loads.** The first build read a 6-bit row's 6 bytes as three 2-byte loads: pp at 32K fell 21%, at 128K
41%, tg 11% / 22%. Two aligned 4-byte loads and a shift (`dec8<6>`) give the same codes at tq8's speed (B70, 32K, one
run: pp 1,274 -> 1,596, tg 39.8 -> 44.7; off 1,621 / 44.9). Sub-word loads are what cost, not the 6-bit arithmetic.

### The gate

As docs/kv-quant.md "The gate": against the exact caches on the same card, 256 held-out tokens after 4K, 32K and 128K
of two texts - the repository's docs (`p<N>.ids`, perplexity 4.5-6.8) and its source code (`code-p<N>.ids`, 1.17-1.89),
tokenized with this model's tokenizer (`tok.sh`) - each cell KL mean / top-1 the same / perplexity (worst row's KL);
greedy: the code and story prompts' greedy text the same for N tokens (the exact run's top-1 / top-2 gap where they
part), and the teacher-forced agreement over both. The noise floor: the exact caches on the other card (the B65 against
the B70's exact run: rounding alone). A width passes when at every length of both texts its KL <= 1.25x the noise run's
and its top-1 >= the noise run's - 2 points, and the greedy, needle, tool and caching checks hold.

**UD-Q4_K_XL, the B70, docs** (exact perplexity 6.2688 / 4.4816 / 6.7970; bounds KL <= 0.00550 / 0.00250 / 0.00739, top-1
>= 94.1 / 96.4 / 94.5%):

| caches | 4K | 32K | 128K | greedy code; story (agreement) |
|---|---|---|---|---|
| **noise: exact on the B65** | 0.00440 / 96.1% / 6.2892 (0.0664) | 0.00200 / 98.4% / 4.5218 (0.0215) | 0.00591 / 96.5% / 6.7313 (0.0715) | 56 (0.094); 58 (0.081) (98.05%) |
| tq4 | 0.00964 / 95.7% / 6.1428 (0.0694) | 0.00991 / 95.7% / 4.4963 (0.1294) | 0.01695 / 93.0% / 6.7706 (0.2279) | 56 (0.094); 32 (0.171) (97.46%) |
| tq6 | 0.00506 / 95.3% / 6.1991 (0.0580) | 0.00421 / 98.4% / 4.5593 (0.0707) | 0.00872 / 96.9% / 6.7773 (0.0713) | 60 (0.195); 113 (0.046) (98.83%) |
| tq8 | 0.00448 / 96.5% / 6.2337 (0.0604) | 0.00228 / 97.7% / 4.5142 (0.0198) | 0.00579 / 95.7% / 6.8220 (0.1341) | 256; 41 (0.051) (99.61%) |
| tq4, slot 5 exact | 0.00702 / 96.9% / 6.2209 (0.0581) | 0.00650 / 97.7% / 4.5432 (0.0796) | 0.01273 / 95.3% / 6.8410 (0.1033) | 35 (0.195); 41 (0.051) (98.44%) |
| **tq6, slot 5 exact** | 0.00307 / 96.9% / 6.3005 (0.0394) | 0.00197 / 98.8% / 4.4582 (0.0238) | 0.00512 / 96.5% / 6.7265 (0.0337) | 56 (0.094); 86 (0.090) (99.02%) |
| tq8, slot 5 exact | 0.00256 / 97.3% / 6.2938 (0.0393) | 0.00124 / 99.2% / 4.4730 (0.0385) | 0.00349 / 97.7% / 6.8115 (0.0701) | 64 (0.131); 58 (0.081) (99.02%) |

**UD-Q4_K_XL, the B70, source code** (exact perplexity 1.7969 / 1.1704 / 1.8862; bounds KL <= 0.00658 / 0.00191 /
0.01153, top-1 >= 94.9 / 98.0 / 94.9%):

| caches | 4K | 32K | 128K |
|---|---|---|---|
| **noise: exact on the B65** | 0.00526 / 96.9% / 1.7781 (0.1023) | 0.00153 / 100.0% / 1.1742 (0.0538) | 0.00922 / 96.9% / 1.8820 (0.4024) |
| tq4 | 0.01179 / 98.4% / 1.8106 (0.5720) | 0.00357 / 99.2% / 1.1728 (0.1605) | 0.01315 / 96.5% / 1.8869 (0.3055) |
| tq6 | 0.00693 / 97.3% / 1.8032 (0.1704) | 0.00315 / 99.2% / 1.1679 (0.1072) | 0.00708 / 97.7% / 1.8809 (0.1071) |
| tq8 | 0.00741 / 98.0% / 1.8229 (0.1509) | 0.00242 / 99.6% / 1.1717 (0.1541) | 0.00655 / 98.0% / 1.8816 (0.1038) |
| tq4, slot 5 exact | 0.00833 / 97.3% / 1.8269 (0.4470) | 0.00383 / 99.6% / 1.1745 (0.2731) | 0.01248 / 96.9% / 1.9098 (0.2896) |
| **tq6, slot 5 exact** | 0.00414 / 98.8% / 1.7969 (0.0778) | 0.00080 / 100.0% / 1.1698 (0.0293) | 0.00559 / 98.0% / 1.8901 (0.2407) |
| tq8, slot 5 exact | 0.00347 / 98.0% / 1.7972 (0.1003) | 0.00088 / 99.2% / 1.1721 (0.0476) | 0.00379 / 97.7% / 1.8890 (0.0584) |

**UD-Q8_K_XL, the B70, docs** (exact perplexity 6.2132 / 4.4783 / 6.7786; bounds KL <= 0.00524 / 0.00296 / 0.00796, top-1
>= 94.9 / 96.4 / 95.7%):

| caches | 4K | 32K | 128K | greedy code; story (agreement) |
|---|---|---|---|---|
| **noise: exact on the B65** | 0.00419 / 96.9% / 6.2722 (0.1794) | 0.00237 / 98.4% / 4.5076 (0.0551) | 0.00637 / 97.7% / 6.8102 (0.0899) | 56 (0.167); 41 (0.136) (99.22%) |
| tq4 | 0.01099 / 93.4% / 6.2405 (0.4332) | 0.00946 / 97.7% / 4.4716 (0.1093) | 0.01586 / 93.8% / 6.8409 (0.2729) | 4 (1.168); 41 (0.136) (97.07%) |
| tq6 | 0.00618 / 94.1% / 6.1224 (0.2837) | 0.00434 / 98.4% / 4.5722 (0.0699) | 0.00815 / 96.1% / 6.7212 (0.1000) | 64 (0.005); 89 (0.115) (98.83%) |
| tq8 | 0.00444 / 96.1% / 6.2254 (0.2677) | 0.00330 / 97.7% / 4.5525 (0.1694) | 0.00602 / 98.4% / 6.7292 (0.0643) | 237 (0.035); 95 (0.079) (99.02%) |
| **tq6, slot 5 exact** | 0.00394 / 95.7% / 6.2248 (0.2485) | 0.00204 / 98.4% / 4.5195 (0.0386) | 0.00440 / 98.4% / 6.7645 (0.0535) | 56 (0.167); 58 (0.079) (98.63%) |
| tq8, slot 5 exact | 0.00338 / 97.3% / 6.2053 (0.2546) | 0.00130 / 98.4% / 4.5017 (0.0243) | 0.00286 / 96.9% / 6.8530 (0.0548) | 56 (0.167); 253 (0.031) (99.02%) |

**UD-Q8_K_XL, the B70, source code** (exact perplexity 1.7922 / 1.1692 / 1.8937; bounds KL <= 0.00611 / 0.00353 /
0.00786, top-1 >= 96.8 / 97.6 / 95.7%):

| caches | 4K | 32K | 128K |
|---|---|---|---|
| **noise: exact on the B65** | 0.00489 / 98.8% / 1.8150 (0.0671) | 0.00282 / 99.6% / 1.1687 (0.1575) | 0.00629 / 97.7% / 1.8930 (0.1400) |
| tq4 | 0.00950 / 98.8% / 1.8163 (0.1122) | 0.00444 / 98.4% / 1.1626 (0.1176) | 0.01679 / 96.9% / 1.8994 (0.4637) |
| tq6 | 0.00939 / 98.0% / 1.8307 (0.3845) | 0.00393 / 99.2% / 1.1765 (0.1436) | 0.01113 / 97.7% / 1.8888 (0.6906) |
| tq8 | 0.00713 / 98.0% / 1.8263 (0.1694) | 0.00344 / 99.2% / 1.1748 (0.1394) | 0.00477 / 98.8% / 1.8880 (0.0911) |
| **tq6, slot 5 exact** | 0.00409 / 98.0% / 1.8079 (0.1647) | 0.00230 / 99.6% / 1.1729 (0.1127) | 0.00517 / 98.4% / 1.9107 (0.1700) |
| tq8, slot 5 exact | 0.00223 / 98.4% / 1.7988 (0.0336) | 0.00120 / 100.0% / 1.1742 (0.0463) | 0.00239 / 98.8% / 1.9024 (0.0483) |

**Verdict.** With every full slot quantized nothing passes: tq8 fails only the source code at 4K and 32K on UD-Q4_K_XL
(0.00741 against 0.00658, 0.00242 against 0.00191) and the docs at 32K and code at 4K on UD-Q8_K_XL - narrowly, so the
brief's ideas were tried. **Per-slot widths** decided it (`sens.sh`: tq8 on one slot at a time, the other seven exact,
UD-Q4_K_XL source code, KL at 4K / 32K):

| quantized slot | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | all eight |
|---|---|---|---|---|---|---|---|---|---|
| KL | 0.00634 / 0.00314 | 0.00377 / 0.00082 | 0.00176 / 0.00062 | 0.00001 / 0.00000 | 0.00051 / 0.00022 | 0.00022 / 0.00007 | 0.00009 / 0.00004 | 0.00005 / 0.00002 | 0.00741 / 0.00242 |

Slot 5 - layer 5, the first full-attention layer, in the prelude before the loop - alone moves the distributions about
as much as all eight (its error runs through the 42 layer applications after it); the slots of the loop's later
passes and the coda hardly count. With slot 5 exact, **tq8 and tq6 pass on both cards** (every length, both texts; the
greedy texts part only at near ties, < 0.25), tq4 still fails. The smallest passing width, tq6 with slot 5 exact, is the
default. Not tried: mean-centring keys (the sink logit would need the same shift), keys at 8 with values exact (not needed
once slot 5 was found).

### Speed and memory (the default, tq6 with slot 5 exact; pp = prompt, tg = generation, tok/s)

Paired runs (`spd.sh` in /var/mnt/4TBSSD/tq2-work: each round each length off then the default, `llm generate --ids
<N - 456 tokens of the docs, then the code> --max 128 --ignore-eos --no-mtp`; pp the prompt's tokens a second, tg the
128 tokens after it; n = 4 rounds, the mean paired difference and its 95% t interval):

| card | context | pp off | pp tq6 (default) | pp change | tg off | tg tq6 | tg change |
|---|---:|---:|---:|---|---:|---:|---|
| UD-Q4_K_XL, B70 | 4K | 2,011 | 1,991 | -1.0% [-1.4, -0.7] | 63.71 | 63.38 | -0.8% [-1.8, +0.2] |
| | 32K | 1,651 | 1,606 | -2.7% [-3.1, -2.3] | 45.41 | 44.70 | -1.6% [-1.7, -1.4] |
| | 128K | 944 | 894 | -5.0% [-6.1, -3.9] | 22.96 | 22.37 | -2.6% [-2.7, -2.5] |
| | 256K | 598 | 560 | -6.5% [-6.9, -6.1] | 13.01 | 12.70 | -2.4% [-2.9, -1.9] |
| UD-Q8_K_XL, B65 | 4K | 1,329 | 1,309 | -0.1% [-4.2, +4.0] | 42.70 | 42.50 | -0.6% [-1.5, +0.3] |
| | 32K | 1,033 | 998 | -2.8% [-4.4, -1.2] | 29.80 | 29.18 | -2.0% [-2.5, -1.4] |
| | 128K | 563 | 525 | -6.6% [-7.1, -6.1] | 14.35 | 13.79 | -3.9% [-3.9, -3.9] |

The caches cost a few percent: every cached row a tile reads is decoded (a codebook lookup a coordinate) in the prompt
and decode attention, and long contexts are attention-bound here (tg 63 at 4K, 13 at 256K). One-run probes on the B70
(32K / 128K, pp / tg): tq8 1,583 / 43.6 and 857 / 21.8, tq4 1,640 / 44.6 and 921 / 22.7 - 8 bits is the slowest of the
widths at long context (its 256-entry codebook in local memory). The gain is memory:

| card | exact (the cards today) | tq6, slot 5 exact (default) |
|---|---|---|
| UD-Q4_K_XL, B70 (+ drafter) | 256K + 32K (the card; ~334K in all by the plan) | **512K + 32K** loads and serves (16.4 GiB loaded); 768K + 32K needs 33.3 GiB of 31.8; 640K + 32K loads with prompt chunks of 1,024 (512K + 32K keeps 2,048) |
| UD-Q8_K_XL, B65 (+ drafter) | 128K + 32K (the card); 256K alone just fits | **256K + 32K** loads and serves (20.9 GiB loaded): the new card `model-cards/llm/inkling-2-mini-q8kxl-256k.yml` (not registered); 384K + 32K loads but its 32K session does not fit |

**Live, a test server with the defaults** (`srv.sh`: the card's own shape, the drafter on): UD-Q4_K_XL on the B70 at
262144,32768 - a tool call through /v1/chat/completions right (`get_weather` with `{"city":"Paris"}`), a second turn
reused 95 of its 108 prompt tokens (directive 1), and the needles (`needle7.py`, three vaults in one document, effort
low) **3 of 3 at 250,394 prompt tokens** (pp 570-575, tg 11.6-12.1 after, drafts accepted). (No checkpoint was saved
at that length: 250K positions are ~3.6 GiB of caches with these rows, ~4 GiB with the rings and the drafter's, over the
prompt cache's 4,096 MiB default - so each vault's request read the document again.) UD-Q8_K_XL on the B65 at
262144,32768 (the new card's shape): the tool call and the reuse (95 of 108) right, **needles 3 of 3 at 250,395 prompt
tokens** (pp 328-331, tg 6.7-7.0 after).

**Toward 4 bits** (the user's request after these numbers): with slot 5 exact, k6v4 (13.2 KiB a token) and k5v4
(12.3) fail the gate as tq4 does - docs/kv-quant.md "Toward 4 bits" has the numbers and the other ideas tried.

## Copy drafts (2026-12-26)

The qwen4 engine's echo (docs/ports/qwen4-35b-a3b.md round 11; after the museglimmer engine's, itself after Sneo's Muse Glimmer
work, MIT) beside the DSpark drafter: when the answer repeats the conversation, the continuation of the earlier copy is a draft
that costs no drafter pass. Build copy, scripts and work dir as nemochonk's copy drafts (docs/ports/nemochonk.md "Copy drafts"):
`/var/mnt/4TBSSD/g5-work/ink/` (`s1.sh`, `s2.sh`), `bench/` (`srv.sh`, `ab.sh`, `tab.py`). pp = prompt tokens / s, tg = generated
tokens / s; greedy, `reasoning_effort` low.

### Step 1: the prize

The q4kxl card as it is (19aca1dd, `llm generate` on the B65, greedy, effort low, the DSpark drafter as served: 5 drafts, the
0.8 gate, the lazy feed), the copy analysis of its texts (`prize.py`, as nemochonk's). Inkling thinks little at effort low: the
900-token edit is mostly the file.

| task | prompt | generated | copy >= 8 / 16 / 32 | in runs >= 8 / 16 / 32 | tg (DSpark drafts kept) |
|---|---|---|---|---|---|
| **whole edit** (1,800 of room) | 1,175 | 1,558 | 77.6% / 71.6% / 63.7% | 1,312 / 1,240 / 1,176 | 96.52 (1,236 / 1,262) |
| edit (900) | 1,175 | 900 | 63.8% / 55.9% / 47.4% | 663 / 591 / 549 | 92.85 (687 / 711) |
| code (Python, 256) | 79 | 256 | 9.0% / 5.9% / 0 | 30 / 30 / 0 | 77.85 (126 / 137) |
| chat (200) | 110 | 200 | 0 | 0 | 61.05 (58 / 76) |
| prose (256) | 45 | 256 | 3.5% / 0 / 0 | 23 / 0 / 0 | 70.76 (97 / 111) |
| long (a 11K-token document question) | 11,129 | 256 | 28.1% / 10.5% / 3.5% | 142 / 72 / 40 | 61.88 (175 / 187), pp 1,262 |
| doc8k (a 15K-token summary) | 15,268 | 256 | 2.7% / 0 / 0 | 14 / 0 / 0 | 44.76 (133 / 154), pp 1,222 |
| doc32k (a 60K-token summary) | 59,627 | 256 | 10.2% / 2.0% / 0 | 47 / 35 / 0 | 23.24 (147 / 168), pp 817 |

q8kxl (B65): the whole edit 77.77 (1,236 / 1,266 kept), code 58.74 (122 / 138).

The echo's first guess with the true prefix (the whole edit, code, chat, prose, long, doc8k, doc32k): 2-token matches 126 of 313
right, 3 78 of 169, 4-5 101 of 166, 6-11 154 of 190 (81%), 12-23 147 of 162 (91%), 24+ 1,061 of 1,071 (99%).

The drafter already keeps 98% of its drafts on the edit (5 a step): a copy step pays only where it keeps more tokens a
millisecond than the drafter's 6-row step and its drafter pass.

### What changed

| change | file | switch | numerics |
|---|---|---|---|
| copy drafts: the decoder indexes its conversation (the server's `set_context`; `generate` the prompt) - `echo.rs`, the qwen4 engine's index and votes | `echo.rs`, engine `Decoder`, lib `set_context` | `NS_INK2_ECHO` (default 1) | none: the verify pass decides every token |
| the planner (nemochonk's `copy.rs` with this engine's shape): per step, planned at the end of the step before, so the drafter makes no pass for a copy step (its features wait in the session: the lazy feed, fed in decode widths once 64 rows wait); the echo's chain cut where its expected tokens a millisecond are most against the conversation's measured drafter steps (their verify pass and their drafter pass) or plain steps - a pass's time the larger of the shape's and the conversation's steps fitted as a + b (rows - 1) (a long context's rows read the whole context); the guesses past a step's first token scaled by the copy steps' yield; a 1.4 margin until the echo has been right 16 times and as often as it claimed and a copy step has yielded at least 0.8, then 1.15; a first guess at least 0.8 likely, at most 3 guesses + 2 for each guess right since the echo's last wrong one, asked a guess at a time while the product of its chances stays at least 0.25; every guess checked against the vocabulary before it reaches the embedding or the drafter's tables (the round-3 page fault's lesson) | `copy.rs`, engine `plan_copy`, `step` | `NS_INK2_ECHO_ROWS` (16), `NS_INK2_ECHO_FIX`, `NS_INK2_STEPLOG` | none |
| the drafter's check: a planned copy chain against the drafter's drafts (its pass runs anyway; ~2.6 ms on the B70): where the drafter, sure of its drafts (its 0.8 gate), parts from the chain within them, the drafter's step goes instead; and every margin x (1 + 2 x the excess of a row's share of a pass, b / a of the steps' fit, over 0.3) | engine `step`, `copy.rs` `fit` | `NS_INK2_ECHO_XCHECK` (default 1) | none |
| copy passes are decode passes of up to MAXV (16) rows - the machinery the drafter's verify passes already have: the silo's products a column at a time (a 16-row pass's columns bit for bit its one-row passes), the rings written by position, the convolutions' states from the pass's snapshots (`conv_keep`) on a rollback, the greedy tokens picked on the GPU | engine `step` | - | bit for bit (spec-check 2..16) |
| copy drafts on by default where the file's output head is not BF16 (UD-Q4_K_XL), off for UD-Q8_K_XL (`echo_default`: they do not pay there, below) | engine `echo_default`, `load` | `NS_INK2_ECHO` (1 on, 0 off) | - |
| `max_verify` is 16 with copy drafts (`nextsycl llm spec-check --rows 2..16`) | lib | - | - |

**What a verify pass costs** (the whole edit on q4kxl, this build's `NS_INK2_ECHO_FIX=N`, a step's wall time from
`NS_INK2_STEPLOG`, medians; the drafter's steps from the same runs - their pass, without their ~2.6 ms drafter pass):

| rows | 1 (plain) | 2 | 4 | 8 | 12 | 16 | the drafter's 6-row step |
|---|---|---|---|---|---|---|---|
| B70 ms a step | 15.39 | 21.36 | 29.66 | 44.50 | 58.38 | 71.54 | 36.6 (5.8 tokens) |
| against one row | 1 | 1.39 | 1.93 | 2.89 | 3.79 | 4.65 | 2.38 |
| B70 run tg, every chain at these rows (1,639 tokens) | 126.75 (copies off) | 90.08 | 112.40 | 122.00 | 120.10 | 113.73 | |
| B65 ms a step | 18.42 | 27.26 | 40.23 | 64.32 | 87.92 | 111.3 | 50.7 |
| B65 run tg (1,558 tokens) | 96.55 (copies off) | 71.69 | 88.17 | 96.38 | 94.63 | 91.26 | |

A row past the first costs ~0.24 of a one-row pass on the B70 (~0.33 on the B65): each row brings its own 8 of 128 experts in
each of 48 layer applications (the union kernels read an expert the rows share once). A 16-row copy step keeps a token for 4.8
ms against the drafter's 6-row step's 6.7 (with its drafter pass) when every guess holds - copies pay only on long sure runs,
and every fixed width loses to the drafter alone; the planner picks them: the whole edit B70 126.75 -> 152.61 (+20.4%, 73 copy
steps, 938 of 991 guesses kept), B65 96.55 -> 111.84 (+15.8%), q8kxl B65 77.66 -> 81.04 (+4.4%, 26 copy steps; the first planner).
It pays on the edits: built.

### Speed: the baseline against this build (server, interleaved)

`bench/ab.sh` as nemochonk's (a test server of the card's registered env: `--ctx 262144,32768` q4kxl, `131072,32768` q8kxl,
`--parallel 2`; the repeated-request sequence first - chat, the whole edit three times, two variants, code - then the 900-token
edit, its first 256, prose, the 11K question, the 15K and 60K summaries; greedy, `reasoning_effort` low). Round 1 the baseline
first, round 2 this build first.

The first planner (the shape, no yield, the ramp from all right guesses, a first copy tried at 0.9), q4kxl on the B70, tg:

| # | task | baseline | first planner | gain | drafts kept / made (DSpark + copies) |
|---|---|---|---|---|---|
| 0 | chat | 73.47 / 73.86 | 73.48 / 73.86 | 0.0% | 64 / 88 |
| 1-3 | whole edit (x 3) | 127.14 / 127.48, 127.11 / 127.43, 127.17 / 127.43 | 146.26 / 146.51, 146.24 / 146.55, 146.22 / 146.41 | +15.0%, +15.0%, +14.9% | 1,357 / 1,391 |
| 4 | varA | 128.71 / 129.32 | 137.48 / 137.85 | +6.7% | 1,287 / 1,317 |
| 5 | varB | 131.49 / 132.29 | 166.95 / 167.20 | +26.7% | 1,289 / 1,312 |
| 6 | code | 108.53 / 110.07 | 112.85 / 113.22 | +3.4% | 167 / 188 |
| 7 | edit (900) | 116.46 / 116.72 | 123.35 / 123.64 | +5.9% | 682 / 711 |
| 8 | edit (256) | 104.19 / 104.50 | 106.20 / 106.45 | +1.9% | 178 / 193 |
| 9 | prose | 74.95 / 76.29 | 75.91 / 76.14 | +0.5% | 78 / 92 |
| 10 | long | 83.17 / 83.91 | 82.82 / 83.03 | **-0.7%** | 169 / 176 |
| 11 | doc8k | 66.03 / 66.34 | 66.04 / 66.14 | -0.1% | 139 / 159 |
| 12 | doc32k | 36.60 / 36.81 | 35.63 / 35.69 | **-2.8%** | 141 / 159 |

q8kxl on the B65, the first planner: the edits +2.5-2.7%, varB +4.1%, code +1.8%, but varA -0.9%, long **-2.7%**, doc32k
**-3.2%**, prose -0.8%. The texts: 13 of 13 the baseline's bytes in every round of both.

The long documents' losses were single copy steps (`ink/s4.sh`, the step log): in the 60K summary one 16-row chain kept 2 of
15 guesses (doc32k 36.80 -> 35.55 with that one step), in the 11K question three chains kept 20 of 35. Every row of a pass reads
the whole context in the full-attention layers, so at 60K a row costs far more than the shape's 0.24 of a pass, and the ramp (3
+ 2 for every right guess in the conversation) had grown on scattered phrase matches. The final planner: the chain's ramp from
the echo's last wrong guess (3 + 2 for each right guess since), no first-copy exception (the 1.15 margin also needs a copy step
in the conversation and a yield of at least 0.8), the copy steps' yield (nemochonk's), and a pass's time the larger of the shape's and the conversation's steps fitted as a + b (rows - 1) - the drafter's 2- to
6-row steps measure what a row costs at the context they run at.

The intermediate builds (q4kxl, B70, two rounds each unless said; tg gain over the baseline): the yield and the ramp from the
last wrong guess (rounds 3-4) - edits +14.3-14.6%, long -0.5%, doc32k **-1.7%**; with the first copy step at the full margin
(rounds 5-6) - varA no longer copied (-0.3%), long **-1.6%**, doc32k **-1.7%**; with the drafter's check (round 7, one round) -
edits +15.7%, varA +22.0%, varB +24.0%, long +0.8%, doc32k **-1.8%** (still one 9-row copy step there: the drafter agreed with
the chain's first guesses and the chain broke off past them). The 60K summary's step log: a 6-row drafter step 98 ms, a
one-row step 28.7, so a row costs ~0.48 of a pass there (0.33 at 11K, 0.24 at 1K). **The final planner** adds the drafter's
check (`NS_INK2_ECHO_XCHECK`: a planned chain against the drafter's drafts - the drafter's pass runs anyway, and where it parts
from the chain within its own drafts its step goes instead) and a dearer margin where a row is dear: past 0.3 of a pass (the
steps' fit) every margin grows by twice the excess.

**The final planner** (the last commit), q4kxl on the B70, rounds 9 (baseline first) and 10 (this build first), tg:

| # | task | baseline | this build | gain | drafts kept / made (DSpark + copies) |
|---|---|---|---|---|---|
| 0 | chat | 72.31 / 73.82 | 73.85 / 73.85 | +1.1% | 64 / 88 |
| 1 | whole edit | 126.75 / 127.45 | 148.37 / 148.38 | **+16.7%** | 1,371 / 1,404 |
| 2 | whole edit again | 127.41 / 127.39 | 147.03 / 147.07 | **+15.4%** | 1,365 / 1,396 |
| 3 | whole edit again | 127.41 / 127.32 | 148.52 / 148.41 | **+16.6%** | 1,372 / 1,405 |
| 4 | varA | 128.95 / 129.22 | 157.12 / 157.11 | **+21.7%** | 1,356 / 1,384 |
| 5 | varB | 131.63 / 132.18 | 163.90 / 163.90 | **+24.3%** | 1,288 / 1,310 |
| 6 | code | 108.99 / 109.94 | 112.15 / 112.18 | +2.5% | 166 / 187 |
| 7 | edit (900) | 116.63 / 116.56 | 126.31 / 126.25 | +8.3% | 703 / 732 |
| 8 | edit (256) | 104.51 / 104.39 | 106.19 / 106.24 | +1.7% | 178 / 193 |
| 9 | prose | 74.99 / 76.31 | 76.07 / 76.03 | +0.5% | 78 / 92 |
| 10 | long | 83.34 / 83.93 | 84.45 / 84.43 | +1.0% | 169 / 176 |
| 11 | doc8k | 66.05 / 66.29 | 66.31 / 66.29 | +0.2% | 139 / 158 |
| 12 | doc32k | 36.61 / 36.81 | 36.80 / 36.80 | +0.2% | 142 / 158 (no copy step) |

pp unchanged (doc32k 1,306 / 1,317 against 1,317 / 1,317). The texts: 13 of 13 the baseline's bytes in both rounds (and in every
earlier round). The repeated edits keep their speed in one process (148.4, 147.0, 148.5).

q4kxl on the **B65** (one round, the baseline first; the build of the drafter's check and the dear-row margin, before the last
commit's chain reach): chat +0.2%, the whole edit 96.80 / 96.87 / 96.86 -> 107.35 / 107.40 / 107.41 (**+10.9%**), varA +9.0%,
varB +16.7%, code +1.7%, edit (900) +4.9%, edit (256) +1.5%, prose +0.1%, long +0.5%, doc8k 0.0%, doc32k 0.0%; 13 of 13 texts
the baseline's bytes.

q8kxl on the **B65** (rounds 5 / 6, the same build): chat +0.4%, the whole edit +0.9-1.1%, varA +1.3%, varB +1.9%, code +0.8%, edit
(900) +0.7%, edit (256) +1.3%, prose -0.8% (no copy step: 88 / 103 drafts kept, the baseline's), long +0.1%, doc8k -0.2%, doc32k
0.0%; 13 of 13 texts the baseline's bytes.

q8kxl on the **B70** (rounds 1 / 2, the last commit's planner), tg:

| # | task | baseline | this build | gain | drafts kept / made |
|---|---|---|---|---|---|
| 0 | chat | 54.79 / 55.89 | 55.89 / 55.90 | +1.0% | 56 / 84 |
| 1-3 | whole edit (x 3) | 101.96 / 102.42, 102.43 / 102.41, 102.43 / 102.43 | 105.15 / 105.14, 105.13 / 105.16, 105.14 / 105.18 | +2.7-2.9% | 1,341 / 1,375 |
| 4 | varA | 105.98 / 106.17 | 108.65 / 108.63 | +2.4% | 1,250 / 1,274 |
| 5 | varB | 107.77 / 107.88 | 110.86 / 110.86 | +2.8% | 1,257 / 1,291 |
| 6 | code | 73.94 / 74.65 | 73.25 / 73.24 | **-1.4%** | 138 / 156 |
| 7 | edit (900) | 91.92 / 91.91 | 95.03 / 95.03 | +3.4% | 661 / 691 |
| 8 | edit (256) | 73.57 / 73.55 | 74.60 / 74.56 | +1.4% | 150 / 166 |
| 9 | prose | 59.41 / 60.28 | 60.15 / 60.12 | +0.5% | 84 / 100 |
| 10 | long | 74.02 / 74.33 | 71.99 / 71.97 | **-3.0%** | 178 / 192 |
| 11 | doc8k | 54.83 / 55.32 | 55.33 / 55.30 | +0.4% | 144 / 162 |
| 12 | doc32k | 33.32 / 33.61 | 33.60 / 33.60 | +0.4% | 149 / 166 |

**q8kxl does not pay** - its drafter keeps as many of the edit's tokens as q4kxl's, but its dense products and head are BF16
(float products), so a copy row costs more against its drafter step; it gains 1-3% on the edits and loses on code and the 11K
question on the B70. So copy drafts are **off by default for a file whose output head is BF16** (the UD-Q8_K_XL card;
`echo_default`; `NS_INK2_ECHO=1` turns them on), on for UD-Q4_K_XL. The last commit with the cards' env (`ink/s5.sh`, B70,
`llm generate`): q8kxl logs "no copy drafts by default for this file (its BF16 head ...)", the whole edit 101.52 -> 102.35 and
the 11K question 73.70 -> 73.97 with the baseline's drafts (1,318 / 1,353; 178 / 191) and ids; q4kxl takes them, the whole edit
147.48 (the baseline's 126.75 above; 67 copy steps, 881 of 903 guesses kept, 4 chains the drafter turned down), the baseline's
ids (f1861ff2).

### Which cards

On by default for `inkling-2-mini-q4kxl` (on either card; the engine's default for a file whose head is not BF16), **off by
default for `inkling-2-mini-q8kxl` and `inkling-2-mini-q8kxl-256k`** (their file's BF16 head: they do not pay there). No card
sets anything; `NS_INK2_ECHO=0` / `1` overrides either way. Once deployed, the q4kxl card takes copy drafts without a card change.

### Exactness

- **`nextsycl llm spec-check --rows R`** (the edit prompt, 48 greedy tokens one at a time as the reference, then every offset's
  R-row pass rolled back to its first row, every row's logits compared): q4kxl on the B65 R = 2-16 (every width a copy pass may
  have), on the B70 R = 2, 8, 16; q8kxl on the B65 R = 2, 6, 8, 12, 16 - **0 rows with any difference** at every width (94 to 528
  rows a width; worst max|diff| / max|ref| 0.00e0).
- **Greedy texts**: `llm generate` of the whole edit at fixed 2 / 4 / 8 / 12 / 16-row copy passes and under the planner: the
  baseline's ids on each card (q4kxl B70 f1861ff2, B65 d8ef7fef; q8kxl B65 c30557d5), the build with `NS_INK2_ECHO=0` the same;
  the 60K summary and the 11K question with and without copies the same ids (eb8397ab, d4cb4036). Every server round: every text
  the baseline's bytes (q4kxl B70 13 of 13 in each of rounds 1-7 and 9-10, B65 13 of 13; q8kxl B65 13 of 13 in each of rounds 1-6, B70 13 of 13 in rounds 1-2).
- Inkling has no vision path in this engine (TODO.md): no picture request to check.
- At a temperature a copy guess is kept when the sampler's draw (on the GPU, `smp.device()`) for its row is the guess, one draw a
  committed token, as the drafter's; the t1 rule is unchanged.

### What is left

- **A row's cost**: ~0.24 of a one-row pass on the B70 (0.33 on the B65): each row's 8 of 128 experts in 48 layer applications
  (the union kernels already read a shared expert once). The drafter's 6-row step keeps ~5.8 tokens on the edit for 2.4 one-row
  passes and its pass, so a copy step wins only on long sure runs; 32-row passes (past MAXV: the snapshots and every
  16-column product) were not built.
- The B65's copy steps cost more against its drafter steps than the B70's (its shape's slope 0.33): the planner measures each
  card's own copy steps, but the edits gain less there.
- At a temperature the server draws every request from one stream; a copy step that overshoots `max_tokens` spends more draws
  than a drafter step would (qwen4's note): the next request's text moves, not its distribution.

## Quantization choice

- **UD-Q4_K_XL** (17.6 GB, the fast card): the experts in their native NVFP4 (the checkpoint's own format: no loss),
  the rest Q8_0; Unsloth's KLD 0.0107 against UD-Q8_K_XL, top-1 98.0%. Smaller files (Q4_K_M, IQ4_XS) differ only in
  a few tensors (layers 20-23's gate | up Q5_K, the head Q6_K) for at most 6% fewer bytes and would need K-quant
  kernels: not worth it.
- **UD-Q8_K_XL** (22.9 GB, the reference card): the same NVFP4 experts, BF16 attention / embedding / head / last
  four layers' experts / controllers; through the silo's float products.

| card | vram (measured, the B70, front door's system.busy) | context that fits with 1.5 GiB free |
|---|---|---|
| UD-Q4_K_XL | 18.7 GiB at 32K, 25.7 GiB at 256K (32 KiB a token: 8 full-attention slots) | the model's 256K, plus a 32K session (~27 GiB) |
| UD-Q8_K_XL | 26.1 GiB at 128K | 128K plus a 32K session (~27.6 GiB); 256K alone (~30.1 GiB) just fits |

## Not done

- **The drafter against a reference**: no runnable reference produces its tokens for this model (see round 2); its
  acceptance (90% of code drafts at temperature 1.0) is the check. The checkpoint's drafter state is saved and
  restored with the session's.
- **Vision** (the mmproj ViT): TODO.md.
- **llama.cpp on the GPU**: not built for SYCL here (its NVFP4 support there unchecked); only the CPU numbers above.

## Porting it to another backend (nextcuda and the like)

Everything above the kernels is backend-neutral and can be copied or read as the spec; only the kernels are SYCL.

**Reuse as is (Rust, no SYCL):**
- `crates/gguf` - the NVFP4 type (ggml code 40, blocks of 64 values in 36 bytes: four UE4M3 scales, then 32 bytes
  of E2M1 codes; see "The model" for the nibble order and ggml's halved scales).
- `crates/tok` - `inkling_chat` (the template, the effort's system message, tool calls) and `inkling_channels` (raw
  text to reasoning / content / tool calls); `<|message_user|>` goes in the prompt cache's user-turn markers.
- `glue/serve/src/serve.rs` - the `ink` channel detection (how a reply is split into `reasoning_content`, `content`
  and `tool_calls`).
- `model-cards/llm/inkling-2-mini-q4kxl.yml` / `-q8kxl.yml` - the files (Mainline_Support, pinned revision), the
  drafter key, the measured VRAM.

**Read as the spec:**
- `llm/inkling2/src/engine.rs` - the whole forward pass in order: the loop's slot numbering (0-23, 24-35, 36-47),
  where the stream restarts, the depth mixes, the controllers, the router, the coda and the head. Every kernel call is
  one step, so it is the checklist for a new backend.
- `llm/inkling2/src/engine/dspark.rs` - the drafter: the four kept features, the non-causal draft pass, the Markov
  RNN, the head bias folded at load, and the p_min gate.
- `kernels/llm/inkling2/ink.cpp` - plain float32 kernels for every op (the slow path, but the semantics to match).

**Rewrite for the backend:** the silo (`mv.cpp` repacked NVFP4 / Q8_0 products, `fmv.cpp`, `dec.cpp` fused decode
steps, `attn.cpp` / `pattn.cpp` decode and prompt attention, `draft.cpp`). NVFP4 is the checkpoint's native expert
format. On a GPU with FP4 tensor cores, the expert products can run on them directly; elsewhere, decode the codes in
registers. Read "Where a token's time goes": experts plus dense products are ~2/3 of a token.

**Order that worked here:**
1. Load the Mainline_Support file and check every expansion bit for bit against ggml (`reference/inkling2/deq-ref.cpp`).
2. Run one prompt through float32 kernels and compare each layer's output with llama.cpp
   (`reference/inkling2/ink-dump.cpp` dumps the named tensors; `gguf_np.py` reads them). Expect the long-prompt drift
   described in "Parity". It is the model's sensitivity, so judge by the next token and greedy runs, not by a cosine
   alone.
3. Then the fast products and fused steps, each scored against the float32 path, on **each quant** (Q8_K_XL keeps
   the controllers in BF16).
4. Then the drafter. A verify must keep greedy text identical to plain text.

**Gotchas:** layer 0 pushes no stream (`l > cs`); 48 applications a token means 48 KV / convolution-state slots, not
24; the logits are soft-capped at 30, and the padded vocabulary (201,024) is cut to 200,058; the full layers' q and r
scale with position (the log term); an arena that spills must refuse, not free buffers the queue still reads.

## Lessons

- An arena that spills into owned buffers frees them while the queue still reads them: a GPU page fault on the
  2,410-token prompt (B70 engine reset, 2026-11-22 07:26). The arena now refuses (`ab()` errors), every helper rewinds
  its scratch, and `arena_bytes` is sized from the chunk.
- A block's stream restarts at layers 0, 6, 12, 18 - but layer 0 has no earlier stream to push (`l > cs`, not
  `l != cs`): one wrong push gave layer 12 a cosine of 0.97, found by dumping the states.
- A quant's other types reach other paths: UD-Q8_K_XL stores the loop's controllers in BF16, which the fused
  controller kernels read as float32 (fixed by widening them at load, exact). spec-check and 1-vs-8-row checks cannot
  see that (both sides wrong the same way): score each quant's silo path against its own kernels (`NS_SILO=0`).
