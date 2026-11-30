# Janus-Pro-7B on nextsycl

DeepSeek's unified multimodal model, ported for its text-to-image path (the picture-understanding path - SigLIP and
its aligner - is not ported), plus its language model as a plain chat model. Ported from the same model in nextcuda
(`image/janus`); nothing of nextcuda's code is shared, the files and the maths are.

| | |
|---|---|
| Cards | `janus-pro-7b-image` (image, arch `janus-pro`, 384 x 384 only), `janus-pro-7b-q4km` (llm, arch `llama`, plain chat) |
| Engines | `image/janus` (the picture), `llm/llama` (the chat model; llama.cpp's `llama` architecture, reusable for its kin) |
| Kernels | `kernels/llm/llama/` (rope, cache store, attention, SwiGLU) and its silo `kernels/llm/llama/silo/`; the picture engine's own kernels are its silo `kernels/image/janus/silo/` (the language model's pass), the rest the shared diffusion kernels (nsd) and Z-Image's group norm / softmax / upsample / half <-> float |
| Licence | the weights: DeepSeek Model License (commercial use permitted, use restrictions in its attachment A); the code: MIT. mradermacher's GGUF is a quantization of the LM part |
| Files | `Janus-Pro-7B-LM.Q4_K_M.gguf` (mradermacher, 4,223,359,744 bytes, sha256 `7f6f14b2...e637a`), `pytorch_model-00001-of-00002.bin` (deepseek-ai, 9,988,183,802 bytes, sha256 `4c90acff...97ec`): both equal nextcuda's card |

## Pipeline

```text
prompt -> "<BOS><|User|>: PROMPT\n\n<|Assistant|>:<begin_of_image>"                  (25 tokens for the example)
conditional and unconditional rows (the unconditional: tokens 1..last-1 replaced by the pad id 100015)
  prefill both through the LM, then 576 times:
    h  = last hidden state of each row (after the LM's final RMS norm)
    l  = gen_head: linear 4096 -> 4096, GELU, linear 4096 -> 16384       (float32)
    p  = softmax((l_uncond + cfg (l_cond - l_uncond)) / temperature), cfg 5, temperature 1; one draw
    next input of both rows = gen_aligner(gen_embed[code])                (a precomputed table [16384][4096], float32)
24 x 24 codes -> VQ-16: codebook rows (L2-normalised, 8 wide) -> post_quant_conv -> decoder (taming, half) -> 384 x 384 RGB
```

The language model is DeepSeek-LLM 7B in llama.cpp's `llama` layout: 30 layers of 4096, 32 heads of 128 (no grouped
keys), SwiGLU of 11,008, RoPE base 10,000 in the NORM form (adjacent pairs).

### Two implementations of one language model

CONTRIBUTING.md rule 4: an image engine depends on the image contract, an llm engine on the llm contract, so the picture
engine cannot call `llm/llama`. And the two kinds' kernel libraries differ (no nsd in the llm library, no mmvq in the
image library). So:

- `image/janus/src/lm.rs`: the picture's language model on nsd (oneDNN): every matrix expanded to half at load (11.3 GiB;
  the picture needs two rows a step against every weight), fused q|k|v and gate|up, token-major half cache, float32
  residual stream. The GGUF's q / k rows are put in nsd's split-half rotary order at load (whole-row permutation of the
  stored quantized bytes: head row `2j` -> `j`, `2j + 1` -> `64 + j`), so the weights are the file's exactly.
- `llm/llama`: the chat engine on the llm library's kernels: the weights stay in their GGUF blocks (3.7 GiB), a decode
  pass (up to 8 rows) goes through the Q8_1 products (`ns_mmvq`), a prompt pass expands each matrix to half for the half GEMM
  (`ns_gemm_f16`); own kernels for the NORM rotary, the cache store, attention (any head count: the shared
  `ns_nh_attn` needs the query heads a multiple of 8 per key head) and SwiGLU. Chat format `nextsycl_tok::janus_chat`
  (rule 1: `<|User|>` is in `USER_TURNS`, `<|Assistant|>` in `ASSISTANT_TURNS`; checkpoints `save` / `restore` /
  `read_checkpoint` with the magic `NSLLAMA1`, the cache fingerprint `llama f16-kv nsllama-1`). The DeepSeek-LLM
  pre-tokenizer (`deepseek-llm`) was added to `nextsycl-tok`.

### The silos (the speed)

Both engines have a silo of the same code (`kernels/image/janus/silo`, `kernels/llm/llama/silo`: the llama one is a copy
with the C names changed plus `dequant_f16`; rule 4 keeps them apart). When the silo is built (and every matrix is Q4_K
or Q6_K) the engines use it; without it (`NS_SILO=0`) they run as described above.

- **Weights**: the GGUF's blocks, regrouped at load so every load is aligned: Q4_K as `qs [nb][128]` then 5 words a block
  (d | dmin, and the 6-bit scales / mins unpacked to bytes), Q6_K as its four fields in four arrays (its 210-byte blocks
  are only 2-byte aligned). The picture engine fuses q | k (| v when v is Q4_K too: 16 of 30 layers) and gate | up.
  3.5 GiB on the card.
- **Products** (`mmvq`): the qwen35 silo's dp4a scheme (8 lanes a 256-block, the activations in its split Q8_1 layout
  with the 16-value sums precomputed), Q6_K's lane plan new; 2 rows a sub-group (4 for the Q4_K matrices with fewer
  outputs than inputs), so each lane's activations serve several rows. The residual adds are folded into the o and down
  products (`acc`).
- **Around them**: the RMS norm and the Q8_1 quantization in one launch (qwen35's `rms_q8`), SwiGLU + quantization in
  one, the NORM rotary and the half cache store in one, and a flash-decode attention: a sub-group a (row, head, 32 keys),
  4 keys at a time (a lane holds 16 of the 128 dimensions), 4 sub-groups a work-group, the chunks merged by a second
  launch. A pass takes at most 8 rows; the picture's prompts go through in launches of 8 rows, layer by layer.
- **The chat engine's prompt pass**: each matrix expanded straight from the repacked blocks to half (`dequant_f16`, no
  float32 copy, no wait after each product), then the same `ns_gemm_f16`.
- No graphs: with NS_PROFILE=gpu the kernels' device time is the step's wall time (8.77 s of kernels for 8.49 s of
  steps on the B65): launches are not the cost.

## Parity (B65, 2026-11-30)

References: llama.cpp (`llama-ns-dump`, CPU) for the language model over the same GGUF; a float32 torch CPU
reference written from the model's own definition (`reference/janus-pro/ref.py`, podman `--memory 16g`) for the head,
the aligner and the VQ decoder, on the release's checkpoint shard. Each stage fed the reference's own input.
Prompt: "A close-up photo of a red fox sitting in the snow, soft morning light".

| Stage | cosine | relative L2 | note |
|---|---|---|---|
| Tokenizer, the 25 template ids | - | - | identical to llama.cpp's; the unconditional prompt is the same length |
| LM layers 0-29 (image engine, half weights) | 0.99980 - 0.99998 | 0.7 - 2.1 % | against llama.cpp's Q4_K x Q8 integer products: the difference is its activation quantisation, not ours |
| LM final hidden state (result_norm) | 0.99812 | 6.1 % | the norm's weights amplify a few channels |
| LM -> generation head, top-1 code | 0.99996 | 1.8 % | the same code as the reference |
| `llm/llama` layers 0-29 | 0.99980 - 0.99998 | 0.7 - 2.1 % | the same numbers as the image engine's LM; next token `<end_of_image>` (100593) = llama.cpp's, logit 12.419 = 12.419 |
| `llm/llama` decode vs prompt | 0.99997 | 1.1 % | the last token alone after the rest, against the whole prompt at once |
| LM layers 0-29, silo (image engine, 25 rows in launches of 8) | 0.99981 - 0.99998 | 0.7 - 2.1 % | Q4_K / Q6_K x Q8_1 products like llama.cpp's; layer 0 1.5 %, 29 2.1 % |
| LM final hidden state, silo | 0.99815 | 6.1 % | |
| LM -> generation head, silo, top-1 code | 0.99996 | 1.8 % | the same code as the reference (2466) |
| `llm/llama` layers 0-29, silo (prompt pass: blocks to half) | 0.99980 - 0.99998 | 0.7 - 2.1 % | the same numbers as before (the half GEMM's operands are the same values); next token = llama.cpp's |
| `llm/llama` decode vs prompt, silo | 0.99997 | 0.96 % | |
| `llm/llama` 54-token prompt pass vs a token at a time, silo | 0.99994 | | the same top-5 (spec-check --prompt-decode) |
| Generation head (float32) | 1.000000 | 1.0e-6 | |
| Aligner rows (float32) | 1.000000 | 9.6e-7 | |
| VQ decoder, random codes, every stage | 1.000000 - 0.999999 | 2.9e-4 - 1.6e-3 | half against float32; PSNR 61.8 dB, 22 of 442,368 bytes differ by more than 2 |
| VQ decoder, the engine's own 576 codes | 1.000000 | 4.7e-4 | PSNR 64.3 dB, none of 442,368 bytes differ by more than 2 |

Sampling is the release's (a draw at temperature 1 from the guided logits), so pictures differ by seed; the same seed
gives the same picture. The four sample pictures (looked at: a fox in snow, a watercolour lighthouse, a neon street with a
cyclist, strawberries in a bowl) are whole, sharp and on the prompt. With the silo the same seed gives another picture
than the half path (the first token whose draw lands elsewhere changes every later one - the products' activations are
now Q8_1, as llama.cpp's), so a before / after PSNR of a seed says nothing; the four pictures drawn again with the silo
(seed 1) are as whole, sharp and on the prompt as before (looked at, on both cards). A seed's picture is the same run
to run on one card (two runs on the B65: identical bytes), not from card to card (the B65's and the B70's differ, as
main's did).

Chat: `llm generate` greedy "What is the capital of France? Answer in one sentence." -> "The capital of France is Paris."
(the same with the silo). Prompt cache through `llm serve`: a 102-token conversation, then the same plus a turn: 102
tokens reused from the cache, 19 fed; the first conversation again: 100 reused, 2 fed (the 64-token minimum checkpoint
rule applies) - the same counts with the silo.

`llm spec-check --rows 4` (verify rows against one-token passes) flips top-1 in 22 of 30 rows both before and after the
silo: the engine takes one verify row (`max_verify` 1), so its multi-row decode is not what that check exercises; not
looked into further.

## Timings

One 384 x 384 picture, cfg 5, 576 tokens, the two rows of each step in one pass; `image check --stages full`, seed 1,
the card idle. Before: main (6b4e771, the half path); after: the silo.

| Stage, seconds | B65 before | B65 after | B70 before | B70 after |
|---|---|---|---|---|
| Load (warm file cache) | 4.9 - 5.7 | 1.7 - 2.8 | - | 1.7 (the LM) |
| Prefill, both prompts (25 tokens each) | 0.10 | 0.21 - 0.29 | 0.08 | 0.14 - 0.21 |
| 575 LM steps (two rows each) | 49.75 (86.5 ms a step) | 7.85 (13.7 ms) | 44.55 (77.5 ms) | 5.72 (9.95 ms) |
| Head and draw, 576 times | 0.34 | 0.35 | 0.33 | 0.32 - 0.33 |
| VQ decode | 0.34 | 0.34 | 0.30 | 0.30 - 0.31 |
| **Total** | **50.55** | **8.78 - 8.87** | **45.29** | **6.53 - 6.59** |
| Card memory in use (the engine's count) | 12.77 GiB | 5.01 GiB | 12.77 GiB | 5.01 GiB |

The B65 path there, step by step (575 steps, the picture's LM steps): the silo on the file's layout, one row a sub-group
13.92 s; blocks repacked 12.60; 2 / 4 rows a sub-group 8.49; attention 4 chunks a work-group 8.23; 32-key chunks 7.85.
The prefill is slower than the half path's (seven launches of 8 rows against one oneDNN pass of 50) but 0.2 s.

Where a B65 step goes (NS_PROFILE=gpu, device time of the 575 steps + prefill, 8.2 s):

| Kernel | ms | calls | us each | weights | GB/s |
|---|---|---|---|---|---|
| Q4_K products, more outputs than inputs (q|k(|v), gate|up) | 4178 | 35,160 | 118.8 | 2.24 GB a step | 308 |
| Q4_K products, the rest (o, 16 down) | 1458 | 26,956 | 54.1 | 0.69 GB a step | 271 |
| Q6_K products (14 v, 14 down) | 1535 | 16,408 | 93.6 | 0.71 GB a step | 266 |
| attention partials + merge | 502 + 91 | 17,460 x 2 | 28.8 + 5.2 | the caches, 2 x 600 x 8 KB x 2 a layer at the end | |
| RMS norm + quantize | 205 | 35,160 | 5.8 | | |
| rotary + cache store | 182 | 17,580 | 10.4 | | |
| SwiGLU + quantize, quantize | 74 + 55 | | 4.2, 3.1 | | |

The products read the 3.64 GB of weights a step at ~290 GB/s on the B65. That card's products are ALU-bound (its 160
units; the qwen35 silo's Q4_K one-row product is 252 GB/s there against 478 on the B70, docs/ports/deepseek41.md), and
the head's float32 oneDNN products reach ~520 GB/s on it, so the bandwidth is not the limit there.

The B70 (NS_PROFILE=gpu, 5.79 s of kernels): Q4_K wide 2892 ms (82.8 us a call, 445 GB/s), Q4_K the rest 1077 ms
(40.2 us, 368 GB/s), Q6_K 939 ms (57.6 us, 435 GB/s); all the products 3.64 GB a step in 8.5 ms, 427 GB/s - 70 % of the
card's 608 GB/s. Attention 465 + 79 ms (26.6 + 4.6 us; the caches' 0.31 GB a step at the mean position, ~380 GB/s), norms
164, SwiGLU 60, quantize 44, rotary + store 67. nextcuda's Janus on an RTX 5070: ~8 s a picture.

Chat engine (`llm/llama`), `llm generate`, greedy, 256 tokens:

| | B65 before | B65 after | B70 before | B70 after |
|---|---|---|---|---|
| tg, 53-token prompt | 54.6 | 83.5 | 77.9 | 99.6 |
| tg, after an 845-token prompt | 33.8 | 80.3 | 43.2 | 92.4 |
| pp, 53 tokens | 75.8 | 230 - 295 | 74 | 422 - 444 |
| pp, 845 tokens | 338 | 550 | 410 | 1013 |

(tok/s; pp includes the pass's fixed cost - before, the 0.7 s of expanding every matrix to float32 then half.) Weights
on the card 3.71 -> 3.78 GiB (the repacked Q4_K blocks carry their scales unpacked).

## What is left for the optimizer

1. On the B65 the products are ALU-bound at ~290 GB/s: the dp4a path's per-lane arithmetic (unpack, scales, the
   per-column float sums) is the limit there; an XMX path for two rows (DPAS at M = 8, 6 rows idle) is the next step for
   that card, a silo variant matching it (`units_max: 200`).
2. The generation head is float32 (335 MB a step, 0.35 s a picture); half weights would halve it at a 1e-3 cost in the
   logits.
3. The prefill goes through the decode launches 8 rows at a time (0.2 s); a GEMM path like the chat engine's would take
   it under 0.1 s.
4. `llm/llama`'s prompt attention is still the engine's naive kernel; a long prompt's pass is dominated by the GEMMs
   now (pp 550 at 845 tokens on the B65).
5. Picture sizes other than 384 x 384 are refused by the card (the model was trained on 24 x 24); the engine itself takes
   square multiples of 16 from 256 to 512.
