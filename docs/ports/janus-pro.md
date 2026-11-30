# Janus-Pro-7B on nextsycl

DeepSeek's unified multimodal model, ported for its text-to-image path (the picture-understanding path - SigLIP and
its aligner - is not ported), plus its language model as a plain chat model. Ported from the same model in nextcuda
(`image/janus`); nothing of nextcuda's code is shared, the files and the maths are.

| | |
|---|---|
| Cards | `janus-pro-7b-image` (image, arch `janus-pro`, 384 x 384 only), `janus-pro-7b-q4km` (llm, arch `llama`, plain chat) |
| Engines | `image/janus` (the picture), `llm/llama` (the chat model; llama.cpp's `llama` architecture, reusable for its kin) |
| Kernels | `kernels/llm/llama/` (rope, cache store, attention, SwiGLU); the picture engine's only own kernel code is none: it runs on the shared diffusion kernels (nsd) and Z-Image's group norm / softmax / upsample / half <-> float |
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
| Generation head (float32) | 1.000000 | 1.0e-6 | |
| Aligner rows (float32) | 1.000000 | 9.6e-7 | |
| VQ decoder, random codes, every stage | 1.000000 - 0.999999 | 2.9e-4 - 1.6e-3 | half against float32; PSNR 61.8 dB, 22 of 442,368 bytes differ by more than 2 |
| VQ decoder, the engine's own 576 codes | 1.000000 | 4.7e-4 | PSNR 64.3 dB, none of 442,368 bytes differ by more than 2 |

Sampling is the release's (a draw at temperature 1 from the guided logits), so pictures differ by seed; the same seed
gives the same picture. The four sample pictures (looked at: a fox in snow, a watercolour lighthouse, a neon street with a
cyclist, strawberries in a bowl) are whole, sharp and on the prompt.

Chat: `llm generate` greedy "What is the capital of France? Answer in one sentence." -> "The capital of France is Paris."
Prompt cache through `llm serve`: a 102-token conversation, then the same plus a turn: 102 tokens reused from the cache,
19 fed; the first conversation again: 100 reused, 2 fed (the 64-token minimum checkpoint rule applies).

## Timings (B65, GPU 1, nothing else on it)

One 384 x 384 picture, cfg 5, 576 tokens, the two rows of each step in one pass:

| Stage | seconds |
|---|---|
| Load (LM expanded to half, head, aligner table, VQ) | 4.2 - 6 (cold file cache), 1.2 - 2.2 warm |
| Prefill, both prompts (25 tokens each) | 0.09 - 0.11 |
| 575 LM steps (two rows each) | 49.6 - 49.9 (86 ms a step) |
| Head and draw, 576 times (two rows, a copy back each) | 0.35 |
| VQ decode | 0.34 |
| **Total** | **50.4 - 50.8** |

Memory in use on the card while drawing: 12.95 GiB (11.3 GiB of half LM weights, the table 0.27 GiB, the head 0.34 GiB,
the VQ decoder 85 MB, two 602-token caches 0.6 GiB, the work memory).

Chat engine (`llm/llama`, 3.7 GiB of weights): tg 60 tok/s; pp 80 tok/s for a 56-token prompt (a prompt pass pays for
expanding all 210 matrices once, 0.7 s, whatever its length up to the 512-row chunk).

## What is left for the optimizer

1. **The 575 LM steps are 98 % of the picture.** 86 ms a step reads 11.3 GiB of half weights twice over (two rows,
   oneDNN) and runs `nsd.attention_causal_rows` (naive, flagged in nsd). The floor for half weights on a B65 is about
   20 ms; the quantized 3.7 GiB read through a Q4_K / Q6_K product at two rows would be about 7 ms - but that is `mmvq`, which
   lives in the llm library. The image library would need its own quantized two-row product (a silo) to use it. The
   expected gain is 4 - 8x on the picture.
2. The attention at two rows: a fused flash-decode over the cache (the cache is only 600 positions: the kernel's launch
   overhead is probably most of its cost).
3. Graph / batched submission of a step (30 layers x 14 launches) - nothing is captured today.
4. `llm/llama`: the prompt pass expands each matrix per pass (0.7 s fixed); a resident half copy (11 GiB) or the
   silo's packed products would take a short prompt to ~0.1 s. The decode attention is the same naive one.
5. Picture sizes other than 384 x 384 are refused by the card (the model was trained on 24 x 24); the engine itself takes
   square multiples of 16 from 256 to 512.
