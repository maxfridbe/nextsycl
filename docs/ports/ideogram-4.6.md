## Ideogram-4.6-dev (Ideogram AI): the port

Text to image and reference-picture edits, a 34-layer single-stream DiT of 8.7 B parameters, conditioned on
Qwen3-VL-8B's hidden states, the FLUX.2 VAE. Released 2026-12-01 (Hugging Face createdAt of `ideogram-ai/Ideogram-4.6-dev`).
**License: the Ideogram 4.6 Non-Commercial License** (`commercial: false` on the cards; the text is linked from them:
huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL). The weights are
gated: the account must accept the terms on `ideogram-ai/Ideogram-4.6-dev-Comfy` (auto-approved) before `models pull` can fetch the VAE.

### Files

| Part | File | Size |
|---|---|---|
| DiT (served) | `Abiray/Ideogram-4.6-dev-GGUF` `Ideogram-4.6-dev-Q6_K.gguf` (cosine 0.9998 against bf16) or `-Q4_K_M.gguf` (0.9985) - ungated | 7.97 / 6.18 GB |
| DiT (alternatives, gated) | `ideogram-ai/Ideogram-4.6-dev-Comfy` `diffusion_models/ideogram_4.6_bf16.safetensors`, `ideogram_4.6_int8_convrot.safetensors` | 18.6 / 9.6 GB |
| text encoder | `text_encoders/qwen3vl_8b_int8_convrot.safetensors` of that repository - **byte-identical to Qwen-Image 2.1's** (all 1,258 tensors compared by SHA-256 on 2026-12-11), so the cards name `qwen-image-21-te-int8` and download nothing; `qwen3vl_8b_bf16.safetensors` (17.5 GB) is the parity reference | 9.35 GB |
| VAE | `vae/flux2-vae.safetensors` (the FLUX.2 VAE in the original LDM naming: `decoder.up.N.block.M`, `encoder.quant_conv`; the engine reads this and diffusers' naming) | 336 MB |
| tokenizer | Qwen3-VL's `tokenizer.json` (`qwen-image-21-tokenizer`): its vocabulary and merges are identical to the `qwen25_tokenizer` ComfyUI ships for this model | 11 MB |
| magic prompt LoRA | `loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` (840 MB; ComfyUI's merged form) - not read: the engine reads Ideogram's own `magic_prompt_lora/` folder (`adapter_model.safetensors` fp32 PEFT r 128 / alpha 32, `adapter_config.json`, `lm_head.safetensors` bf16 1.24 GB, `system_prompts.json`, `generation_config.json`; the cards' `magic-*` roles, gated, pinned to revision 3293483f) instead | 0.84 GB |

Cards: `model-cards/image/ideogram-4.6-dev-q6k.yml`, `ideogram-4.6-dev-q4km.yml`; guide `model-cards/guides/ideogram-4.6.md`.

### Architecture (read from ComfyUI's `comfy/ldm/ideogram4/model.py` and `comfy/text_encoders/ideogram4.py`)

- **Latents**: the FLUX.2 VAE's, batch-normalized and packed 2 x 2 (128 channels, one token a 16 x 16 pixel patch, feature
  order `(pi, pj, c)` in the token and `c * 4 + pi * 2 + pj` in ComfyUI's channel layout), then Ideogram46's own
  statistics on top (`ideogram = flux2 * scale + shift`, 128 + 128 constants, `LATENT_SCALE / LATENT_SHIFT` in `image/ideogram/src/lib.rs`).
- **Text**: Qwen3-VL-8B's language model, 13 hidden states (the inputs of layers 1, 4, ... 34 and the last layer's output before the final
  norm), stacked per token as `feature = h * 13 + tap` (53,248), through the template
  `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`.
- **DiT**: dim 4608, 18 heads of 256, 34 blocks, FFN 12,288 (SwiGLU), `llm_cond_norm` (RMS, 53,248) + `llm_cond_proj` for the text,
  `input_proj` (128) for the picture, `ref_latent_proj` (512 = a 2 x 2 group of patches) for references, indicator embeddings added
  (image / reference), time: sinusoid(1e4 t) -> two Linear with SiLU -> `adaln_proj` -> SiLU -> every block's `adaln_modulation`
  (4 x 4608: scale and gate for attention and FFN; tanh gates), sandwich norms (norm1 / norm2 around each branch), qk RMS norms.
  Interleaved 3-axis MRoPE (theta 5e6, sections 24 / 20 / 20): text at (i, i, i), references from the text's end, the picture at
  (0, y, x) + 65,536. With references the text loses its last 3 tokens (the assistant header).
- **Sampling**: Euler over `Ideogram4Scheduler` (a logit-normal schedule: mu 1.25, std 2.25, alpha 0.25, 12 steps; the mean shifts
  with ln(pixels / 512^2)), one DiT pass a step (guidance 1, the model is distilled), the output negated (`x += (s' - s) * (-out)`).

### The engine (`image/ideogram`, kernels `kernels/image/ideogram`)

Rust host code and SYCL kernels written from the model's math; no ComfyUI code is in this repository (ComfyUI is GPL-3.0). The
DiT's matrices are Q6_K / Q4_K / Q5_K / Q8_0 (or ComfyUI's int8 ConvRot) read from the file; `NS_IDEO_EXPAND` (docs/environment.md) expands
them to half on the card once at load (the quantized path stays for the blocks that do not fit); the q | k | v product is kept at 1/16 (the q / k RMS norms
are scale-invariant; their eps is scaled to match) and the SwiGLU output at 1/256 (the w2 product is scaled back), so half cannot overflow in the
blocks, the lesson of the Qwen-Image-Layered port (half q / k / v went NaN there). The picture
and the text rows are one sequence: attention over it all (oneDNN's fused SDPA, head 256), the stream kept in float32 between blocks.

### Parity method and results

The reference is ComfyUI's own classes run on the CPU in float32 (`reference/ideogram46/ref.py`, `ref_vae.py`, `ref_te.py`): they import
ComfyUI from a **pinned clone at run time** - `https://github.com/comfyanonymous/ComfyUI` at commit
`c21722a1c0b596629d055ac5f55490f42859ecdb` - in the `vi-ref` container (`--memory` capped, torch CPU; ComfyUI's Python dependencies in a
separate folder on PYTHONPATH, `torchvision` stubbed for the VAE and text encoder scripts: ComfyUI imports it for unrelated models). The
same GGUF weights are dequantized into it (matrices kept as float16: the values the engine's GEMMs read). `nextsycl image check
DUMPDIR --model ID --stages ...` compares each stage fed the reference's own input (relative L2 error):

| Stage (B70, Q6_K) | Size | Result |
|---|---|---|
| sigmas (12 / 2 steps) | - | exact (0) |
| noise from a seed (MT19937 + Box-Muller as torch.randn) | 32,768 values | 3e-8 |
| rope table | 76k - 293k values | 5e-6 |
| packed rows before the blocks (text, references, picture) | 3 cases | 2.9e-4 |
| block 0 / block 1 / block 16 | 3 cases | 3.1e-4 / 3.1e-4 / 4.4e-4 - 5.9e-4 |
| one block alone, fed the reference's stream (block 1; block 33) | 256 + 1,024 + refs | 7e-5 - 8e-5; 2.4e-4 - 2.6e-4 |
| whole forward (velocity), 16 x 16 latents, 40 text rows, no references | 1 step | 1.7e-3 (8.5e-3 on a first draw with another noise) |
| whole forward, 32 x 32 latents, 60 text rows, one 16 x 16 reference | 2 steps | 6.6e-4, 1.0e-3 |
| whole forward, 8 x 8 latents, 24 text rows, references 8 x 8 and 6 x 10 | 2 steps | 2.8e-3, 3.2e-3 (first run) / 3.4e-3, 3.7e-3 |
| latents after the Euler steps | 1 - 2 steps | 1.1e-2 (1 step, cancellation: the noise and the prediction nearly cancel at sigma 1 -> 0), 1.7e-3, 7.5e-3 |
| VAE decode (ComfyUI's `AutoencoderKL`, flux2-vae.safetensors), 16 x 16 latents -> 256 x 256 | - | 5.9e-4 |
| VAE encode (the DiT's normalization), 256 x 256 picture | - | 1.0e-3 |
| text encoder: tokens | a 47-token prompt | identical |
| text encoder taps vs the **bf16** file in float32 (the engine runs the int8 file) | 47 x 53,248 | 1.8e-2 overall (cos 0.99984): tap 1 1.1e-2, tap 19 8.8e-3, last tap 8.9e-2 on the massive-activation outlier tokens - int8 weight noise, not the code path |

The single-step velocity target was 5e-3: met by every case but one random draw (8.5e-3, repeated with another noise at 1.7e-3). The
error is the half-precision activations of 34 blocks adding up: one block alone is 7e-5 - 3e-4, and the stream is float32 between blocks.
A half overflow was looked for and not seen: q | k | v and the SwiGLU output are scaled as above, the residual stream is float32, and the
parity runs and the 1,024 x 1,024 pictures (and the 2,048 x 2,048 bench) came out finite; the bench does not check values, so a NaN at 2,048 would
show only in a picture (not made).

The visual check, the user-style prompts on the B70 (Q6_K, 1,024 x 1,024, seed 1 and 3):
a screen-printed travel poster with "NIGHT MARKET" and "open every evening" set exactly as asked, and the edit "change the orange lanterns to
green and the title to NIGHT MARKET TAIPEI; keep everything else the same" on that poster as the reference: the lanterns turn green, the title
changes, the scene is otherwise the same.

### Speed: the estimate, then the measurement

Estimate (written before the first run). A 1,024 x 1,024 picture is 4,096 tokens, plus 100 text tokens = 4,196 rows. The DiT has 8.66 B
parameters in the blocks (254.7 M a block): matrices cost 2 x 8.66e9 x 4,196 = 72.7 TFLOP a pass; attention 4 x rows^2 x 4,608 x 34 = 11 TFLOP.
CFG 1 means one pass a step, 12 steps: 1.0 PFLOP. B70: bf16 XMX peak about 185 TFLOPS, GEMMs reach 60 - 70 % (115 - 130 TFLOPS: 0.6 s),
attention less (about 40 %: 0.15 s), elementwise and norms about 15 % more: **about 0.85 s a step, 10 - 11 s a picture**; the B65 (160 CU at 2,400 MHz
against 256 at 2,800: 0.54 of the B70's peak) about 1.6 s a step. int8 products (ComfyUI's int8 file) would halve the GEMM share.

Measured (`image check --stages bench`, random conditioning of 100 text tokens, Q6_K expanded to half: all 34 blocks, 16.6 GiB of DiT):

| | B70 | B65 |
|---|---|---|
| 1,024 x 1,024 (4,196 rows): DiT a step | 0.84 s | 1.28 s |
| 1,344 x 768 (4,132 rows) | 0.84 s | 1.27 s |
| 2,048 x 2,048 (16,484 rows) | 4.61 s (attention 44 %) | 7.17 s |
| VAE decode 1,024 / 2,048 | 0.39 / 1.79 s | 0.52 / 2.36 s |
| product rates q k v / out / w1 w3 / w2 at 1,024 | 134 / 133 / 155-160 / 153 TFLOPS | 93 TFLOPS on w1 w3 |
| whole request, 12 steps, 1,024 x 1,024 (encoder beside the DiT on the card: 21 of 34 blocks expanded) | 13.2 s (0.94 s a step) | - |
| an edit with one 1,024 x 1,024 reference | 16.4 s (1.18 s a step) | - |

The estimate was right to 1 %: 0.84 s against 0.85 s. Where the time goes at 1,024 (B70): the four matrix products 65 % (132 TFLOPS: 71 % of the
peak), attention 16 % (about 80 TFLOPS), norms and gates 10 %, the SwiGLU 4.5 %, rope and the half conversions 5 %. VRAM: 16.6 GiB of weights (all
blocks as half) + 8.7 GiB of text encoder + the work (about 1 GiB at 1,024) + the VAE's (2.5 GB at 1 MP); host RAM: the process 4 GB, the model
files are read once and the page cache gives the rest back. On a 32 GiB card with the encoder beside the DiT, `auto` leaves some blocks quantized
(the 13 s request above: 21 as half); a 2,048 x 2,048 request is refused by the room check (the VAE's work is 10 GB at 4 MP) unless
`NS_IDEO_EXPAND=0` keeps the blocks small.

### Gotchas

- The VAE file in ComfyUI's repository has the original LDM naming (diffusers' name -> LDM: `up_blocks.i` is `up.{3-i}`, `resnets` `block`,
  `conv_shortcut` `nin_shortcut`, `mid_block.attentions.0.to_q` `mid.attn_1.q`, `quant_conv` / `post_quant_conv` live under `encoder.` / `decoder.`).
- Reference latents pad with the circular mode (comfy's `pad_to_patch_size`), not replicate.
- ComfyUI's `_forward` negates the output; the Euler step in the engine is `x -= (s' - s) * out`.
- ComfyUI's Ideogram4 text encoder taps are *inputs* of layers 1, 4, ... 34 and the output of layer 36 before the final norm.
- ref.py: the first noise draw of a parity run must come from a generator seeded with the seed alone, as the engine's `noise(seed)` does.

### Not done

- **The magic prompt for edits** (one call, `image_to_image`: the reference pictures shown to the vision tower with the LoRA on it too, `{"instruction_caption": ...}`): needs
  Qwen3-VL's vision tower in the text encoder (not loaded: the int8 file's vision part is not used by this engine) with the visual LoRA keys. An explicit
  `magic-prompt 1` on an edit is an error; the default leaves edits as they are.
- `Ideogram46Snapback` (the edit workflow's post-processing that blends unchanged regions back from the reference): not ported.
- The text encoder is the int8 file only (the bf16 file is used for the reference).

### Magic prompt (2026-12-11)

Text-to-image only. Official behaviour (`Qwen3VlLoraMagicPrompt` in Ideogram's repository; the diffusers pipeline does not rewrite, the command line does, by default):
call 1 (system `text_to_image_brief`, user `Aspect ratio: A\nPrompt: TEXT`) gives `{aspect_ratio, prompt}`; call 2 (system `text_to_image_caption`, user with the brief)
gives the caption JSON, post-processed (fences stripped, `aspect_ratio` and every `bbox` dropped, element keys put in Ideogram's order, minified, no ASCII escaping).
Sampling from `generation_config.json` (temperature 0.7, top-k 20, top-p 0.8), seeded by the request's seed; greedy for parity. The system prompts are read from the card's file at run time
(never quoted in this repository; an architecture test checks that).

Engine: `crates/qwen3vl` `Writer` gains LoRA side paths (`lora.rs`: A matrices of a layer's parts stacked into one `[parts r, k]` matrix, B block-diagonal with alpha / r folded in, applied as
`linear` then `linear_acc` - no new kernel; 1.93 GiB f32 on the card for the language tower) and a separate bf16 head, top-k, and a per-step logits trace for checks.
Loaded for a rewrite and dropped after; the engine's load reserves its room (adapter + head + key / value cache of 1,400 + max_new rows + 256 MB) so the DiT keeps fewer blocks half
when the encoder shares its card. Rewrites are cached (directive 1: seed | aspect | cap | prompt, 16 entries). Request option `magic-prompt` (1|0, default 1; `NS_IDEO_MAGIC_PROMPT`),
`magic-tokens` (default 2048, Ideogram's 4096; a cut-off answer is an error); the rewritten caption is the answer's `revised_prompt` (OpenAI's own field; so nothing custom on /v1), also in the PNG's settings and the history.

Parity (B65, `nextsycl image check DIR --stages magic`, against `reference/ideogram46/ref_magic.py`: transformers Qwen3-VL on the bf16 text encoder + Ideogram's hook LoRA + the folder's head, CPU, greedy, 48 tokens):

| call | prompt tokens | greedy tokens | logits (relative L2, per step) |
|---|---|---|---|
| brief | 287 vs 287, identical | 48 of 48 agree | first 9.9e-2, median 3.6e-2, worst 9.9e-2 |
| caption | 323 vs 323, identical | 48 of 48 agree | first 7.4e-2, median 2.8e-2, worst 1.1e-1; cosine at worst 0.994 |

The logit error is the int8 ConvRot text encoder against the bf16 one (the same size as Qwen-Image's TE check), not the LoRA path: the tokens do not move. Speed: 25-27 tg tok/s in the check, 16-23 tg tok/s
in full requests on a B65 (the cache grows); a whole text-to-image request with the rewrite 62 s (page, B65: brief 364 + caption 467 tokens) against 21 s without.

Page (`image serve --here`, my build, B65, headless Chromium at 1280 and 390 px): the engine's `options` appear as a select (`magic-prompt`: default / 1 / 0) and a text field; the revised prompt is a folded block under the picture
(`details.revised`, also in the zoom). Edit with one picture worked (26 s). Screenshots were kept outside the repository. Finding: the options sat inside the folded Sampling section; they are now an open row under it.

**Plain-poster prompts**: with `magic-prompt 0` a short prompt like "a minimalist travel poster ... headline LAKE ALDER" (seed 11, 1024 x 1024) comes out as a poster *picture* on a grey checkerboard (no alpha: the pixels are painted);
the same seed with the rewrite gives a full-frame poster. Garden-path and still-life prompts without the rewrite are normal photographs. The pipeline has no flag for it (no background / alpha / style input; `Snapback` only runs
on edits with a reference of the output's size). So it is the model's behaviour on short plain prompts that name a printed object, avoided by the JSON caption (the magic prompt's job), not a port bug; DiT, VAE and encoder parity
above are stage-wise against ComfyUI. Not run: a whole-pipeline CPU reference of the poster (a 34-block 8B pass x 12 steps).

### VRAM (B65, 1,024 x 1,024, `NS_IDEO_EXPAND=0`, the card's free memory sampled every 2 s, so a short peak can be missed)

| card | a picture | with the magic prompt |
|---|---|---|
| Q6_K | 17.8 GiB | 20.7 GiB |
| Q4_K_M | 15.6 GiB | 18.9 GiB |

With the default `auto` expansion the engine fills spare room (Q6_K 18.7 / 22.9 GiB): the cards' `vram_gib` are the first set rounded up (21 and 19). Q4_K_M, once (seed 5, "three pears and a blue jug"): a clean photograph,
same composition quality as Q6_K's; no visible banding or lettering damage.

### Optimisation round (B65, 2026-12-11; the B70 was busy with the front door's work)

- Fused `ns_image_ig_rms_gate_add_norm` (the attention branch's norm, gated residual and the FFN input norm in one pass; same half rounding): DiT forward at 1,024 x 1,024 on the B65 1.281 s -> 1.280 s. No gain: the elementwise parts are bandwidth-bound on the float32 stream either way, so the kernel is kept only as a launch saver. Parity re-run after it: velocity 4.8e-3 on the B65 (d-text; 1.7e-3 on the B70 before the fusion - not re-run there).
- ComfyUI's int8 ConvRot DiT (`ideogram_4.6_int8_convrot.safetensors`, 9.6 GB, sha256 verified) loads through the engine's int8 path: 8.5 GiB on the card, **0.859 s a step on the B65 (1.49x the Q6_K's 1.280 s)**, int8 products 128-172 TFLOPS against 78-93. Quality NOT checked (no parity run, no picture): no card added.
- Not done: a silo directory (the fused kernel lives in the engine's own ig.cpp), B70 numbers for the fused and int8 builds.
