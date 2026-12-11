# Qwen-Image-Layered (`qwen-image-layered`)

Qwen's Qwen-Image-Layered (Apache-2.0, 2025-12-17, <https://huggingface.co/Qwen/Qwen-Image-Layered>, paper arXiv 2512.15603):
one RGBA picture goes in, N RGBA layers come out (background, objects, text), each a transparent PNG that recomposites to the
input. The pipeline is diffusers' `QwenImageLayeredPipeline`.

- Cards: `qwen-image-layered-q8`, `qwen-image-layered-q4km` (model-cards/image/). Crate `image/qwenimagelayered`, kernels
  `kernels/image/qwenimagelayered/` (`qil.cpp` the engine's own, `vl.cpp` the captioner's). API: `image.layers`
  (docs/api/image-layers.md), CLI `nextsycl image layers`, page `wfe/layers` (served at `/` and `/open/<id>/` of an image server
  whose engine decomposes).
- The weights are the unsloth GGUF (Q8_0 or Q4_K_M) for the transformer, the original repo's bf16 VAE, Qwen2.5-VL text encoder
  and processor files.

## What the model is

| part | |
|---|---|
| transformer | 60 dual-stream MMDiT blocks, 24 heads x 128 (dim 3072), FFN 12288 (gelu tanh), per-stream modulation, per-head RMS q/k norm, joint attention over [text, image]; `txt_norm` (RMS 3584) + `txt_in`; `img_in` 64 -> 3072; AdaLayerNormContinuous (scale first, then shift) + `proj_out` 3072 -> 64 |
| time | sinusoid 256 (cos, then sin), two linears, plus `addition_t_embedding[is_rgb = 0]` (`use_additional_t_cond`); `silu(temb)` feeds every modulation linear |
| rope | Layer3D, theta 10000, axes 16/56/56: noise frame f at frame position f, the picture's frame at -1; height and width centred (positions -(h - h/2) .. h/2 - 1); text positions start at max(h/2, w/2, layers + 1) on all three axes |
| latents | (layers + 1, 16, h, w) noise frames, packed 2 x 2 to 64 channels (channel c * 4 + dy * 2 + dx); the picture's latent (VAE mean, normalised) is a further frame; the prediction is read from the first layers + 1 frames; **frame 0 is the model's read-back of the picture and is dropped** |
| schedule | `linspace(1, 0, steps + 1)[:-1]`, dynamic shift `mu = sqrt(picture tokens / 256)` (2.5 at 640), Euler; true guidance 4 with the negative prompt `" "`, optional per-token norm rescale |
| VAE | Wan 2.1 style, 4 input channels (RGBA), z 16, 8x; one frame, so every 3x3x3 conv is its last time slice |
| text | Qwen2.5-VL 7B language tower (28 layers), the pipeline's template, first 34 rows dropped, at most 512 |
| caption | with no prompt the same Qwen2.5-VL (vision tower + decoder) writes one, greedy, at most 512 tokens |

## The engine

- **bf16 compute, f32 residual streams**, weights as stored (BF16 and Q8_0 / Q4_K / Q5_K / Q6_K through the shared
  `linear` / `linear_q`; no tuning of any shared kernel), or - `NS_QIL_INT8`, which the Q8_0 card sets to `all` - the block
  matrices in **int8 ConvRot** (rotated by the 256 x 256 Hadamard matrix along their inputs and quantized per row at load, the
  activations per row on the fly by the shared `int8_linear`: the card's int8 rate). Modulation is the same for every row and
  both guidance passes: computed once per step on the card and read back.
- **Joint attention on the engine's silo** (`kernels/image/qwenimagelayered/silo`, `dist/silo/libnextsycl-qwenimagelayered.so`)
  from 8,192 tokens (every request): the shared form's SageAttention arithmetic and kernel (ARK's int8 one), with its own
  streaming passes around the kernel over the float32 q | k | v. Without the silo (or `NS_QIL_SILO_SAGE=0`) the shared
  kernels' attention.
- **q | k | v are float32 between the projection and the attention**, v's weights 1/64 and the output projection's 64x (exact in
  bf16): see Gotchas.
- **Text encoder streamed**: the DiT (21.0 GiB of the Q8_0 file) stays on the card; the 14 GiB bf16 text tower is read layer by
  layer from the page cache for all prompts at once (about 4-30 s a request, cached per prompt: the last 8 prompts' hidden
  states, the prompt-cache rule). **Auto-caption** needs the whole model beside the transformer, which does not fit: it parks the
  transformer's last blocks in host memory (as many as the captioner needs: 18 of 60, 5.8 GiB, with int8), loads the Qwen2.5-VL
  decoder + vision tower, writes the caption, frees them and copies the blocks back (0.9 s out, 0.5 s back; a repeat of the same
  picture, bucket and language comes from a 16-entry cache in 0 s). See "Caption".
- Engine returns the **layers only, bottom first** (the background is item 0); the API, docs, spec and the page agree and an
  architecture test keeps it so.

## Parity

Reference: diffusers' own modules (`reference/qwenimagelayered/ref.py`, in a memory-capped CPU container), with the same GGUF
(Q8_0 kept as int8 + scale and expanded to f32 one layer at a time), float32 activations; 256 px, 2 layers, 2 steps, the
reference's noise fed to the engine. Numbers are relative L2 error on the B70.

| stage | error |
|---|---|
| sigmas | 0 |
| text encoder, prompt embeds / negative embeds | 8.9e-3 / 1.7e-2 |
| VAE encode (RGBA picture -> latents) | 4.3e-4 |
| VAE decode (reference latents -> RGBA) | 2.5e-3 (final layers from the reference's latents: 3.0e-2 after two steps' amplification) |
| block 0 text stream / image stream (Q8, first pass) | 5e-3 / 0.24 (see below) |
| DiT prediction, step 0 / step 1 | 2.7e-2 / 6.7e-2 |
| latents after step 0 / step 1 | 2.7e-2 / 1.0e-1 |
| auto-caption: processor pixels / vision tokens / first logits / greedy tokens | 1.2e-7 / 8.4e-4 - 2.9e-3 / 1.1e-2 (same argmax) / 64 of 64 agree on both test pictures |
| DiT prediction step 0, int8 all + the silo's Sage (ARK's kernel; forced at this size), 2026-12-11 | 4.12e-2 (the shared bf16 Sage 4.90e-2; half attention, as this size runs, 2.58e-2) |

Two runs of the same code differ by 0.9-1.2e-2 at step 0 (non-deterministic kernels' last bits, amplified by the same
sensitivity): changes are judged against that, not against zero (Speed, the 2026-12-11 round).

The DiT error is **not a bug but this model's sensitivity**, and it is why the target "5e-3 per step" is not reachable in
bf16. The evidence:

- Block 0, image stream, attention output: 0.63 off, uniformly over every row. The queries, keys and rotations match the
  reference (rotated q 1.7e-3, k 2.2e-3), the kernel matches `scaled_dot_product_attention` on the engine's own q, k, v to
  1.9e-3, and the engine's q, k, v fed with the reference's img q and k give 5.9e-4. What differs is only the 2e-3 of
  rounding in q and k.
- The logits of this model reach 4.5e4 (rows span 7e3): the softmax is an argmax and a bf16 rounding of q and k alone (one
  line of numpy on the reference's own q, k: round to bf16, same attention) moves the output by the same 0.63.
- Keeping q, k, v in float32 up to the attention (the kernel rounds to half once) took the step-0 prediction from 3.9e-2 to
  2.7e-2. The rest is bf16 elsewhere (modulation, norms, MLP).
- The images are right: a 50-step 640 run (below) separates a made-up scene into background, sun and cloud, hills, house and
  text, and the layers recomposite to it.

## Gotchas

- **Half overflow**: the shared attention converts q, k, v to half (65504). The later blocks' values reach 1e5 (the text
  stream's residual reaches 3e10): v overflowed from block 38 of the second step on and the whole answer was NaN (step 1 was
  fine). v's weights and bias are scaled 1/64 and the output projection 64 (exact in bf16; a Q8_0 matrix that is scaled is
  expanded to bf16). q and k are normalised before the half conversion, so they do not need it. `QIL_NAN_FROM=N` reports the
  first op to go non-finite.
- **SageAttention** (int8 q, k) is on for S >= 8192 in the shared kernel (the 640 x 4 layers case is 9636): with this model's
  logits it is not the cause of the parity error (it matches), but it is the reason the longer sequences are fast.
- The file stores some of a block's q / k / v in Q8_0 and some in BF16 (and the txt `add_*` ones differently again): a fused
  matrix whose parts differ is expanded to bf16 as a whole; mixed types in Q4_K_M likewise (Q4_K / Q5_K / Q6_K on the MLPs
  stay quantized, `linear_q` codes 12 / 13 / 14).
- Q8_0 weights come out of the Rust `Gguf` as [out, in] (reversed from ggml).
- q and k rows are permuted at load for the shared kernel's (i, 64 + i) rotation pairing (the model rotates adjacent pairs).
- `calculate_dimensions` rounds to 32; this engine floors the working size to 16 (the patch grid): a 3:2 picture at 640 is
  768 x 512.
- The picture is resized with Lanczos like the pipeline; **a picture with transparency is not premultiplied** before the
  resize (PIL's is): an edge of semi-transparent pixels can differ slightly. Not exercised by the parity runs.

## Speed

Per step the transformer runs twice (positive and negative prompt, true guidance 4), 50 steps by default. Tokens per pass
T = (layers + 2) x (resolution / 16)^2 (layers + 1 noise frames and the picture's) plus about 33 text tokens.

**Estimate (written before measuring).** Linear FLOPs: 2 x 113 M params of the image stream x 60 blocks = 13.6 GFLOP per
token per pass. Attention: 4 S^2 x 3072 x 60. The B70's dense bf16 XMX peak is about 185 TFLOPS; at 65 % of it for the big GEMMs
and 50 % for attention:

| | tokens | linear TFLOP | attention TFLOP | s / pass | s / step | 50 steps |
|---|---|---|---|---|---|---|
| 640, 4 layers | 9,600 | 131 | 68 | 1.8 | 3.7 | 3.0 min |
| 640, 8 layers | 16,000 | 218 | 190 | 3.9 | 7.7 | 6.4 min |
| 1024, 4 layers | 24,576 | 334 | 447 | 7.6 | 15.2 | 12.7 min |
| 1024, 8 layers | 40,960 | 557 | 1,239 | 18.0 | 36.1 | 30.0 min |

Memory: the weights as stored 21.0 GiB (Q8_0) plus activations (q|k|v in f32 is 3 x 4 B per channel and token: 1.4 GB at 24k
tokens, 2.3 GB at 41k; the f32 residuals 0.5 and 0.7 GB; the FFN hidden 1 GB) and the pool the kernels keep.

**Measured at the port, before the speed round** (`qilcheck bench`, random tokens through the real denoiser, the dumped prompts' hidden states, seconds per step
for both passes; whole-run VRAM from the card after the run; host RAM peak resident 0.65 GB):

| size, layers | tokens | estimate s/step | B70 s/step | B65 s/step | B70 / B65 card used (GiB) | 50 steps B70 / B65 |
|---|---|---|---|---|---|---|
| 640, 4 | 9,600 | 3.7 | 5.2 | 7.9 | 25.7 / 25.7 | 4.3 / 6.6 min |
| 640, 8 | 16,000 | 7.7 | 9.2 | 14.2 | 26.1 / 26.3 | 7.7 / 11.8 min |
| 1024, 4 | 24,576 | 15.2 | 16.2 | 26.2 | 26.6 / 26.8 | 13.5 / 21.8 min |
| 1024, 8 | 40,960 | 36.1 | 33.6 | 52.0 | 27.7 / 27.9 | 28.0 / 43.3 min |

The estimate is the B70's; the B65 (about 2/3 of its compute) runs 1.5-1.6 times slower. Whole 50-step 640 x 640, 4-layer run
measured end to end on the B70 (Q8, caption given): 291.6 s (5.8 s a step including the VAE, text encoding and the transfer).

Where the time goes at 640 x 4 layers on the B70 (`QIL_PROF=1`, before the f32 q|k|v change; two passes, 5.0 s):
attention 1.64 s (33 %), MLP 1.78 s (mlp1 0.98, mlp2 0.80; 35 %), qkv 0.55 s, output projection 0.18 s, layer norms 0.40 s,
gelu 0.20 s, residual adds 0.14 s, rope 0.11 s. The GEMMs run at about 104 TFLOPS (56 % of peak, inside the estimate's 65 %);
attention at about 83 TFLOPS with the int8 SageAttention form (an int8 q, k path whose peak is twice bf16's). The elementwise
groups are 19 % of a step at this size and shrink to a few percent at 1024 (attention grows with S^2): that is the whole gap
at 640 x 4 (estimate 3.7 s, measured 5.2 s), and the larger cases are within a few percent of the estimate (attention
dominated, 1024 x 8 layers is faster than estimated because the int8 kernel beats the 50 % assumed).

### Speed round (2026-12-11): int8 products, the attention's silo, guidance batching measured, caption parking

**Estimate (written before measuring).** At 640 x 4 layers on the B70 the block products were 2.5 s of a 5.0 s step (QIL_PROF
above): on the int8 rate (twice bf16's) they would take ~1.25 s, the activations' rotation and quantization added. The
attention's passes around the Sage kernel (k's mean one column a work-item, three element-wise launches, a half result
converted) were taken as ~40 % of its 13.7 ms a call, as at P-H3-Image: ~0.65 s a step. Estimate: 5.2 -> ~3.3 s a step,
and more at 1024 for the products, less for the attention (its kernel grows as S^2, the passes as S).

**What was done** (each measured alone, kept only if it won):

1. **int8 ConvRot block matrices** (`NS_QIL_INT8`, the Q8_0 card: `all`). Each block matrix (both streams' q|k|v, output,
   MLP; `txt` for the text stream's) is expanded to float32 on the card from its stored parts (Q8_0 / bf16; the q and k rows
   permuted as stored bytes), rotated along its inputs by the 256 x 256 Hadamard matrix (a product on the card) and
   quantized per row; v's 1/64 and the output's 64 go into the row scales (exact). The products are the shared
   `int8_linear` (activations rotated and quantized per row on the fly): block 0's image products at 9,600 rows take
   19.3 ms against 37.2 ms as stored (`qilcheck gemm`), 1.93x. The transformer is 19.5 GiB on the card instead of 24.2.

   Which matrices (B70, 640 x 4, `qilcheck bench`, the shared attention; DiT prediction at 256 px / 2 layers, step 0):

   | NS_QIL_INT8 | s/step | step 0 against the bf16 run | step 0 against the reference |
   |---|---|---|---|
   | 0 (as stored) | 5.19 | (the same run again: 9.4e-3) | 2.58e-2 |
   | mlp | 4.35 | 1.75e-2 | 2.81e-2 |
   | mlp,txt | 4.25 | 1.88e-2 | 2.90e-2 |
   | out,mlp | 4.33 | 1.96e-2 | 3.12e-2 |
   | out,mlp,txt | 4.21 | 2.32e-2 | 3.68e-2 |
   | all | 3.95 | 1.91e-2 | 2.76e-2 |

   Every choice moves the prediction by about twice what two runs of the same bf16 code differ by (this model's sensitivity:
   the non-deterministic kernels' last bits, amplified - see Parity); none is measurably closer to the reference than
   another, so the fastest, `all`, is the card's setting. At 640 x 4 against the bf16 run with the same attention: 1.90e-2
   (run to run 1.10e-2). The Q4_K_M card stays as stored (`NS_QIL_INT8` 0: its K-quants are smaller than int8).

2. **The joint attention on a silo** (`kernels/image/qwenimagelayered/silo`, `NS_QIL_SILO_SAGE`). The shared form's Sage
   arithmetic (q and k - k's mean to int8 per head and 64 rows, v in half) with MiniMax-H3-Image's silo passes copied and
   changed to read the engine's float32 q | k | v (k's column sums in parallel slices with atomics; q, k, v in one launch of
   32-byte loads) and its sycl-tla kernel copied (`silo/tla`, the scale folded into the exponent, bfloat16 written by the
   kernel; `NS_QIL_SAGE_TLA=0`: ARK's kernel and a result pass). From 8,192 tokens, like the shared form, so every size
   computes what it did. At 640 x 4 an attention takes 8.0 ms (preparation 1.3, kernel 6.7 at ~169 TFLOPS) against 13.7.

   Parity (the shared form's Sage forced at 256 px with NSD_SAGE_MIN_S=0, and at 640 x 4 one step): the shared form against
   itself run to run 1.21e-2 / 1.10e-2; the silo with its kernel 1.41e-2 / 1.22e-2, with ARK's 1.26e-2 / 1.21e-2; all three
   4.7-4.9e-2 from the reference at 256 px (Sage itself costs that against the half attention there, 2.6e-2 - why the
   shared form starts it at 8,192). Speed at 640 x 4 (3 steps, the last): bf16 5.20 -> 4.65 with ARK's kernel; int8 3.96
   -> 3.43 (ARK's) -> **3.34** (the silo's own).

   A first run of this comparison went wrong: the dist the runs used had no `libnextsycl-flash.so`, so the shared form and
   the silo with ARK's kernel both fell back to oneDNN's half attention, and the silo's own kernel (the only Sage in that
   comparison) looked 3.7e-2 off. The runner now copies the library and every log line shows the attention it loaded.

3. **Batching the two guidance passes** (one product of 2 n rows for the image stream; the text streams and attentions stay
   apart). Measured (`qilcheck gemm`, block 0's four image products, median of 5): as stored at 640 x 4 37.17 ms for two
   passes against 37.03 batched (-0.4 %); int8 19.30 against 19.34 (+0.2 %) at 640 x 4 and 86.78 against 89.07 (+2.6 %)
   at 1024 x 8. The products are compute-bound at these row counts: nothing to gain, not done.

4. **The caption's transformer reload** replaced by parking the last blocks in host memory (see Caption): 0.9 s out and 0.5 s
   back, where the reload took 7.7 s with the file in the page cache and 39 s without.

**Measured after** (`qilcheck bench`, seconds a step for both passes, the second of two steps - the first carries the
primitives' warm-up; before = as stored and the shared attention, after = the defaults: int8 all and the silo; card memory
after the run; 2026-12-11, both cards in the same hour, each pair back to back):

| size, layers | tokens | B70 before | B70 after | | B65 before | B65 after | | card used before / after (GiB) |
|---|---|---|---|---|---|---|---|---|
| 640, 4 | 9,600 | 5.21 | **3.33** | 1.56x | 7.89 | **4.97** | 1.59x | 25.7 / 20.3 |
| 640, 8 | 16,000 | 9.24 | **6.19** | 1.49x | 14.20 | **9.45** | 1.50x | 26.1 / 20.4 |
| 1024, 4 | 24,576 | 16.09 | **11.44** | 1.41x | 26.08 | **18.72** | 1.39x | 26.6 / 20.5 |
| 1024, 8 | 40,960 | 33.69 | **25.50** | 1.32x | 52.06 | **39.38** | 1.32x | 27.7 / 20.7 |

50 steps after: B70 2.8 / 5.2 / 9.5 / 21.3 min, B65 4.1 / 7.9 / 15.6 / 32.8 min (the four rows; the steps only). The gain
shrinks with the size because the attention's kernel (unchanged arithmetic, S^2) takes a larger share; the card memory is
the same on both cards.

Whole run, 640 x 640, 4 layers, 50 steps, the made-up scene with its caption given, B70 (qilcheck gen, the text encoder and
VAE included): before 291.7 s, after **172.6 s** (1.69x; 197.8 s in a second run while other work held the box). The layers
(`reference/qwenimagelayered/cmp_layers.py`, RGBA PSNR against the before run): background 37.9 dB, sun + cloud + hills 35.1, hills 35.4, house +
text 33.5, the composites 41.6 dB apart and both 35 dB from the picture; the same split into the same four layers (looked
at). Two bf16 runs (this one and the port's of 2026-12-11 morning) are 39.5-42.7 dB apart, composites 45.3 dB.

**Left** (not done here): fusing the elementwise groups (layer norms, gelu, gate-adds, rope: ~0.8 s of a 3.3 s step at
640 x 4) into the products' epilogues or each other in the silo; q and k quantized straight out of the rope (skipping their
float32 write and read: most of the attention's 1.3 ms preparation); the text stream's products at a few dozen rows are
bound by reading their weights; the captioner's own load (7-36 s from the page cache, the 2 TB drive when cold) - a
captioner kept resident would need the transformer smaller than this card allows.

**Older notes (before this round).**
- *Fusing gate-add + layer-norm and gelu into the GEMM epilogue* (about 10 % at 640 x 4): silo work not done.

## Caption

With no prompt (`caption` empty or blank) the engine writes one the way `get_image_caption` does: the pipeline's English
(or, with `use_en_prompt` false, Chinese) annotator prompt with the picture, the whole Qwen2.5-VL (a float32 vision tower,
14.1 GB of bf16 decoder) greedy until `<|im_end|>`, at most 512 tokens, special tokens dropped, text stripped; `captioned`
is true in the answer. The transformer cannot stay resident beside the captioner on a 32 GB card (int8 transformer 19.5 GiB,
captioner ~16 GiB with its pass, 1.5 GiB kept free), so the request **parks the transformer's last blocks in host memory**,
one block at a time until the card has the captioner's room (`Dit::park`), runs the captioner, frees it and copies the blocks
back (`Dit::unpark`); if a block cannot come back the transformer is loaded again from its file, and a request finding blocks
still parked brings them back first. `NS_QIL_CAPTION_PARK=0` is the old way: the whole transformer freed and loaded again
from its file after the caption.

Measured on the B70 (int8 transformer, the made-up scene, 91 tokens; 2026-12-11): parked 18 blocks (5.8 GiB) in 0.9 s, back
in 0.5 s; freed and reloaded instead: 0.1 s and 7.7 s with the GGUF in the page cache, 39.1 s when it was not (a 21 GB file
on the 2 TB drive, read again each caption - which also pushes the text encoder's files out of the cache). The captioner's
own load is the same either way and depends on the page cache alone: 7.0-36 s in these runs (the box shared with other
work), vision 0.7 s, prompt 0.4 s, 35 tokens/s. Host memory: the parked blocks only, for the caption's length. Earlier
(before parking, B65): transformer back 9-10 s. Captions the engine wrote, verbatim:

- the made-up scene (640 x 640): "A bright, sunny day with a clear blue sky. A single white cloud floats near the top left,
  while a bright yellow sun shines in the upper right corner. Below, a red house with a brown triangular roof sits nestled
  between two green hills. The word "HELLO" is written in white text at the bottom right of the image. The scene is simple and
  cheerful, with a gradient of blue in the sky transitioning from light to dark."

Not covered: the Chinese prompt (the path exists and has not run), the torchvision image processor the real pipeline defaults
to (the reference used the PIL one), a caption longer than the 64 tokens the reference run compared.

## Run it

```
nextsycl image layers picture.png --layers 4 --steps 50 --out layers/        # caption written by the model
nextsycl image layers picture.png --caption "a red house on a hill" ...      # or given
```

`qilcheck MODEL_DIR REF_DIR GPU te|vae|dit|bench|gen|caption`: the per-stage checks against `reference/qwenimagelayered/ref.py`
dumps (`QIL_*` in docs/environment.md). A whole run, `gen`: `QIL_PIC=scene.png QIL_CAPTION_FILE=cap.txt QIL_STEPS=50`.

Result of a 50-step, 4-layer, 640 x 640 run on the B70 of a made-up scene (blue gradient sky, sun, cloud, two hills, a red house
and the word HELLO): 292 s, layers background first: the sky; the sun and the cloud; the hills; the house and the text.

Q4_K_M (B70, same scene, auto-caption, 25 steps): 174 s including the caption (91 tokens, 32 tok/s) and the 27 s transformer
reload; the final latents are finite (rms 0.363, as the Q8 run's 0.362). The engine as merged (main, 2026-12-11) refused the card's file at load (`norm_out.linear.weight: F32 weights are not read
yet`, then the timestep embedder's Q8_0 matrices as vectors), though an earlier build ran it as above: both types are read
now. Measured since (B70, 640 x 4 layers, `qilcheck bench`): 5.15 s a step as stored, 4.53 with the
attention's silo, the card 18.9 GiB used (the card's `vram_gib`); its matrices stay as stored (`NS_QIL_INT8` 0: int8 would
be larger than its K-quants). Q4_K_M parity against the reference was not run (only the Q8_0 file was compared).

The page was driven end to end against a build copy's own `image serve` (headless Chromium, B65, 10 steps): auto-caption, 4
layers, hide a layer, slider, decompose a layer again (breadcrumb), no console errors, no horizontal scroll at 1280 px.
