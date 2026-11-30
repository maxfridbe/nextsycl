## Jeveration (linlinlinlinsdada): the port

Text to image in ONE forward pass, 512 x 512 only, Apache-2.0 (`linlinlinlinsdada/Jeveration` @ 48c66dce; code
github.com/Carol-lyh/Jeveration @ cf74be36). Engine `image/jeveration` (arch `jeveration`), kernels
`kernels/image/jeveration` (`jv.cpp`, C names `ns_image_jv_*`), card `jeveration`, reference
`reference/jeveration/ref.py`. The design is nextcuda's (`image/jeveration`, commit 9c9ee85); the kernels are SYCL.

### Pipeline

```text
random state (128 positions: mask or a random code, plus noise) -> 128 decision rows (z_in + z_pos + t_mlp(t) + h_mlp(0), bf16)
[chat template + prompt][decision rows] -> Qwen3.5-4B (Q8_0 GGUF) + rank-256 LoRAs, one pass; the decision rows
  attend each other both ways in the full-attention layers -> their final normed states
-> image head: 8 adaLN-Zero blocks of 2048 (16 heads, f32, tanh GELU) -> code_head(out(u)) + code_wide(u) -> logits [128, 8192]
-> 128 codes drawn jointly from the softmax -> TA-TiTok codebook rows -> text-aware decoder (ViT-L, 24 layers, 1230 rows)
   reading CLIP ViT-L/14-336's text states of the prompt -> RGB 512 x 512
```

### Files

| Role | File | Size |
|---|---|---|
| backbone | `ggml-org/Qwen3.5-4B-GGUF` @ 8d43d974 `Qwen3.5-4B-Q8_0.gguf` | 4.5 GB |
| generator | `jeveration.pt` (LoRAs, decision inputs, head), pickle read by offset (`crates/gguf` `pthst`) | 4.0 GB |
| decoder | `decoder512.pt` | 1.2 GB |
| codebook | `turkeyju/tokenizer_tatitok_bl128_vq` @ 7650d466 `model.safetensors` | 1.6 GB |
| clip, clip-merges | `timm/vit_large_patch14_clip_336.openai` @ 81e38efc | 1.7 GB, 0.5 MB |

### Design notes (what differs from the CUDA engine)

- **Self-contained backbone**: the image kind may not depend on llm crates, so `backbone.rs` runs Qwen3.5 (full
  attention + DeltaNet layers) on the shared `nsd_*` products plus `jv.cpp`'s own kernels (masked attention with
  GQA at D = 256, the DeltaNet conv/scan, unpatch + 3x3 conv). Q8_0 matrices through `linear_q` with bf16
  activations (half's range overflows in Qwen's gated MLP); the LoRAs stay float32 (1.9 GB).
- **GGUF head order**: the GGUF tiles the DeltaNet value heads where transformers groups them; the LoRA B rows / A
  columns for qkv's v part, z and out_proj are reordered with `tile_heads`.
- **Check tool**: `nextsycl image check DUMP --model jeveration --stages tokens,rows,backbone,head,clip,decoder,full,bench`
  feeds each stage the reference's own input (no compounding), also reports our-backbone logits, writes
  `ours_decoder.png` / `ours_full.png`, and `bench` times 5 warm pictures per stage.
- **Reference** (CPU, podman `--memory 16g`): the authors' package run as is, backbone in bf16 (the pipeline picks float32
  on a GPU: 17 GB), heads and decoder float32; needs `open_clip_torch==3.3.0` (4.x changed the text tower's layout) and a CPU torchvision.
- Sampling uses the engine's own RNG, so a seed gives a different (equally valid) picture than torch's; parity is
  stage by stage, from the reference's random state and codes.

### Parity (B70, prompt "A lone pine tree on a small island in a calm lake at dawn, soft mist, oil painting.", seed 7)

| Stage | Result |
|---|---|
| Qwen tokens / CLIP tokens | identical (38 ids / 77) |
| decision rows | rel 4.6e-5 |
| backbone after layer 1 / 4 / 16 / 32 | rel 3.6e-3 / 3.8e-3 / 7.1e-3 / 1.0e-2 (cos >= 0.99995) |
| backbone out (normed) | rel 1.6e-2, cos 0.99987 |
| head logits, reference hidden in | rel 2.2e-5; top code 128/128 |
| head logits, our backbone | rel 6.2e-3; top code 122/128 |
| CLIP text states | rel 1.7e-6 |
| decoder (pre-clamp), `decoder: f32` | rel 4.4e-5; picture PSNR 72 dB, max byte difference 1 |
| decoder (pre-clamp), `decoder: bf16` (the default since 2026-11-30, B65) | rel 7.5e-4; picture PSNR 59.2 dB, max byte difference 5 |

The backbone's drift is bf16 activations over Q8_0 weights against the reference's bf16 weights: layer 1 already shows
3.6e-3 (the quantization), it then grows slowly. The full pipeline draws the same scene as the reference (tree on an
island, mist, reflection), not the same pixels.

CLIP's tokenizer bug found on the way: the vocabulary lists bytes_to_unicode's table in insertion order (printable bytes
first), not byte order - single-letter words got the wrong id.

### Timing

`image check --stages full,prompts,bench`: `bench` is the mean of 5 warm pictures; `full` the first picture after load;
`prompts` the first pictures of four prompts of other lengths (21 - 55 ids). Before: main (6b4e771); after: warm-up at
load, the decoder's blocks in bfloat16 (the default, `decoder: bf16`), the host's draws on 8 threads.

| Seconds | B65 before | B65 after | B70 before | B70 after |
|---|---|---|---|---|
| prep (state, rows, ids) | 0.007 | 0.004 | 0.007 | 0.004 |
| backbone (166 rows) | 0.134 | 0.134 | 0.087 | 0.086 |
| head + draw | 0.022 | 0.020 | 0.016 | 0.014 |
| CLIP text | 0.007 | 0.007 | 0.006 | 0.006 |
| decoder | 0.090 | 0.034 | 0.056 | 0.024 |
| **warm picture** | **0.261** | **0.198** | **0.171** | **0.134** |
| first picture after load (`full`: backbone / head / decoder) | 1.64 (0.22 / 0.79 / 0.59) | 0.25 (0.19 / 0.02 / 0.03) | 0.45 (0.21 / 0.08 / 0.13) | 0.19 (0.145 / 0.014 / 0.024) |
| first picture of a new prompt length (`prompts`) | | 0.198 - 0.206 | | 0.130 - 0.141 |
| load (warm file cache) | 13.7 | 2.8 - 6.3, + 1.2 s of warm-up | 2.0 - 12 | 2.5, + 1.1 s of warm-up |

With `decoder: f32` the warm picture is 0.255 s on the B65 (decoder 0.090), 0.166 s on the B70 (0.056). nextcuda's
reference on an RTX 5070: 0.15 - 0.2 s. The decoder's 0.75 TFLOP: float32 0.056 s on the B70 (13 TFLOPS, ~58 % of its
~23 TFLOPS float32 peak: compute-bound), bfloat16 0.024 s (the norms, GELU and the float32 residual adds are part of it).

- **Warm-up**: one picture of a fixed prompt at load builds the head's and the decoder's oneDNN primitives (their shapes
  never change) and the backbone's for that row count. A prompt of another length still builds the backbone's
  primitives for its row count (oneDNN keys them by M), but that costs little: the first pictures of four new lengths
  took 0.198 - 0.206 s on the B65 against 0.198 warm; only the first after load pays more in its backbone (0.19 s).
- **The decoder in bfloat16**: its 24 ViT-L blocks (1,230 rows) did 0.75 TFLOP a picture in float32, compute-bound;
  their products and attention now run in bfloat16 on XMX, the residual stream and the norms stay float32. Its weights on
  the card 1.2 -> 0.6 GB. Against the reference's decoder (the `decoder` stage, the reference's codes and text states in):
  rel 4.2e-5 -> 7.5e-4, picture PSNR 72.5 -> 59.2 dB, the largest byte difference 1 -> 5 on the B65 (B70: 9.7e-4,
  57.8 dB, 6; looked at: the same picture).
- **Host**: the decision rows' z_in (128 x 64 x 2560) and the 128 rows' draws (1M exponentials) on 8 threads, the draws'
  uniforms taken in row order first, so the codes are the same.
- **Peak VRAM** (`/run/gpustat.json` sampled every 0.2 s through load, warm-up and the pictures): 9.26 GiB on the B65
  (9.87 GiB with `decoder: f32`); 9.48 GiB on the B70. The card's `vram_gib` 12 -> 10.5.
- The engine is not bit-reproducible run to run: two runs of main's `full` (same seed) differ at 31.2 dB, two of this
  work's at 31.7 dB, main against this work 30.9 - 32.2 dB (the 128 codes are drawn together, so one code that flips with
  the GPU's summation order changes the picture's details). The pictures (looked at) are the same scene each time.
- Parity after the changes (B65): every stage as before (the table above) except the decoder (bfloat16, above).

### Left for the optimizer

- The backbone's error (1.6e-2 out) is the Q8_0 GGUF's quantisation against the reference's bfloat16 weights (layer 1
  already shows 3.6e-3): tightening it needs the bfloat16 weights (Qwen3.5-4B's safetensors, 9.3 GB with the vision
  tower, as `ref-backbone` on hardac1) loaded instead of the GGUF - about 4 GiB more on the card and a second loader; not
  done.
- The backbone is now 2/3 of the picture (0.134 s on the B65): its LoRAs are float32 (1.9 GB, two float32 products a
  projection) and its Q8_0 matrices are expanded to bfloat16 slice by slice each pass; bfloat16 LoRAs or a resident
  bfloat16 copy of the backbone (+4 GiB) are the next steps.
- Image-to-image and the dense heads of the checkpoint are not ported (text to image only).
