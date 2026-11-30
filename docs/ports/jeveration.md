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
| decoder (pre-clamp) | rel 4.4e-5; picture PSNR 72 dB, max byte difference 1 |

The backbone's drift is bf16 activations over Q8_0 weights against the reference's bf16 weights: layer 1 already shows
3.6e-3 (the quantization), it then grows slowly. The full pipeline draws the same scene as the reference (tree on an
island, mist, reflection), not the same pixels.

CLIP's tokenizer bug found on the way: the vocabulary lists bytes_to_unicode's table in insertion order (printable bytes
first), not byte order - single-letter words got the wrong id.

### Timing (B70, GPU 0, warm, `bench`, mean of 5)

| Stage | Seconds |
|---|---|
| prep (state, rows, ids) | 0.008 |
| backbone (166 rows) | 0.086 |
| head + draw | 0.016 |
| CLIP text | 0.006 |
| decoder | 0.056 |
| **picture** | **0.172** |

nextcuda's reference on an RTX 5070: 0.15 - 0.2 s. Load 12 s. The first picture after load is slower (warm-up: 0.25 s
backbone, 0.57 s head, 0.49 s decoder in `full`). Weights on the card: ~9.5 GiB (backbone 3.5 + LoRAs 1.9, head 1.9,
decoder 1.2, CLIP 0.34) plus a 768 MiB backbone arena; peak VRAM not yet measured with a tool.

### Left for the optimizer

- Peak VRAM measurement (the card says 12 GiB, an estimate); a B65 timing (all numbers above are the B70).
- The backbone's error is the largest stage (1.6e-2 out): f32 LoRA through bf16 products could be tightened, or the
  decision rows' K/V cached; the head's first call is slow (warm-up of oneDNN primitives).
- The decoder (0.056 s) and backbone (0.086 s) are each already near the budget; the whole picture is 0.17 s.
- Image-to-image and the dense heads of the checkpoint are not ported (text to image only).
