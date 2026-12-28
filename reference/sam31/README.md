# SAM 3.1 interactive frame segmentation

[Native Rust engine](../../video/sam31/src/lib.rs) · [SYCL kernels](../../kernels/video/sam31/sam31.cpp) · [CPU fixture](check.py)

The standalone CLI reads the official multiplex checkpoint directly. It takes an image and one or more foreground or background clicks in original pixel coordinates. It writes a binary mask at the original size. The Rust API keeps the interactive feature pyramid on the device so callers can issue independent prompts on one frame. It does not propagate masks across frames or accept text. The [registered job](../../video/sam31/src/job.rs) accepts inline PNG data only. No new RPC method or web page is added.

## Provenance

- [Meta SAM 3.1 source at 8a0d491a](https://github.com/facebookresearch/sam3/tree/8a0d491a3db545df8ef4a72893a01dbb5de8a33d). Architecture from `sam3/model_builder.py`, `sam3/model/{vitdet,necks,video_tracking_multiplex}.py` and `sam3/sam/{prompt_encoder,mask_decoder,transformer,common}.py`. The SYCL and Rust code is independently implemented. The CPU check imports Meta's prompt encoder, transformer and mask decoder, and reconstructs the ViT and neck in float32 with PyTorch operations.
- [facebook/sam3.1](https://huggingface.co/facebook/sam3.1/tree/daa63191845a41281374e725f4c9e51c7a824460), `sam3.1_multiplex.pt` SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`. Meta Platforms, Inc. and affiliates. [SAM License](https://github.com/facebookresearch/sam3/blob/8a0d491a3db545df8ef4a72893a01dbb5de8a33d/LICENSE). Obtain authorized access separately. Keep weights and reference sources outside the patch.

## Registered segment job

Build NextSYCL normally and use the [gated card](../../model-cards/video/sam3.1-interactive.yml) with an approved Hugging Face account. Run on an available GPU. A job takes a base64 PNG in `png` (up to 24 MiB encoded, 4096 pixels per side) and 1 to 256 points in `points`. Each point is `[x, y, foreground]` in original pixels, measured from the top left. Use JSON booleans. The result contains `width`, `height` and a base64 grayscale PNG in `mask_png`. This job does not read or write caller-specified server paths.

With the synthetic input from the CPU check below and Pillow installed, run from the checkout root in a normal shell with the full video library.

```bash
dist/nextsycl video engines
dist/nextsycl models pull sam3.1-interactive --verify
python3 reference/sam31/job.py "$SAM31_REFERENCE/input.ppm" > "$SAM31_REFERENCE/job.json"
dist/nextsycl video job segment --model sam3.1-interactive --gpu 0 --here --json "@$SAM31_REFERENCE/job.json" > "$SAM31_REFERENCE/result.json"
jq -er .mask_png "$SAM31_REFERENCE/result.json" | base64 -d > "$SAM31_REFERENCE/selected.png"
```

## Reproduce from the checkout root

Use a oneAPI shell with icpx and oneMKL. The minimal library below is for isolated checks only. The regular kernel build discovers the new source under video automatically.

```bash
D="$PWD/.local/sam31"
mkdir -p "$D/empty" "$D/gpu"
export NS_LIB_DIST="$D/empty" NEXTSYCL_LIB="$D/libnextsycl-video.so"
icpx -O2 -fsycl -fPIC -shared -qmkl=sequential -Ikernels/ns kernels/ns/ns.cpp kernels/video/sam31/sam31.cpp -o "$NEXTSYCL_LIB"
cargo build --locked --release -p nextsycl-video-sam31
export SAM31_CHECKPOINT="$D/weights/sam3.1_multiplex.pt" SAM31_REFERENCE="$D/cpu"
```

The reference needs a checkout of Meta's pinned source at `$D/ref` and a CPU-capable PyTorch with NumPy and einops. Only the reference uses Python.

```bash
python3 reference/sam31/check.py "$D/ref" "$SAM31_CHECKPOINT" "$SAM31_REFERENCE"
```

Run the following on an available GPU with the environment above. Keep the minimal test library isolated from the installed program.

```bash
cargo test --locked --release -p nextsycl-video-sam31 --lib interactive_parity -- --ignored --nocapture
target/release/nextsycl-video-sam31 "$SAM31_CHECKPOINT" "$D/cpu/input.ppm" "$D/gpu/mask.png" 480,500,+
target/release/nextsycl-video-sam31 "$SAM31_CHECKPOINT" "$D/cpu/input.ppm" "$D/gpu/rectangle.png" 855,180,+ 480,500,-
```

The CLI stretches RGB to 1008 square with triangle filtering. One click selects the highest ranked of the three multimask candidates. Multiple clicks use the single-mask token. The CLI suppresses absent objects and bilinearly resamples raw 288-square logits directly to output size before thresholding at zero. The test checks the pre-resize candidates. It does not establish parity for arbitrary image resizing, stability fallback or prior-mask refinement.

## December 28, 2026 · B70, FP32

Initial standalone run. One synthetic frame with a circle and a rectangle. Relative L2 was 7.13e-6 for the 32-block trunk, 3.62e-6 for all four circle masks and 1.09e-6 for all four rectangle masks with a negative click on the circle. Zero sign differences across 663,552 mask logits. The test allows relative L2 below 1e-4 and up to four sign differences per prompt. The second prompt reused the encoded frame. A separate single-click release CLI run with dumps enabled took 3.108 seconds including startup, checkpoint reads and output. No throughput comparison was made.
