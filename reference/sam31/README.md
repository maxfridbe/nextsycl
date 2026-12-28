# SAM 3.1 segmentation and tracking

[Native Rust engine](../../video/sam31/src/lib.rs) · [SYCL kernels](../../kernels/video/sam31/sam31.cpp) · [CPU fixture](check.py)

The standalone CLI reads the official multiplex checkpoint directly. It takes an image and one or more foreground or background clicks in original pixel coordinates. It writes a binary mask at the original size. The Rust API keeps the interactive feature pyramid on the device so callers can issue independent prompts on one frame. Use `--text "red circle" /path/to/merges.txt` in place of clicks for a combined concept mask. The [registered job](../../video/sam31/src/job.rs) accepts inline PNG data only. No new RPC method or web page is added.

## Provenance

- [Meta SAM 3.1 source at 8a0d491a](https://github.com/facebookresearch/sam3/tree/8a0d491a3db545df8ef4a72893a01dbb5de8a33d). Architecture from `sam3/model_builder.py`, `sam3/model/{vitdet,necks,video_tracking_multiplex,geometry_encoders,sam3_base_predictor,sam3_multiplex_base,sam3_multiplex_tracking,text_encoder_ve,encoder,decoder,memory,multiplex_mask_decoder,maskformer_segmentation}.py` and `sam3/sam/{prompt_encoder,mask_decoder,transformer,common}.py`. The SYCL and Rust code is independently implemented. The CPU check imports Meta's prompt encoder, transformer and mask decoder, and reconstructs the ViT and neck in float32 with PyTorch operations.
- [facebook/sam3.1](https://huggingface.co/facebook/sam3.1/tree/daa63191845a41281374e725f4c9e51c7a824460), `sam3.1_multiplex.pt` SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`. Meta Platforms, Inc. and affiliates. [SAM License](https://github.com/facebookresearch/sam3/blob/8a0d491a3db545df8ef4a72893a01dbb5de8a33d/LICENSE). Obtain authorized access separately. Keep weights and reference sources outside the patch.

## Registered jobs

Build NextSYCL normally and use the [gated card](../../model-cards/video/sam3.1-interactive.yml) with an approved Hugging Face account. Run on an available GPU. A job takes a base64 PNG in `png` (up to 24 MiB encoded, 4096 pixels per side) and 1 to 256 points in `points`. Each point is `[x, y, foreground]` in original pixels, measured from the top left. Use JSON booleans. The result contains `width`, `height` and a base64 grayscale PNG in `mask_png`. This job does not read or write caller-specified server paths.

Instead of a single point group, supply one of the following inputs.

- `"prompt":"ropes"` for all matching instances. Use a short concept, up to 1024 UTF-8 bytes. The tokenizer retains 30 BPE tokens plus start and end. The score threshold defaults to 0.4. Install the card again if an old registry lacks `merges.txt`.
- `"box_xyxy":[left,top,right,bottom]` with optional `points` in the same image.
- `"objects":[{"points":[[320,420,true]]},{"box_xyxy":[800,100,950,300]}]` for separate IDs. The limit is 200 objects.
- `"mask_png":"..."` for an existing binary selection. This is a tracking seed. The first output is the supplied selection resampled through the 288-square grid.

Each response includes an `instances` array with an `id` (automatically assigned IDs start at one), `score`, pixel `box_xyxy` and base64 `mask_png`. The top-level mask is their union. An empty text result has an empty array and a black PNG. Detection scores combine query and presence probabilities. Interactive and propagated scores are object-presence probabilities. Missing objects are omitted from the visible instances.

For `track`, replace `png` with `frames`, an ordered array of same-size PNGs. Supply `frame_index` to seed away from the beginning and set `propagation_direction` to `forward`, `backward` or `both`. The default for `track` is forward. Results include the original zero-based frame index, sorted in chronological order. The job accumulates the response in memory. Use the standalone stream below for long clips.

### Example prompts

`bounding_boxes` takes normalized [left, top, width, height] examples. The optional `bounding_box_labels` array uses 1 for inclusion and 0 for exclusion. Supply normalized [x, y] points in `example_points` with `example_labels` for point examples. Combine examples with `text` or `prompt`, or omit text for visual matching. The model samples the normalized image features, projects the coordinates and positional features and encodes the examples with three transformer layers. The encoded examples from the prompt frame stay fixed during propagation. The separate `box_xyxy` selection always uses pixel coordinates and targets one instance.

### Editable sessions

The registered `session` job accepts `frames` or a single `png` together with an `actions` array. Results appear in `outputs` in action order. Each propagation emits one result per frame, starting at the prompt, walking forward and then backward by default. The starting frame is returned once. Server-side jobs only read inline data.

The standalone CLI takes an image, a directory of lexically sorted images or a local movie. It uses FFmpeg for container decoding, with a private temporary directory for lossless PNGs. Allow disk space for the full decoded movie. The CLI reads frames on demand from disk. All neural inference uses Rust and SYCL. Keep the pinned merges.txt alongside the checkpoint.

```bash
bin=target/release/nextsycl-video-sam31
"$bin" "$SAM31_CHECKPOINT" --video clip.mp4 "ropes" > masks.jsonl
"$bin" "$SAM31_CHECKPOINT" --session clip.mp4
```

The second command opens one session and prints a start record with the frame count. Send one JSON object per line. This synthetic sequence expects at least three frames.

```jsonl
{"type":"add_prompt","frame_index":1,"text":"red circle"}
{"type":"add_prompt","frame_index":1,"obj_id":1,"points":[[0.4,0.48]],"point_labels":[1]}
{"type":"add_prompt","frame_index":1,"obj_id":1,"points":[[0.78,0.18]],"point_labels":[0],"clear_old_points":false}
{"type":"propagate_in_video","propagation_direction":"both"}
{"type":"remove_object","obj_id":1,"frame_index":1}
{"type":"reset_session"}
{"type":"close_session"}
```

- A new concept replaces the session's semantic query. To correct one object, use its ID. The decoder uses the previous logits as a dense mask prompt. Point pairs with `point_labels` use relative coordinates unless `rel_coordinates` is false. The pixel-triplet format remains available. Use `clear_old_points:false` to append clicks.
- `add_mask` takes an object ID, frame index and `mask_png` or a binary matrix in `mask`. A new ID introduces another track. All IDs on an edited frame are retained as anchors. The session keeps up to 16 recent frames and 256 masks outside anchors. Editing an evicted frame replays from the nearest anchor.
- Propagation accepts `start_frame_index`, `max_frame_num_to_track` (steps beyond the starting frame), `output_prob_thresh`, `evict_cached_frame_outputs` and `force_tracker_propagation`. The last option skips detection. The stream signals completion with `{"type":"done"}`. Send `{"type":"cancel_propagation"}` during a run to interrupt at the next cancellation check. The Rust `Session` API accepts a frame reader, a cancellation flag via `JobCtl` and an output callback.
- Per-frame outputs include `box_xywh` normalized to the original image, computed from visible mask pixels. The highest scoring object owns overlapping pixels. Empty masks are hidden while the tracker retains their IDs.

### Tracking behavior and limits

A bucket holds 16 slots with one conditioning frame, six recent spatial memories and up to 16 frames of object pointers. Concept tracking associates masks above 0.1 IoU and accepts new detections scoring at least 0.65 after the starting frame. It delays up to 15 frames to confirm three consecutive detections and discard early duplicate or repeatedly unmatched tracks. This can hide targets in clips shorter than three frames. Set `hotstart:false` to return results immediately. Interactive selections are already confirmed.

The policy records recent occlusions, checks the last visible location on reappearance and refreshes high-confidence matches every 16 frames. A correction, removal during propagation or periodic refresh rebuilds the affected bucket from current masks. This differs from Meta's in-place state updates. IDs can still change across long disappearances or large jumps. The port runs on one GPU, with sequential frame decoding and inference. It does not reproduce Meta's distributed execution, CUDA scheduling, Python session service or every tie-break in association. The independent tests below cover individual model stages and synthetic sequences. They do not establish equality for arbitrary videos or interactions.

With the synthetic input from the CPU check below and Pillow installed, run from the checkout root in a normal shell with the full video library.

```bash
dist/nextsycl video engines
dist/nextsycl models pull sam3.1-interactive --verify
python3 reference/sam31/job.py "$SAM31_REFERENCE/input.ppm" > "$SAM31_REFERENCE/job.json"
dist/nextsycl video job segment --model sam3.1-interactive --gpu 0 --here --json "@$SAM31_REFERENCE/job.json" > "$SAM31_REFERENCE/result.json"
jq -er .mask_png "$SAM31_REFERENCE/result.json" | base64 -d > "$SAM31_REFERENCE/selected.png"
```

## Reproduce from the checkout root

Use a oneAPI shell with icpx and oneMKL. The minimal library below is for isolated checks only. The regular kernel build discovers the new source under video automatically. Keep the reference checkout and gated files outside version control. The example uses the ignored target directory, which cargo clean removes.

```bash
D="$PWD/target/sam31"
mkdir -p "$D/empty" "$D/gpu" "$D/weights"
# Put the authorized checkpoint and merges.txt in "$D/weights".
export NS_LIB_DIST="$D/empty" NEXTSYCL_LIB="$D/libnextsycl-video.so"
icpx -O2 -fsycl -fPIC -shared -qmkl=sequential -Ikernels/ns kernels/ns/ns.cpp kernels/video/sam31/sam31.cpp -o "$NEXTSYCL_LIB"
cargo build --locked --release -p nextsycl-video-sam31
export SAM31_CHECKPOINT="$D/weights/sam3.1_multiplex.pt" SAM31_REFERENCE="$D/cpu"
```

The reference needs a checkout of Meta's pinned source at `$D/ref` and a CPU-capable PyTorch with NumPy and einops. Only the reference uses Python. Put the pinned merges.txt beside the checkpoint. The text fixture uses the fixed token IDs for “red circle”. The temporal fixture isolates a single propagation step with a CPU trunk and a fixed CPU mask.

```bash
for script in check text temporal; do
  python3 "reference/sam31/$script.py" "$D/ref" "$SAM31_CHECKPOINT" "$SAM31_REFERENCE"
done
python3 reference/sam31/schema.py "$SAM31_CHECKPOINT" | diff - video/sam31/src/shapes.txt
```

Run the following on an available GPU with the environment above. Keep the minimal test library isolated from the installed program.

```bash
cargo test --locked --release -p nextsycl-video-sam31 --lib -- --ignored --nocapture --test-threads=1
target/release/nextsycl-video-sam31 "$SAM31_CHECKPOINT" "$D/cpu/input.ppm" "$D/gpu/mask.png" 480,500,+
target/release/nextsycl-video-sam31 "$SAM31_CHECKPOINT" "$D/cpu/input.ppm" "$D/gpu/rectangle.png" 855,180,+ 480,500,-
```

The CLI stretches RGB to 1008 square with triangle filtering. One click selects the highest ranked of the three multimask candidates. Multiple clicks and box prompts use the single-mask token unless stability falls below 0.98 at a logit margin of 0.05, in which case the best multimask candidate is selected. The CLI suppresses absent objects and bilinearly resamples raw 288-square logits directly to output size before thresholding at zero. The test checks all pre-resize candidates and the reference decoder’s selected output. Arbitrary image resizing and prior-mask refinement have no independent numerical parity claim.

## December 28, 2026 · B70, FP32

Initial standalone run. One synthetic frame with a circle and a rectangle. Relative L2 was 7.13e-6 for the 32-block trunk, 3.62e-6 for all four circle masks and 1.09e-6 for all four rectangle masks with a negative click on the circle. Zero sign differences across 663,552 mask logits. The test allows relative L2 below 1e-4 and up to four sign differences per prompt. The second prompt reused the encoded frame. A separate single-click release CLI run with dumps enabled took 3.108 seconds including startup, checkpoint reads and output. This timing used the initial point-only build and the first CLI command above with the shell’s `time` prefix. The current CLI omits those debug dumps. No throughput comparison was made.

## End-to-end video checks

These jobs need the registered CLI, both gated assets, Pillow and NumPy. The fixture checks movement, a late appearance, stable IDs, each union, and rollover of both memory windows.

```sh
T="$SAM31_REFERENCE/jobs"
python3 reference/sam31/tracking.py "$T"
for name in segment box track text memory; do
  case "$name" in segment|box) job=segment ;; *) job=track ;; esac
  dist/nextsycl video job "$job" --model sam3.1-interactive --gpu 0 --here --json "@$T/$name.json" > "$T/$name-result.json"
done
python3 reference/sam31/tracking.py "$T" --check
```

## December 28, 2026 · B70 text and temporal checks

Using the same 1008-square CPU fixture, relative L2 errors for the text tokens, fused image, 200 scores and best mask were 3.81e-7, 3.89e-6, 4.20e-6 and 1.48e-6. “Red circle” scored 0.89455. The spatial memory, initial pointers, memory-conditioned features and propagated logits had relative L2 errors of 1.09e-6, 2.03e-7, 3.49e-6 and 6.20e-7 respectively. Neither the best text mask nor the propagated mask had a sign difference over 82,944 pixels each. The temporal test uses the same frame twice and isolates memory from the vision trunk.

The registered CLI passed all five synthetic jobs above. Minimum mask IoU was 0.9902 across the 31 nonempty object masks, including 18 frames from a mask seed. A single click on the plain rectangle in a separate exploratory test selected only part of it. A box provided a more accurate seed. Real-world occlusion, fine structures and long sequences remain unmeasured.

## Session checks

Run after tracking.py has created the fixtures. Use an available GPU, the registered CLI and its matching video library. FFmpeg is required for the local movie test.

```bash
python3 reference/sam31/sessions.py "$T"
bin=target/release/nextsycl-video-sam31
"$bin" "$SAM31_CHECKPOINT" --session "$T/movie.mkv" < "$T/requests.jsonl" > "$T/stream.jsonl"
"$bin" "$SAM31_CHECKPOINT" --video "$T/movie.mkv" "red circle" > "$T/movie.jsonl"
for name in visual combo session; do
  job=segment
  if [ "$name" = session ]; then job=session; fi
  dist/nextsycl video job "$job" --model sam3.1-interactive --gpu 0 --here --json "@$T/$name.json" > "$T/$name-result.json"
done
dist/nextsycl video job track --model sam3.1-interactive --gpu 0 --here --json "@$T/occlusion.json" > "$T/occlusion-result.json"
python3 reference/sam31/sessions.py "$T" --check
```

The December 28 B70 session run used the same 1008-square fixture and the pinned FP32 checkpoint. Relative L2 was 1.90e-6 for the visual prompt tokens against the independent PyTorch grid sampler. The reference decoder selected candidate 3 for the positive/negative click pair with stability fallback enabled. The selected logits differed by 8.23e-7 relative L2 with zero sign changes. The lossless three-frame movie and the inline PNG session yielded the same JSON objects for a positive point, an appended negative point, a second object selected by box, both traversal directions, object removal, reset, mask input and close.

## Merge gate

The [video gate](../../tooling/gate-baselines.json) uses the standalone release binary built by the workspace build.
Only this local client accepts output paths. The [fixture](segment.json) is a 112×112 synthetic PNG with a foreground
click at (53, 56). The input is resized to 1008×1008. As in [HunyuanVideo](../../docs/ports/hunyuanvideo15.md#gate),
the two rates use the gate's `tok/s` spelling with video-specific units.

- **pp** measures 5,184 image patches per encode divided by elapsed seconds, including the feature pyramid.
- **tg** measures thousands of 288×288 mask pixels per second over 32 independent one-click predictions on the cached pyramid. It includes prompt encoding, decoding and mask selection.
- **exact** is the first 16 hex digits of SHA-256 over the selected logits (288×288 little-endian FP32) followed by the final mask (112×112 bytes, 0 or 255). The first prediction supplies both files. Each process warms both stages once and synchronizes the queue at stage boundaries. Loading, resizing, final mask resampling and file I/O are outside the timers.

### Arc Pro B70, December 28, 2026

The engine first supports this check at `6934c0f5`. The base branch has no SAM engine. With Podman unavailable,
the per-card step ran directly under an exclusive GPU lock using Rust 1.97.1, oneAPI 2026.3 and the isolated
B70 AOT video library. The first pair established the baseline. The second pair repeated the same build.
The gate's own comparison code takes the better rate per column in each pair. All four outputs were byte-identical.
The host label is anonymized as `local`.

| engine | card | exact (logits + mask) | pp (patches/s) | tg (kpixels/s) | result |
|---|---|---|---|---|---|
| video/sam31 | 0 arc-pro-b70-256u-32g | recorded 35588e5a44bd73a9 | 2045.7 | 4390.2 | - |
| video/sam31 | 0 arc-pro-b70-256u-32g | same (35588e5a44bd73a9) | 2060.4 (+0.7%) | 4431.9 (+0.9%) | PASS |

Across the four runs, encoding took 2.516–2.563 s and cached predictions averaged 18.7–19.4 ms per click.
The percentages measure repeatability. The full container build and gate remain unverified.

Two separate `video job segment --here` runs took 3.107 and 3.092 s and produced the exact same mask as the gate.
The four-frame `text.json` tracking fixture from [tracking.py](tracking.py) took 18.123 and 16.414 s
(0.22–0.24 frames/s including startup). The red circle is absent in frame zero and has ID 1 in frames 1–3.
Both pairs include model loading and JSON output. These short clips do not measure sustained throughput.

### Reproduce the measurements

With the authorized checkpoint, the card installed for the regular jobs and the release build on an idle GPU,
run from the checkout root. Set `SAM31_CHECKPOINT` and `SAM31_REFERENCE` as above. For the isolated AOT build,
use a oneAPI shell with the offline compiler (`ocloc`) and oneMKL.

```bash
mkdir -p target/sam31/gate
out=target/sam31/gate
export NEXTSYCL_LIB="$PWD/$out/libnextsycl-video.so"
icpx -O3 -std=c++20 -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen \
  "-device bmg-g31 -options -cl-fp32-correctly-rounded-divide-sqrt" -fsycl-device-code-split=per_kernel \
  -fPIC -shared -qmkl=sequential -Ikernels/ns kernels/ns/ns.cpp kernels/video/sam31/sam31.cpp -o "$NEXTSYCL_LIB"
cargo build --locked --release -p nextsycl-video-sam31
for i in 1 2 3 4; do
  target/release/nextsycl-video-sam31 "$SAM31_CHECKPOINT" --gate 0 reference/sam31/segment.json \
    --logits-out "$out/l$i" --gen-out "$out/g$i" || exit 1
  cat "$out/l$i" "$out/g$i" | sha256sum | cut -c1-16
done
python3 reference/sam31/tracking.py "$SAM31_REFERENCE/jobs"
for i in 1 2; do
  time dist/nextsycl video job segment --model sam3.1-interactive --gpu 0 --here \
    --json @reference/sam31/segment.json > "$out/point$i.json"
  time dist/nextsycl video job track --model sam3.1-interactive --gpu 0 --here \
    --json "@$SAM31_REFERENCE/jobs/text.json" > "$out/text$i.json"
done
```

For the full Podman gate, point `NS_GATE_PATHS` at the models directory containing
`sam3.1/sam3.1_multiplex.pt`. Use a dedicated build copy and the GPU lock described in
[tooling/gate.sh](../../tooling/gate.sh).

```bash
NS_GATE_HOST=local NS_GATE_GPUS=0 NS_GATE_PATHS="/var/mnt/4TBSSD/nextsycl-models=$MODELS_DIR" \
  tooling/gate.sh 8c75b08b HEAD video/sam31
```
