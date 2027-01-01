# CorridorKey 2.0 on NextSYCL

Automatic keying engine for short green-screen and blue-screen shots. [Corridor Digital's guide](https://github.com/nikopueringer/CorridorKey2.0/tree/485f5e9ab759ead6138cc990776184b59d6ea971) and [model card](https://huggingface.co/nikopueringer/CorridorKey2.0/tree/cf44a8db3f024bb49fd59daa408848ccf05f7477) describe native-size alpha and foreground prediction with no hint, a first-frame hint or a hint sequence. The upstream Python runner targets NVIDIA CUDA. This engine implements the automatic mode on one SYCL queue. There is no text prompt.

CorridorKey was designed and trained by Zachary Harris in collaboration with Niko Pueringer and Corridor Digital. Copyright Corridor Digital LLC. The CorridorKey-specific Rust, SYCL and reference code here is a modified implementation under the [Corridor Key Licence 2.0](../../docs/corridorkey/LICENSE), separate from the workspace default. Preserve that license, [third-party notices](../../docs/corridorkey/THIRD_PARTY_NOTICES.md) and [MoGe and DINOv2 notices](../../docs/corridorkey/third_party/MoGe/LICENSE) with this port. The original terms cover redistribution, commercial integration, large organizations and paid inference. Keep the converted assets local. No weights or publisher model sources are included. The runtime needs locally generated files, so there is no pullable card.

## Model and reference

- Publisher source at `485f5e9a` uses the class name `CorridorKeyV3` internally. The actual checkpoint header must say `corridorkey_v2_runtime_checkpoint`. The [weight hashes](weights.sha256) include the runtime checkpoint and normalization statistics at `cf44a8db`, [NVIDIA C-RADIOv4-SO400M](https://huggingface.co/nvidia/C-RADIOv4-SO400M/tree/c0457f5dc26ca145f954cd4fc5bb6114e5705ad8), [MoGe-2 ViT-B](https://huggingface.co/Ruicheng/moge-2-vitb-normal/tree/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368) and [DeepMind RVM small](https://github.com/google-deepmind/representations4d) checkpoint 204031069.
- [convert.py](convert.py) uses the reference model on a synthetic clip to export FP32 constants and a fixed graph. It specializes the publisher's `corridorkey/{model,foundations,rvm,stage1,stage2,blocks,rope}.py`, folding invariant data such as window layouts and positional encodings. It also saves raw tensors for comparison. Use only the pinned publisher source and trusted weights. The conversion checks all five file hashes. A different PyTorch version can dispatch different operations. Unsupported operations fail conversion.
- [Rust](../../video/corridorkey/src/lib.rs) implements preprocessing from `video_io.py`, `color_utils.py` and `runtime.py`. It center-pads to 128-pixel multiples with reflected borders. Inputs are signed asinh-encoded linear RGB, area-downsampled display RGB for C-RADIO and MoGe and bilinear display RGB for RVM. [The graph executor](../../video/corridorkey/src/graph.rs) checks buffer sizes and shapes, verifies the packed data digest and reuses temporary buffers on the ordered queue. [SYCL and oneMKL](../../kernels/video/corridorkey/corridorkey.cpp) compute the three feature extractors, temporal first stage and spatial second stage. No framework is invoked when keying a clip.
- Graph shape is fixed at conversion. The green test bundle accepts frames up to 128×128. The wide bundle accepts frames that pad to 384×256. Both run two at a time. Other sizes require conversion with `--width`, `--height` (padded sizes) and `--frames` (window size). Larger shapes are experimental. Conversion materializes attention masks and index maps, so RAM and disk use grow quickly. A configured upper bound does not guarantee a shape will fit.
- The local job preserves RVM state across nonoverlapping windows within a clip and repeats the final frame to fill a short last window. It discards the extra predictions and resets state between jobs. It omits Hann blending, auxiliary hint carry, optional subject hints, mixed precision, low-memory scheduling, EXR, cutout despill and audio. Expect possible seams. The parity target is the publisher's FP32 model forward pass with hint quality −1, not the entire CUDA media pipeline.

## Reproduce locally

Run from the checkout root. Use a fresh isolated environment and review the publisher's dependencies
before installing them. The original synthetic dumps used CPU PyTorch 2.9.1, torchvision 0.24.1 and
NumPy 2 on Python 3.14. Those are provenance details. Use maintained releases compatible with the
publisher's [setup](https://github.com/nikopueringer/CorridorKey2.0/tree/485f5e9ab759ead6138cc990776184b59d6ea971).
The converter relies on PyTorch dispatch internals, so verify parity again with different versions.
Put the reference environment with CPU PyTorch, the model dependencies, Pillow and NumPy in `$R/env`.

```bash
R=$PWD/.local/ck2
mkdir -p "$R"
git clone https://github.com/nikopueringer/CorridorKey2.0 "$R/upstream"
git -C "$R/upstream" checkout --detach 485f5e9ab759ead6138cc990776184b59d6ea971
"$R/env/bin/python" "$R/upstream/scripts/download_weights.py" --corridorkey_revision cf44a8db3f024bb49fd59daa408848ccf05f7477
(cd "$R" && sha256sum -c ../../reference/corridorkey/weights.sha256)
```

Conversion writes a new graph and weights in the named output directory. The independent blue-screen pass uses the original CPU model with tracing off.

```bash
R=$PWD/.local/ck2
export PYTHONPATH="$R/upstream" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
"$R/env/bin/python" reference/corridorkey/convert.py "$R/upstream" "$R/green"
"$R/env/bin/python" reference/corridorkey/convert.py "$R/upstream" "$R/blue" --blue
"$R/env/bin/python" reference/corridorkey/convert.py "$R/upstream" "$R/wide" --width 384 --height 256
```

For isolated CPU verification, the [build script](build.sh) selects only the CPU in a temporary copy of the device enumerator. Keep this test library separate from dist. The regular video build discovers the engine's kernels automatically. For a standalone GPU check, use `bash reference/corridorkey/build.sh gpu` with the original enumerator and select `level_zero:gpu` and `libck-gpu.so` below.

```bash
source /opt/intel/oneapi/setvars.sh
R=$PWD/.local/ck2
mkdir -p "$R/empty"
export NS_LIB_DIST="$R/empty" ONEAPI_DEVICE_SELECTOR=opencl:cpu NEXTSYCL_LIB="$R/libck-cpu.so"
export MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
bash reference/corridorkey/build.sh cpu
cargo test --locked -j2 -p nextsycl-video-corridorkey
cargo test --locked -j2 --release -p nextsycl-video-corridorkey -- --ignored --test-threads=1 --nocapture
cargo build --locked -j2 --release -p nextsycl-video-corridorkey --example corridorkey
```

## Key a short video

The [Rust client](../../video/corridorkey/examples/corridorkey.rs) loads the same engine and `key` job as the source CLI, without editing any model registry. The [FFmpeg wrapper](key.sh) takes a local constant-rate SDR movie and a new output directory. It decodes to RGB8 and writes separate straight foreground and alpha PNG sequences plus lossless FFV1 videos. Matte values are linear coverage. Foreground RGB is sRGB. Both outputs use 16-bit samples. The MKVs use the input's average frame rate. Use the PNGs for exact frame order.

For the three-frame check, keep the CPU environment from above and use a fresh output path.

```bash
ffmpeg -v error -n -framerate 24 -i "$R/green/%04d.png" \
    -vf 'crop=119:103:4:12,loop=loop=1:size=2:start=0' -frames:v 3 -c:v ffv1 -pix_fmt bgr0 "$R/synthetic.mkv"
bash reference/corridorkey/key.sh target/release/examples/corridorkey "$R/green" "$R/synthetic.mkv" "$R/movie"
"$R/env/bin/python" reference/corridorkey/verify.py "$R/movie"
```

For an isolated NextSYCL registry, set kind `video`, arch `corridorkey` and roles `graph` and `weights` to absolute paths to the matching `graph.json` and `weights.bin`. Use `nextsycl video job key --model ID --gpu 0 --here --json @SPEC` with a matching video library. The job accepts `{"kind":"key","frames":["<base64 PNG>", "..."]}` and returns `frames` in order with `alpha_png` and `foreground_png` in base64. Submit 1–256 equal-size frames, up to 16 MiB encoded per frame and 16,777,216 padded pixels per job. Each axis must round up to the bundle's size in multiples of 128. Jobs accept inline data only.

## Checks on December 31, 2026

CPU SYCL on an Intel Core i3-12100, two 128×128 frames per run, FP32. The blue case uses different pixels from the conversion fixture. The [test](../../video/corridorkey/src/lib.rs) compares every value and requires relative L2 below 0.0001 and maximum absolute error below 0.001.

| Tensor | Green max absolute error | Blue max absolute error |
|---|---:|---:|
| RVM state | 6.08e-6 | 5.25e-6 |
| Stage one features | 3.61e-6 | 4.41e-6 |
| Alpha | 6.56e-6 | 6.08e-6 |
| Encoded foreground | 4.17e-6 | 3.70e-6 |

A second two-frame graph at 384×256 gave maximum absolute errors of 1.51e-5 for RVM state, 4.51e-6 for stage one, 6.68e-6 for alpha and 3.52e-6 for encoded foreground. The final CPU comparisons include the small kernel self-test and both window sizes.

The [three-frame test](verify.py) checks padding, a window boundary and a partial last window. The foreground and matte movies decoded to the exact PNG samples at 119×103 and 24 fps. The matte thresholded at 0.5 had 0.99644, 0.99563 and 0.99617 intersection over union with the moving disc. This measures simple synthetic geometry. It does not establish quality on hair, motion blur, spill or real footage.

## Test the CLI and gate

Use a fresh directory and a dedicated registry with the standard GPU build. Run these commands
from the checkout root after generating `green` above. The input images come from the converter.
The CLI returns inline data. It does not need a daemon.

```bash
R=$PWD/.local/ck2
export NEXTSYCL_LIB="$PWD/dist/libnextsycl-video.so" ONEAPI_DEVICE_SELECTOR=level_zero:gpu
T=$(mktemp -d)
export NS_REGISTRY="$T/models.json"
jq -n --arg d "$R/green" '{models:[{id:"ck-green",kind:"video",arch:"corridorkey",file:($d+"/graph.json"),
  files:{graph:($d+"/graph.json"),weights:($d+"/weights.bin")}}]}' > "$NS_REGISTRY"
jq -n --arg a "$(base64 -w0 "$R/green/0000.png")" --arg b "$(base64 -w0 "$R/green/0001.png")" \
  '{frames:[$a,$b]}' > "$T/key.json"
dist/nextsycl video job key --model ck-green --gpu 0 --here --json "@$T/key.json" > "$T/result.json"
jq -er '.frames[0].alpha_png' "$T/result.json" | base64 -d > "$T/alpha.png"
cargo test --locked --release -p nextsycl-video-corridorkey -- --ignored --test-threads=1 --nocapture
```

The [gate driver](../../video/corridorkey/src/bin/corridorkey-gate.rs) runs the same engine on
the green fixture. After a six-frame warm-up it times 24 two-frame jobs and 24 six-frame jobs.
Both columns are frames/s including PNG processing, excluding model load. The second job size
carries state across three windows. The gate hashes decoded 16-bit alpha then foreground samples
from the last job of each size. Its `pp`, `tg` and `tok/s` labels are inherited from the text gate.

```bash
cargo build --release --locked -p nextsycl-video-corridorkey --bin corridorkey-gate
target/release/corridorkey-gate "$R/green" 0 --logits-out "$T/alpha" --gen-out "$T/fg"
cat "$T/alpha" "$T/fg" | sha256sum
# With Podman and the NextSYCL build image, use a dedicated gate build copy.
NS_GATE_HOST=local NS_GATE_GPUS=0 \
NS_GATE_PATHS="/var/mnt/4TBSSD/nextsycl-models/corridorkey-128x128x2=$(realpath "$R/green")" \
  tooling/gate.sh HEAD HEAD video/corridorkey
```

## Arc Pro B70 results on January 1, 2027

The isolated host build used the shared device core and CorridorKey video kernels with oneAPI 2026.3
and Level Zero SPIR-V. The two ignored tests passed on all three synthetic reference fixtures.
The following upper bounds on maximum absolute errors compare the native FP32 pass with CPU PyTorch.

| Input | RVM state | Stage one | Alpha | Encoded foreground |
|---|---:|---:|---:|---:|
| Green 128×128 | 6.68e-6 | 4.48e-6 | 6.92e-6 | 4.59e-6 |
| Blue 128×128 | 5.25e-6 | 4.83e-6 | 6.44e-6 | 4.00e-6 |
| Green 384×256 | 1.63e-5 | 7.16e-6 | 6.68e-6 | 3.76e-6 |

The three-frame FFV1 check preserved both 16-bit streams. The CLI produced the same two-frame
pixels as the gate driver. Repeating the input within a job changed the next window's output.
A fresh job reproduced the first window exactly.

Host replay with the gate's best-of-two comparison on `20c42cd6`. This is a new engine, so the
first pair is its initial baseline. A three-job pilot during a workspace build missed the 3%
threshold by reporting a 6.4% drop on the same binary. The table uses the longer run above
without a concurrent build. No Podman run was available.

| Engine | GPU | Pixel hash | Two-frame jobs (frames/s) | Six-frame jobs (frames/s) | Result |
|---|---|---|---|---|---|
| video/corridorkey | 0 arc-pro-b70-256u-32g | recorded aa12626471511ca5 | 24.3194 | 24.3282 | - |
| video/corridorkey | 0 arc-pro-b70-256u-32g | same (aa12626471511ca5) | 24.3 (-0.0%) | 24.3 (-0.0%) | PASS |

These small synthetic windows exercise a fixed schedule. They do not predict throughput at production resolutions.
