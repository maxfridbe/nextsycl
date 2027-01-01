# Direct3D-V3 on Intel Xe

This port runs the actual geometry and albedo denoisers in Rust and SYCL. The heavy projections, image encoders and attention use the native model3d queue. Rust handles the flow schedule, sparse indexing, mesh operations and UV baking. Python is used for independent numerical references only.

## Sources and licenses

- [DreamTechAI/Direct3D-V3 at 9e5dbb76](https://github.com/DreamTechAI/Direct3D-V3/tree/9e5dbb7604f8e641735939c6b53a68f8d451c610) supplies the architecture, scheduler, voxelization, extraction and texture algorithms, image preprocessing and two edit prompts. See [MIT license](../../docs/direct3d/LICENSE). The registered variants are [1.1](https://huggingface.co/wushuang98/Direct3D-V3-1.1/tree/f0054d67677fdc33b627d7420092ea44764421fa) and [1.0](https://huggingface.co/wushuang98/Direct3D-V3/tree/eb07ea6f671a7424d365b41ca0119cb981c158b3). The former has 22 blocks, the latter 17. Only 1.1 has an albedo model.
- [VecShape](https://github.com/DreamTechAI/VecShape/tree/d92b1cb522ff1b5979ffd671cdbc343807f21bc4) and its [weights](https://huggingface.co/wushuang98/VecShape/tree/91ce3b055dd3564e5db9f519e5a63195ce640050) supply the coarse stage. Read the [MIT license](../../docs/direct3d/VecShape-LICENSE) and [FlashVDM notice, territorial limits and acceptable use policy](https://github.com/DreamTechAI/VecShape/blob/d92b1cb522ff1b5979ffd671cdbc343807f21bc4/NOTICE) before use. The image encoder uses [DINOv2-Large](https://huggingface.co/facebook/dinov2-large). RGB foreground segmentation uses the project's existing [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) implementation.
- Built with DINOv3. The [Meta DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) applies to ViT-H+/16. Use the gated [Meta checkpoint](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m/tree/c807c9eeea853df70aec4069e6f56b28ddc82acc). Retain the license with the weights.
- [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b) is an optional, separately registered image model for research and evaluation. Review the [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE) before using enhancement. No remote code is needed for inference.

The model cards pin the file sizes and digests. No weights are redistributed. The two FlashVDM-derived optimizations identified in the VecShape notice are omitted. Both the reference comparison and SYCL decoder use full attention. See [usage, licenses and implementation differences](../../docs/direct3d/README.md).

## Reproduce the checks

Use the project build image as described in [CONTRIBUTING.md](../../CONTRIBUTING.md). For a native build use the same oneAPI, oneDNN and Intel GPU runtime, including the Intel OpenCL ICD. The reference scripts are separate CPU-only tools. No Python runtime or additional external Rust package is needed to serve the model.

```bash
./build.sh
./build.sh test
bash wfe/build.sh --test model3d direct3d qwenimage
cargo build --locked --release --workspace --bins --examples
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --locked --release --no-fail-fast
cargo test --locked --release -p nextsycl-model3d-direct3d --lib full_resolution -- --ignored
```

Use a fresh working directory for the output. From the source root, set `OUT` to that directory. Set `D3` and `VEC` to reviewed copies of the pinned publisher source trees, `WEIGHTS` to the 1.1 snapshot directory, `DINO` to the local Meta Transformers directory with its config and weights, and `DINO2`, `DIT` and `VAE` to the DINOv2, VecShape diffusion and decoder safetensors files. Keep the publisher directory names for each denoiser. The CPU checks use PyTorch, Transformers, safetensors, Pillow, NumPy and the dependencies of the reviewed publisher modules. The scripts check source hashes before loading the selected modules. Use an isolated environment.

```bash
target/release/examples/vecshape --fixture "$OUT/toy.png"
python -IB reference/direct3d/dino.py "$DINO" "$OUT/dino"
python -IB reference/direct3d/vecshape.py "$VEC" "$OUT/toy.png" "$DINO2" "$DIT" "$VAE" "$OUT/vec"
for stage in shape_transformers_{512,1024,1536} texture_transformers_1024; do
  python -IB reference/direct3d/ref.py "$D3" "$WEIGHTS/$stage/model.safetensors" "$OUT/$stage"
done
```

Run the following commands from the source root in an environment with the Intel runtime loaded. Use an idle card with the model files installed. Obtain access to DINOv3 first. The GPU examples select card 0. The denoiser fixtures contain seven patches, eleven conditioning tokens and timestep 0.375. They isolate numerical errors from sampling and meshing.

```bash
export NS_DIST="$PWD/dist" NS_MODEL_CARDS="$PWD/model-cards"
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu NEXTSYCL_LIB="$PWD/dist/libnextsycl-model3d.so"
ns=target/release/nextsycl
"$ns" models pull direct3d-v3-1.1
target/release/examples/parity --selftest
target/release/examples/parity "$DINO/model.safetensors" "$OUT/dino"
target/release/examples/vecshape --compare "$DINO2" "$DIT" "$VAE" "$OUT/vec"
for r in 512 1024 1536; do
  "$ns" model3d check "$OUT/shape_transformers_$r" --model direct3d-v3-1.1 --resolution "$r" --gpu 0
done
"$ns" model3d check "$OUT/texture_transformers_1024" --model direct3d-v3-1.1 --resolution 1024 --texture --gpu 0
"$ns" model3d gen "$OUT/toy.png" --model direct3d-v3-1.1 --gpu 0 --resolution 512 --seed 42 --steps 4 --texture --opt-texture-steps 3 --out "$OUT/bear.glb"
"$ns" models pull direct3d-v3
"$ns" model3d refine "$OUT/toy.png" --model direct3d-v3 --mesh "$OUT/bear.glb" --gpu 0 --resolution 512 --seed 42 --steps 3 --out "$OUT/original.ply"
```

For the optional research editor, pull `direct3d-v3-1.1-qwen` and start the worker in the same native environment. Wait for `/health` to return success. The worker serves the Direct3D page at its root.

```bash
"$ns" models pull direct3d-v3-1.1-qwen
"$ns" model3d serve direct3d-v3-1.1-qwen --here --host 127.0.0.1 --port 18088 --gpu 0 --wfe --out "$OUT/api"
```

From another shell with the same `OUT`, send the 1.0 PLY back through 1.1 with a generated normal map. Stop the worker before benchmarking.

```bash
python3 -IB - "$OUT" <<'PY'
import base64, json, pathlib, sys, urllib.request
root = pathlib.Path(sys.argv[1])
def encode(name):
    return base64.b64encode((root / name).read_bytes()).decode()
body = dict(image=encode("toy.png"), mesh=encode("original.ply"), seed=42, steps=3,
            resolution=512, options={"enhance": "normal"}, response_format="glb")
url = "http://127.0.0.1:18088/internal_api/model3d/generate"
request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=600) as response:
    glb = response.read()
assert glb[:4] == b"glTF"
with (root / "guided.glb").open("xb") as out:
    out.write(glb)
PY
```

Check all three synthetic outputs after the worker exits. Omit `--guided` if you skipped the editor. The [mesh checker](meshes.py) reads the layouts produced by this port. It validates indices, finite coordinates, nonzero triangle areas, UV range, double-sided material and embedded texture. For the edge count it merges positions that match exactly across UV seams. Two triangles per edge do not rule out self-intersections.

```bash
python3 -IB reference/direct3d/meshes.py "$OUT" --guided
```

## Gate

The new engine has no pre-port measurement. The first revision with stable output hashes supplies the baseline. Each pass runs all 22 shape blocks at resolution 512 on 512 fixed patches split across eight regular windows and grouped in one shifted window at timestep 0.375. The two rates are **voxel patches per second** with 64 deterministic conditioning tokens and a zero context respectively. The gate labels these columns pp and tg. Each path warms up once and then runs for at least three seconds, including latent upload, pixel decoding and full readback. Each result file contains 262144 little-endian FP32 values. The gate hashes the concatenated buffers, takes the better rate in each column across two runs and allows a 3% slowdown.

The loop below reproduces the four host passes in fresh processes, retaining both output buffers from each invocation. Record the best rates from the first pair and compare the best rates from the second pair. Check all four digests before accepting the rates. The final command requires Podman and a disposable build copy outside the checkout. The gate deletes files in the copy. Use the same revision twice to select just this engine. Use `tooling/gate.sh upstream/main HEAD` for the full change set.

```bash
for i in 1 2 3 4; do
  target/release/direct3d-gate "$WEIGHTS/shape_transformers_512/model.safetensors" 0 \
    --logits-out "$OUT/cond$i" --gen-out "$OUT/zero$i" || exit 1
  cat "$OUT/cond$i" "$OUT/zero$i" | sha256sum
done
export NS_GATE_HOST=local NS_GATE_GPUS=0 NS_GATE_DIR="$(mktemp -d)"
export NS_GATE_PATHS="/var/mnt/4TBSSD/nextsycl-models/Direct3D-V3-1.1=$WEIGHTS"
tooling/gate.sh HEAD HEAD model3d/direct3d
```

## Arc Pro B70 results

Measured on 2027-01-01 at `6797bbea062acbbedd2be0ead1123554d64ec801` on top of `d11c67da`. One Intel Arc Pro B70 (256 units, 32 GB) ran the tests exclusively on Level Zero. The native build used Rust 1.97.1 in release mode, icpx 2026.3.0, oneDNN 3.14.1 headers for the private matrix operations and the installed oneDNN 3.12.0 runtime. The SYCL kernels used JIT compilation. The newly compiled Direct3D and Qwen SYCL objects linked to an existing model3d runtime. The linked libraries passed `ldd -r`. The full Podman rebuild and container gate were not run.

All 17 unique model files matched the card sizes and SHA-256 digests. The engine appeared in `nextsycl model3d engines` and the kernel self-test passed. Clippy passed with warnings denied. The release workspace suite passed 1,821 tests with nine ignored. The separate full-resolution CPU test passed through 1536 (880,700 triangles). All 42 tests across the three web pages passed.

### Synthetic output checks

Use the toy fixture and commands above with seed 42. The CLI timer runs from the call to generate through writing the file. The API timer covers the loopback request through receiving the GLB, with the worker already started.

| Path | Seconds | Vertices | Triangles | Sampled device peak |
|---|---:|---:|---:|---:|
| 1.1 image to textured GLB | 116.3 | 997,101 | 1,861,580 | 10.00 GiB |
| 1.0 GLB refinement to PLY | 13.8 | 930,430 | 1,860,856 | 5.15 GiB |
| 1.1 Qwen normal guide and PLY refinement to GLB | 74.46 | 930,291 | 1,860,578 | unmeasured |

The first job used 50 VecShape steps, 4096 latents and 160 grid cells per axis. The coarse stage finished at 66.8 s. Geometry used 16,188 patches at 512 for four steps. Albedo used 64,384 patches at 1024 for three steps. The GLB contained a nonuniform 2048×2048 PNG with finite UVs in range. Both refinement requests used three steps at 512. The editor ran eight steps. The worker also served its page, JavaScript modules, capabilities and editor controls.

All triangles had nonzero area and all indices were valid. Each undirected edge had two incident faces after merging exact position matches. Topology can vary with the input. The CLI sampled total card use every 50 ms during generation. This can miss brief spikes. The 1024 and 1536 GPU geometry checks below use small synthetic tensors. Only the 512 geometry stage was exercised end to end on this branch.

### Numerical checks

Each entry is the Euclidean norm of the difference divided by the CPU reference norm. The 1.1 checks use the same input and context for the three sampled transformer blocks and final predictions. Block indices start at zero.

| Stage | Block 0 | Block 11 | Block 21 | Output |
|---|---:|---:|---:|---:|
| Geometry 512 | 0.002073 | 0.022720 | 0.006932 | 0.016359 |
| Geometry 1024 | 0.002073 | 0.020938 | 0.007399 | 0.016858 |
| Geometry 1536 | 0.001952 | 0.025013 | 0.007193 | 0.016481 |
| Albedo 1024 | 0.003330 | 0.017744 | 0.005269 | 0.018375 |

DINOv3 on a synthetic 64×64 image gave 0.000158, 0.000114, 0.000324 and 0.000698 at depths 4, 8, 16 and 32. The checks include the prefix tokens and apply the learned normalization at each depth.

VecShape restarts each check from the CPU stage input. Relative errors were 0.0088529 for DINOv2, 0.0021204 for one conditional Euler step with 64 latents and 0.0000187 for 512 field samples. The reference field was nearly constant at −1 (mean −0.999984), so that last figure says little about accuracy near the zero crossing. These comparisons cover small tensors. They do not establish end-to-end parity with CUDA or assess artistic quality. The exact hash check covers the denoiser with fixed inputs. With the same 64×64 image, DINOv3 errors varied slightly between processes (layer 32 gave 0.000753 and 0.000698), so do not assume bitwise repeatability of an entire pipeline.

### Repeatability

The first port (`277e0ebd`) failed the exact check. The first pair produced `cfe3cb8098148675` and `86618c5b892071ba`. The second produced `52896ac593eca90b` and `0da1b6113f8e2a51`. Its best baseline rates were 8559.26 and 8581.49 patches/s. This result was rejected. The fix uses oneDNN's deterministic attribute for Direct3D denoiser matrix products on the existing SYCL queue. The gate still hashes every byte of both outputs.

### B70 host gate replay

Four fresh native processes ran the gate command at `6797bbea` with the same 1.1 checkpoint. The first pair recorded the baseline. The second pair tested repeatability of that build. The host replay used the card ID from `nextsycl silo` and the aggregation and comparison code from [gate.sh](../../tooling/gate.sh). It did not test the Podman build, other engines or other cards.

| Engine | Card | Exact | pp (conditioned patches/s) | tg (zero-context patches/s) | Result |
|---|---|---|---:|---:|---|
| model3d/direct3d | 0 arc-pro-b70-256u-32g | recorded d3f0bf9ccf6f0fc0 | 8470.34 | 8495.66 | - |
| model3d/direct3d | 0 arc-pro-b70-256u-32g | same (d3f0bf9ccf6f0fc0) | 8467.0 (-0.0%) | 8501.1 (+0.1%) | PASS |

The four conditioned/zero-context pairs in order were 8470.34/8495.66, 8466.65/8478.15, 8466.96/8485.52 and 8464.07/8501.11 patches/s. Both buffers matched byte for byte across all four runs. The full SHA-256 of their concatenation was `d3f0bf9ccf6f0fc087e7aa7b1dcbe2051e93c025c46632ef18485a898b5f1cb2`. The accepted baseline rates were about 1% lower than the rejected first pair. The speed figures exclude checkpoint loading and mesh processing.
