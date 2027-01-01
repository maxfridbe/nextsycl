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

Use an idle card with the model files installed. Obtain access to DINOv3 first. The GPU examples select card 0. The denoiser fixtures contain seven patches, eleven conditioning tokens and timestep 0.375. They isolate numerical errors from sampling and meshing.

```bash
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

## Gate

The new engine has no pre-port measurement. The first runnable commit supplies the baseline. Each pass runs all 22 shape blocks at resolution 512 on 512 fixed patches crossing regular and shifted windows at timestep 0.375. The two rates are **voxel patches per second** with 64 deterministic conditioning tokens and a zero context respectively. The gate labels these columns pp and tg. Each includes host transfer, pixel decoding and full readback after one warmup for at least three seconds. Each result file contains 262144 little-endian FP32 values. The gate hashes the concatenated buffers, takes the better rate in each column across two runs and allows a 3% slowdown.

```bash
target/release/direct3d-gate "$WEIGHTS/shape_transformers_512/model.safetensors" 0 --logits-out "$OUT/cond" --gen-out "$OUT/zero"
cat "$OUT/cond" "$OUT/zero" | sha256sum
export NS_GATE_HOST=local NS_GATE_GPUS=0
export NS_GATE_PATHS="/var/mnt/4TBSSD/nextsycl-models/Direct3D-V3-1.1=$WEIGHTS"
tooling/gate.sh upstream/main HEAD model3d/direct3d
```
