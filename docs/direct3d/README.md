# Direct3D-V3 and VecShape

Built with DINOv3. Get access to the [Meta encoder](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) before pulling any variant. The model cards share files by key. The marching cubes lookup table uses [scikit-image BSD terms](scikit-image-BSD). See the [Direct3D](LICENSE), [VecShape](VecShape-LICENSE) and [DINOv3](DINOv3.md) terms. The optional editor requires the [Qwen Research License](Qwen-Research).

Use [the CLI examples](../3d.md) with a centered picture of one object. With no mesh, VecShape predicts a coarse shape. Its field decoder uses full attention on a uniform grid. Change the 160 cells per axis with `--opt-vecshape-cells` (64–512). More cells improve sampling density at cubic cost. This implementation omits the two FlashVDM-derived optimizations identified in the [publisher notice](https://github.com/DreamTechAI/VecShape/blob/d92b1cb522ff1b5979ffd671cdbc343807f21bc4/NOTICE).

Use `direct3d-v3-1.1` for geometry and optional albedo, or `direct3d-v3` for the original geometry model. Supply an aligned mesh to skip VecShape. Matching image and mesh directories are paired by filename stem. Pass a normal or clay image as the second picture, or choose `--model direct3d-v3-1.1-qwen` with `--opt-enhance normal` or `--opt-enhance clay`. Both retain the original RGB for albedo. The editor is off by default.

## Worker API

Run `nextsycl model3d serve direct3d-v3-1.1 --wfe --host 127.0.0.1 --port 8088`. The root page offers the controls available for the loaded model. Check `GET /internal_api/info` for capabilities and option names.

Send JSON to `POST /internal_api/model3d/generate`. Use `image` for one base64 PNG or JPEG, or `images` for an ordered array of RGB, geometry guide and optional albedo reference. Repeat the RGB in the second slot to change only the albedo reference. Pass an aligned OBJ, PLY or GLB as base64 in `mesh` to refine it. Omit `mesh` to run VecShape. The worker returns GLB bytes for `response_format: "glb"`. OBJ and PLY export are CLI features.

For example, run this in a fresh directory containing a synthetic input called `toy.png`. The request uses four steps for a quick geometry check. For texture-only jobs, supply the mesh and set `options.mode` to `texture`.

```bash
base64 -w0 toy.png | jq -Rs '{image: ., resolution: 512, steps: 4, seed: 42, response_format: "glb"}' |
  curl --fail --silent --show-error -H 'Content-Type: application/json' --data-binary @- \
    http://127.0.0.1:8088/internal_api/model3d/generate --output toy.glb
```

## Controls

The default 1.1 cascade runs 512 and 1024. Select 1536 for all three or `--opt-mode single` for one. For 1.0 use `--model direct3d-v3`. A CLI-only `--checkpoint FILE.safetensors` replaces one denoiser at the given resolution, or albedo in texture mode. The engine checks the expected tensor shapes and accepts the model and model.model prefixes. Keep the same variant throughout.

Use `--steps` and `--cfg` globally or `--opt-steps-512`, `--opt-cfg-512` and their 1024 and 1536 equivalents. Defaults are 15 and 4. Further controls are `--opt-time-shift`, `--opt-mc-threshold`, `--opt-clamp-min`, `--opt-clamp-max`, `--opt-max-tokens`, `--faces`, `--opt-no-simplify`, `--keep-background` and `--seed`. VecShape defaults to 50 steps, 4096 latents and guidance 5. Change them with `--opt-vecshape-steps`, `--opt-vecshape-latents` and `--opt-vecshape-cfg`.

Use `--texture` for joint generation or `--opt-mode texture` on a final mesh. Albedo defaults to 15 steps, guidance 2 and shift 2. Set `--opt-texture-steps`, `--opt-texture-cfg`, `--opt-texture-time-shift` or `--texture-image`. The native 1024 checkpoint bakes at 2048–4096. Geometry accepts and writes static OBJ, PLY and GLB. Embedded albedo needs GLB. The native chart packer and nearest-valid-texel fill differ from xatlas and OpenCV. Atlas seams and padding can differ.

## Implementation notes

The encoder normalizes layers 4, 8, 16 and 32 independently. Attention splits the heads equally between ordinary and shifted sparse windows. Each 96-wide head is zero-padded to 128 with a compensating query scale for the oneDNN kernel. Stage weights leave the card between passes. The pixel decoder uses 1024-patch slabs and recomputes modulation to bound scratch space. Admission checks device memory before loading. A smaller patch cap shrinks geometry inside the grid and costs detail. Albedo uses the occupied surface directly.

The host Gaussian generator follows the workspace's CPU stream. The seed controls the noise stream. The image encoders can introduce small numerical differences across runs. Exact vertex or pixel equality across runs or GPU backends is not guaranteed. Qwen streams BF16 text weights and uses FP16 for the denoiser and VAE.

## Arc Pro B70 timings

One 32 GB B70 generated a textured 1,861,580-triangle GLB from a synthetic 512×512 RGBA toy in 116.3 s. VecShape took 66.8 s at its defaults. Geometry used four steps at 512, then albedo used three steps at 1024 and baked a 2048×2048 texture. Refining the resulting mesh with 1.0 at 512 for three steps took 13.8 s. These short sampling runs check integration. More steps and larger grids take longer.

The 1.1 denoiser processed 8,467 conditioned patches/s on a fixed 512-patch input. The measurement includes the pixel decoder and readback. In the source checkout, see `reference/direct3d/README.md` for the reproduction commands, controls and measured errors.
