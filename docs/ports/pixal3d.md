## Pixal3D research report (only read the web, no files changed; the largest download was a 3 MB GGUF header)

**The repo URL had a typo.** The correct one is https://huggingface.co/Aero-Ex/Pixal3D-GGUF. Its README says only "Base Repo: https://github.com/Aero-Ex/ComfyUI-Trellis2-GGUF".

### What Pixal3D is
- "Pixal3D: Pixel-Aligned 3D Generation from Images" by Dong-Yang Li, Wang Zhao, Yuxin Chen, Wenbo Hu, Meng-Hao Guo, Fang-Lue Zhang, Ying Shan and Shi-Min Hu (Tsinghua, Tencent ARC, VUW). It was accepted to SIGGRAPH 2026. MIT licence.
  - Paper: arXiv 2605.10922
  - Code: https://github.com/TencentARC/Pixal3D
  - Weights: https://huggingface.co/TencentARC/Pixal3D
  - Project page: https://ldyang694.github.io/projects/pixal3d/
- **It is built on TRELLIS.2.** The `main` branch is a TRELLIS.2 fork: the package `pixal3d/` is TRELLIS.2's code with the same models, VAEs, samplers and normalisation stats. The `paper` branch is the Direct3D-S2 version. TencentARC/Pixal3D-D holds the Direct3D-S2 weights, which we can ignore.
- **What is new is "proj" conditioning.** Each block keeps TRELLIS.2's global cross-attention, but it only attends to the CLS token plus 4 register tokens. Then `out = cross_attn(x, global) + proj_linear(z_proj[voxel])`.
  - `z_proj` comes from projecting every grid or voxel centre into the image with a pinhole camera (FOV `camera_angle_x`, distance, mesh_scale, a Blender-style front view). The features are then sampled bilinearly with grid_sample from the DINOv3 patch map.
  - Shape and texture stages concatenate two samples, giving 2048 channels: the low-res DINOv3 patches and the same features upsampled by **NAF** (valeoai/NAF, which uses NATTEN neighbourhood attention).
  - The sparse-structure stage uses only the 1024-channel DINOv3 samples.
- **Camera.** By default, FOV comes from MoGe-2 (`Ruicheng/moge-2-vitl`) and distance is solved from it. A manual FOV is allowed.
- **Several views.** A separate set of `_mv` weights exists (`pipeline_mv.json`, `inference_mv.py`). It takes V views, each with its own camera-to-world matrix, projects all of them into the shared grid and **averages** `z_proj`, so the tensor shapes are unchanged. **These multi-view weights are not in Aero-Ex's GGUF repo**; it holds only the single-view weights.

### Every file in Aero-Ex/Pixal3D-GGUF
- **Root:** `pipeline.json` (a `Trellis2ImageTo3DPipeline` config) and `README.md`.
- **Sparse/** (`SparseStructureFlowModel`, 16³ dense):
  - `ss_flow_img_dit_1_3B_64_bf16.gguf`: 2.68 GB
  - `_Q8_0`: 1.43 GB
  - `_Q6_K`: 1.10 GB
  - `_Q5_K_M`: 0.93 GB
  - `_Q4_K_M`: 0.76 GB
- **shape/** (`ElasticSLatFlowModel`, input 32 channels): `slat_flow_img2shape_dit_1_3B_512_bf16` and `..._1024_bf16`, each at the same sizes:
  - BF16: 2.78 GB
  - Q8_0: 1.48 GB
  - Q6_K: 1.14 GB
  - Q5_K_M: 0.96 GB
  - Q4_K_M: 0.78 GB
- **texture/** (input 64 = noise plus shape latent, output 32): `slat_flow_imgshape2tex_dit_1_3B_1024_bf16`, at the same five sizes as shape/.
- **decoder/** (fp16 safetensors, not quantised):
  - `ss_dec_conv3d_16l8_fp16`: 0.148 GB
  - `shape_dec_next_dc_f16c32_fp16` (`FlexiDualGridVaeDecoder`): 0.948 GB
  - `tex_dec_next_dc_f16c32_fp16` (`SparseUnetVaeDecoder`, 6 PBR channels): 0.948 GB
- Every model has a `.json` config next to it.

**The "5 entries" are most likely the five quant levels** (BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M), which is exactly the node's `model_format` dropdown. One run actually needs the 4 flow models and the 3 decoders, plus these helpers that are not in the repo:
- DINOv3 ViT-L/16 (`facebook/dinov3-vitl16-pretrain-lvd1689m`)
- NAF (`naf_release.pth`)
- MoGe-2 ViT-L
- BiRefNet (RMBG-2.0)

**GGUF format.** The header says arch "flux" (the ComfyUI-GGUF convention), with PyTorch state_dict tensor names such as `blocks.N.cross_attn.cross_attn_block.to_kv` and `blocks.N.cross_attn.proj_linear.weight [2048→1536]`. In the Q4_K_M file there are 700 tensors: 244 Q4_K, 121 F16 (input layer, RMS-norm gammas) and 335 F32 (biases, modulation).

### Pipeline (`1536_cascade` by default, `1024_cascade` in low-VRAM mode)
1. Remove the background (BiRefNet). Run MoGe-2 for FOV and distance.
2. **Sparse structure.** A dense DiT on 16³ tokens: 30 blocks, width 1536, 12 heads, MLP 8192, RoPE, QK RMS-norm, shared adaLN. Then a conv3d decoder gives 64³ occupancy. Conditioning uses DINOv3 at 512 px.
3. **Shape at 512.** A sparse DiT, conditioned on DINOv3 512 px plus NAF upsampled to 512 on a 32³ grid.
4. The shape decoder's `upsample` gives high-res coordinates, which are re-quantised to res/16 under `max_num_tokens` (49152). The resolution steps down by 128 until the token count fits.
5. **Shape at 1024 or 1536.** Conditioned on DINOv3 at 1024 px plus NAF at 512.
6. **Texture at 1024.** Conditioned on DINOv3 at 1024 px plus NAF at 1024.
7. Decode with FlexiDualGrid to get the mesh, and with the sparse UNet to get PBR voxels. `o_voxel.postprocess.to_glb` then remeshes, decimates to 1M faces, UV-unwraps and bakes a 4096 texture.

**Default sampler settings** (FlowEuler with guidance interval, 12 steps each, sigma_min 1e-5):

| Stage | CFG | Rescale | Interval | rescale_t |
|---|---|---|---|---|
| Sparse structure | 7.5 | 0.7 | [0.6, 1] | 5 |
| Shape | 7.5 | 0.5 | [0.6, 1] | 3 |
| Texture | 1.0 | 0 | [0.6, 0.9] | 3 |

- Seed 42. The negative condition is all zeros for both the global and proj parts.

### What it shares with TRELLIS.2
Nearly everything carries over from a TRELLIS.2 port:
- The decoders are identical files. Pixal3D's README links them to TRELLIS.2.
- The DiT block layout, ElasticSLatFlow, RoPE, adaLN, sampler, normalisation stats, cascade and token-budget logic, and the GLB postprocess are all TRELLIS.2's.

What is new for us to build:
- A `proj_linear` per block (2048 or 1024 → 1536, plus an add after cross-attention).
- The projection grid and grid_sample step.
- Switching the image encoder from DINOv2 to DINOv3, with global context of only CLS plus 4 registers.
- **NAF**, which is a guided neighbourhood-attention upsampler. ComfyUI's fallback mode skips it, at some cost in quality.
- MoGe-2, or a manual FOV instead.

### The ComfyUI node pack and how it loads GGUF
- **Aero-Ex/ComfyUI-Trellis2-GGUF:** `Trellis2LoadModel_GGUF` has `modelname` set to "TRELLIS.2-4B" or "Pixal3D-GGUF" (the latter sets `isPixal3D`, the repo and the folder map in `model_manager.py`).
  - Other nodes: `...ImageCondGenerator`, `SparseGenerator`, `ShapeCascadeGenerator`, `TextureSlatGenerator`, `DecodeLatents`, `MeshWithVoxelMultiViewGenerator`.
  - The multi-view node takes front, back, left and right images with a `blend_temperature`. That is Aero-Ex's own blending, not the official `_mv` weights.
  - Loading goes through `gguf` plus ComfyUI-GGUF's ops/dequant, or `utils/gguf_utils.py` as a fallback; both dequantise on the fly. It runs MoGe and NAF through `torch.hub`.
- **Other ComfyUI routes:**
  - The official community node (bf16, with NATTEN/NAF modes): https://github.com/Saganaki22/Pixal3D-ComfyUI
  - ComfyUI's built-in route (`pixal3d_bf16` / `int8`, `dino_v3_L_naf`, `trellis_2_*_vae`): https://huggingface.co/Comfy-Org/Pixal3D
- **A port with no PyTorch already exists:** https://github.com/mousebar01/Pixal3D.cpp, with weights at https://huggingface.co/mousebar01/Pixal3D.cpp-GGUF (F16 packs for both the base and multi-view flows). It is a useful second reference for us.

### Hard ops
- Sparse submanifold 3D conv (`flex_gemm`/spconv) in the ConvNeXt-3D decoder blocks.
- Channel-to-space subdivision (`SparseResBlockC2S3d`).
- Variable-length full attention over up to about 49k tokens, with 3D RoPE.
- FlexiDualGrid mesh extraction.
- NATTEN 2D neighbourhood attention (in NAF).
- grid_sample.
- The postprocess uses cumesh/o_voxel for remesh, decimation and UV, plus nvdiffrast rasterisation for texture baking. These are all CUDA-only today.

### VRAM and runtime
- Each flow model is 1.3B parameters; together the four bf16 flows are about 22 GB.
- The official low-VRAM mode offloads stage by stage. Saganaki reports 12 GB cards hitting out-of-memory unless they use `hybrid_low_vram` or a smaller NAF size.
- I found no published runtime figures. Expect TRELLIS.2-class times, with about 1.3× the token cost at 1536.

### Python reference path for parity dumps
Use TencentARC/Pixal3D `inference.py --image X --fov <rad> --seed 42` with `ATTN_BACKEND=sdpa`, and pass `--fov` so MoGe is out of the loop.
- Hook points:
  - `DinoV3ProjFeatureExtractor.forward` for `z_global` and `z_proj`
  - each `sampler.sample` call
  - `shape_slat_decoder.upsample`
  - `decode_latent`
- For multi-view, use `inference_mv.py` with `pipeline_mv.json`.
- Aero-Ex's `trellis2_gguf/` package reproduces the quantised path.
## The options beside the port (2026-12-24)

ComfyUI's Pixal3D tutorial runs four things the first port left out. Each is now an option; a request that sets none of
them runs exactly as before (the same code path: one view, the low-res features twice, the manual or default field of
view). Since 2026-12-24 the cascade re-quantizes Pixal3D's way (`cascade_coords_pixal`) at 1024 too. Their files are the card's `optional_files`
(`nextsycl models pull pixal3d --optional`), under `pixal3d-opt/` in a models folder.

| option | what it is | file (licence) |
|---|---|---|
| `--opt-naf` | NAF, the image-guided upsampler the shape and texture stages were trained on (`naf.rs`, `kernels/model3d/trellis2/naf.cpp`) | `naf/naf_release.pth`, 2.7 MB (valeoai/NAF, Apache-2.0) |
| `--opt-fov auto` | MoGe-2 ViT-L estimates the field of view, as inference.py does (`moge.rs`) | `moge2/model.pt`, 1.3 GB (microsoft/moge-2-vitl, **CC BY-NC-SA 4.0, non-commercial**) |
| `--opt-multiview views` / `N` | the official multi-view flows: several views, or a turnaround sheet of N panels (`pixal.rs`: `split_views`, `prepare_views`, `Conds::views`) | `mv/ckpts/*_mv.safetensors`, 4 files, 22 GB (TencentARC/Pixal3D, MIT; float32 in the file, half on the card; Q8_0 GGUFs as an opt-in, below) |
| `resolution: 1536` | Pixal3D's 1536 cascade (Pixal3D's re-quantization, `cascade_coords_pixal`, as the 1024 default since 2026-12-24) | none |

**Upstream code.** NAF is not ComfyUI's: Pixal3D's `DinoV3ProjFeatureExtractor` loads it with
`torch.hub.load("valeoai/NAF", "naf")`, and valeoai/NAF (Apache-2.0, at 37f2dfc) defines it - an image encoder (two
branches of a 1x1 / 3x3 reflect-padded conv and two GroupNorm-SiLU-conv blocks, 128 channels each), the encoder pooled
to the output size and given DINOv3's axial rotary embedding (4 heads of 64: the queries), the keys the queries pooled
to the patch grid, the values the DINOv3 patches (4 heads of 256), and NATTEN's 9 x 9 neighbourhood attention with the
upsampling factor as its dilation. With keys and values resized nearest-exact from the grid, that attention is: each
output pixel attends to the 9 x 9 grid cells of NATTEN's window around its cell (shifted to stay inside). Our SYCL
kernel (`naf_sample`) evaluates it only at the bilinear corners of the points Pixal3D samples - the map (up to 1024 x
1024 x 1024 floats) is never made. The reference computes the attention by that definition, checked against NATTEN
0.21.7's own flex backend (`ref_opts.py natten-selftest`: 7e-7). MoGe-2 is microsoft/MoGe's v2 model (DINOv2 ViT-L/14
with its 37 x 37 position embedding resized bicubically by (60 + 0.1) / 37, four layers projected and summed, the
ConvStack neck and the points and mask heads, the focal from `recover_focal_shift`'s problem - solved here to
convergence). Nothing is taken from ComfyUI.

**Multi-view.** `DinoV3ProjMultiViewFeatureExtractor` projects the grid through each view's `calc_mat = F inv(C_0)
C_i`; with every camera the front camera turned about z by its azimuth (as the example rig is), that is the front
projection of the grid turned back by the azimuth (`Camera::azimuth`). Each view's projected features (both halves) and
global tokens are averaged ("average" fusion). Views keep their RGBA through the resize and are premultiplied in
float32 after it (inference_mv.py's `to_cond_tensor`). The views we make: a sheet's equal panels left to right, or the
request's pictures with their sides (front 0, left 90 - the object's left side -, back 180, right 270, or degrees;
`--opt-azimuths` overrides), each cut out (BiRefNet when opaque) and squared around its alpha box at the views' common
scale (the object's height being the same in every view, a view's square is 1.1 x max(its height, each view's width at
its height)); one field of view for all, the distance from it as for one picture. The first view is the main one.

**Several views and NAF** (2027-01-01). Upstream's inference_mv.py always runs NAF, and the multi-view parity runs below
had it on. Our default has it off again after one day on. On, it halves the drift of the colours (the table), which the
matching below now takes care of better; but its features are right to the pixel, and the views people send are drawn one by
one and do not agree to the pixel: averaged, a teapot's blue flowers came out as one smear and its round body in facets, a
bonsai lost its bark, on both cards and with the same seed; off, they are crisp. For photos or renders of one object turn
it on (`--opt-naf`). (The same seed gives another shape on the B70 and the B65: small differences in the arithmetic grow.)

The paint's median hue against the four pictures', before any matching, in degrees:

| a pickup from 4 views, fov 20, B65 | pictures | without NAF | with NAF |
|---|---:|---:|---:|
| teal, seed 42 | 188 | 200 (+12) | 186 (-2) |
| teal, seed 7 | 188 | 196 (+8) | 190 (+2) |
| the same pictures turned violet, seed 42 | 279 | 261 (-18) | 270 (-9) |
| the same pictures turned red, seed 42 | 358 | 5 (+7) | 6 (+8) |

**The black patches** (fixed 2027-01-01). A thin shell wound the same way on both skins was one chart of the atlas, and
both skins lay on the same texels: the later one's were written last, so the pickup's black inside showed on its roof and
a door (13% of that atlas' texels were claimed by surfaces more than 1.5 voxels apart; over 99% of the black seen on the
roof and the door was there). `tools::unwrap` now cuts a chart where it would lie on itself by more than a texel's width
(`flatten`), for every 3D model that makes an atlas with it.

**The colours matched to the pictures** (since 2027-01-01; `--opt-raw-colours` for the model's own). The flows see the
pictures through DINOv3, which holds colours only roughly (upstream has a second extractor with a VAE for them, and ships
no weights for it): brass came out copper, a blue tabard violet. Our cameras say where each texel is in each picture, so the
bake sets the texels a picture shows against its pixels, patch by patch (64 pixels of 512): in each patch the made paints are
matched to the pictured ones, the likest first, as far as there is of each, and a made paint moves to the one it went to most
over all patches, the texels no picture shows too (`colour.rs`; Oklab, chroma over lightness; the lightness only rises, a
paint's light and dark parts together). Not texel against pixel (the first version, live for an hour): a pattern is rarely
just where the picture has it, and a teapot's blue flowers fell on white and went grey, a bonsai's needles and soil to one
flat mean. The hue's median error from four views without NAF, before -> after: bonsai 15 -> 1 degrees,
lantern 21 -> 2, knight 12 -> 1, teal pickup 24 -> 0, teapot 3 -> 1. It works with one picture as well; the bake takes as
long as before within its noise (1.2-3.1 s).

**The pictures' fine detail on the surface** (since 2027-01-02; `--opt-raw-detail` for the model's own). The texture flow
draws on a grid of a few voxels: a face came out blurred, an emblem in pieces, brick as stripes. The mesh follows the
pictures to a few pixels, so each texel a picture shows plainly takes what the picture has there (`detail.rs`): seen no
flatter than about 70 degrees, 4 to 20 pixels (of 1024) inside the outline, nothing before it and nothing standing out
before it within 8 pixels (a railing was printed on the wall behind). Of two pictures the plainer has nearly all the say.
The light stays the model's, so neither a picture's shade nor its seam with the next one shows: what the two differ by in
the broad around a place is taken off, paint by paint (white against white, blue against blue: taken all together, the
flower the model had painted beside the picture's lay about it as a haze). Only the light: its tint came along at first, and a
knight's brown hair went the grey the model had it. It reaches 16-60% of the texture (the rest is inside, above, below, or hidden), 9% from one
picture of a knight, and the whole bake stays at 1.7-2.8 s. What no picture shows (the tops and undersides of four
views from around) keeps the model's drawing, but for its black patches (`unseen.rs`): the flow often leaves black what it
knows nothing of (a porch roof, the slab it put under a house), and a patch none of which a picture shows dark is filled
from the surface around it, except what faces down. A tyre a picture shows black stays black, its hidden top too.

**The mesh before the texture** (2027-01-01), three faults of `tools::*` that showed as dark triangles on faces, TRELLIS.2's
too:

- The decoded surface's pinholes were not filled (the reference does, up to 0.03 around), and the decimation stretched
  them to the size of its largest triangles: `tools::fill_holes`, 2,300-3,500 a mesh, before the decimation.
- The decimation let nothing go where two skins had run together (the link condition): asked for 40,000 triangles of the
  knight it stopped at 220,000, and at 300,000 the clean parts paid - a face of a few large triangles, vertices up to 19
  voxels off the surface. The condition is not asked of such tangles now: 40,000 is 40,000, and at 300,000 the worst vertex
  is 2.5 voxels off, the surface kept twice as well (mean 0.24 -> 0.13 voxels, the 99th percentile 1.6 -> 0.8).
- The bake looked for a texel's colour along its corners' mean normal; where two skins share corners those cancel, and an
  inner skin a voxel under the outer one showed its dark. Each texel now takes the side it is seen from (`outward`, 14
  looks from outside).

**Both sides drawn** (since 2027-01-01). The mesh is cut from the voxels with open sheets and parts wound inward (10-58%
of what is seen of a pickup), and the GLB said `doubleSided: false`: a viewer that hides back faces showed holes. It says
true now, TRELLIS.2's too, unless `--opt-remesh` closed the surface - as upstream's export does.

**`--opt-fov auto` with several views** (since 2026-12-24). Upstream defines no estimate for this: inference_mv.py reads
each view's `camera_angle_x` from transforms.json (per frame, else the file's) and never runs MoGe-2. Our views share one
camera (one field of view, the distance from it, each view squared at the common scale), so MoGe-2 estimates every
prepared view and the run takes the **median** of the estimates (the mean of the middle two for an even count): every
view counts, and one view MoGe-2 reads poorly (a back view with little to go on) cannot move it far. The log has each
view's estimate. On the upstream example's 4 views (rendered at 20 degrees): 28.73, 25.50, 27.45, 26.05 -> 26.75 degrees
(MoGe-2 reads these narrow renders a little wide; the main view alone gave 28.73). One picture is unchanged (the
helmet: 32.37 degrees, as before).

**The multi-view flows as Q8_0** (since 2026-12-24). TencentARC ships them as float32 safetensors (5.4-5.5 GB each);
converted to half at every load, the four took 23 s of a warm sheet run (6-10 s each cold). `nextsycl model3d flow-q8
IN.safetensors OUT.gguf` (`q8.rs`, no GPU, 6-12 s a file) stores them the way Aero-Ex stores the single-view flows -
ComfyUI-GGUF's layout (arch "flux", the original tensor names), every matrix Q8_0 (ggml's `quantize_row_q8_0_ref`: d =
max|x| / 127 in half, values rounded half away from zero; a matrix with rows too narrow for 32-value blocks reshaped to
rows of 256, its shape in `comfy.gguf.orig_shape.<name>`), the rest float32 (the gammas exact, where Aero-Ex's have half;
the structure flow's complex `rope_phases` buffer left out: the engine computes it). 245 matrices Q8_0 and 455 tensors
float32 a file, as Aero-Ex's 245 / 456; deterministic (a second conversion has the same SHA-256). **The card does not use them:
by the user's decision (2026-12-24) the multi-view flows run at full precision** (the float32 files, half on the card).
To run them as Q8_0, make the four GGUFs and set `NS_M3D_PX_<ROLE>` (docs/environment.md) on the entry.

**The multi-view flows stored in half** (since 2027-01-02, from nextcuda's port). `nextsycl model3d flow-f16 IN.safetensors
OUT.gguf` (no GPU, 4-6 s a file) keeps the 242 matrices in half, what the card holds of them anyway, and the other 458
tensors in float32: 11.1 GB instead of 22.0. Checked value by value against the float32 files rounded by numpy: none
differs; the knight's GLB has the same bytes from either (B70). A flow loads in 0.4 s instead of 7, a run of four views
takes 24 to 32 s instead of 46 to 52. The card makes and uses them (`local`); the float32 files may be deleted then, and
`pull --optional` leaves them out where the half ones are. The teapot's GLB differs between two runs on one card whichever
files it has: the flows' sums vary in their last bits, 10 of 2.1 million voxels.

| the `_mv` flows, first calls on the reference's conditions (`--stages mv`, B65) | float32 as half | Q8_0 |
|---|---:|---:|
| sparse structure (call 0 / call 1) | 5.5e-4 / 2.8e-4 | 9.0e-3 / 9.1e-3 |
| shape 512 | 4.5e-4 / 3.5e-4 | 1.4e-2 / 1.2e-2 |
| shape 1024 | 4.5e-4 / 4.5e-4 | 1.4e-2 / 1.3e-2 |
| texture | 5.4e-4 / 3.6e-4 | 1.2e-2 / 9.4e-3 |

The Q8_0 rows are Q8_0 itself (32-value blocks with an amax scale: ~0.5% a weight, ~1% after 30 blocks, cosine
0.9999), the class of every single-view Pixal3D and TRELLIS.2 flow this engine runs (Aero-Ex's Q8_0; their references
were dequantized from the same files, hence 4e-4 there). On the example sheet (fov 20, seed 42) the structure stage keeps
3677 of the half path's 3714 voxels (1%), then 14496 / 14613 tokens at 1024.

| B65, `--opt-multiview 4`, the example sheet, fov 20, seed 42 (each run's files in the page cache) | float32 as half | Q8_0 |
|---|---:|---:|
| the four flows' loads | 3.3 + 5.0 + 7.8 + 6.5 = 22.6 s | 1.6 + 0.7 + 0.2 + 0.3 = 2.9 s |
| their sampling (structure, upsample, shape, texture flows) | 4.2 + 3.8 + 22.4 + 13.2 = 43.5 s | 4.6 + 4.1 + 22.5 + 13.3 = 44.5 s (Q8_0 expanded to half before each product) |
| total | 77.1 s | **56.3 s** |
| a flow on the card / the run's peak (every process) | 2.6 GiB / 4.6 GiB | 1.5 GiB / 4.4 GiB |

**Parity** (`reference/pixal3d/ref_opts.py`, the official modules on the CPU in float32; `nextsycl model3d check DIR
--model pixal3d --stages naf|mv|moge|pxcascade`, B65):

- NAF on the helmet: the encoder 8.2e-7 (512) / 2.2e-6 (1024, pooled to 512 and not), NAF's map at 52 probe pixels
  1.0-1.1e-4, each stage's NAF half 2.3e-4 (the whole condition 2.4-2.7e-4: DINOv3's own 2-3e-4), the flows' first
  calls on the reference's NAF conditions 3.5-6.0e-4.
- Multi-view on the upstream example (assets/mv_images/example: 4 views, fov 20 degrees, cameras from transforms.json,
  NAF on): the averaged global tokens 2.3-3.6e-4, the conditions 2.1-3.1e-4, the four `_mv` flows' first calls
  2.8-5.6e-4.
- MoGe-2 on the helmet's prepared picture: the antialiased resize 3.7e-6, the encoder's features 3.7e-4, the points
  map 3.3e-4, the mask 1.2e-4 (no pixel on the other side of 0.5); the field of view 32.368 degrees against the
  reference's 32.363 (its float16 autocast on CUDA aside; this solver on the reference's own maps gives its 32.363).
- The 1536 cascade's re-quantization on the TRELLIS.2 helmet's upsampled coordinates: the same 41379 voxels at 1408
  (1536 passes the 49152 budget), and with a budget of 30000 the same 26234 at 1152.
- The default path is unchanged: `--stages pixal` on the October dumps gives the same numbers (flows <= 4.4e-4).

**B65** (the helmet, seed 42, the card's peak with every process; the flash-attention library, models loaded stage by
stage):

| run | total | where the time differs | peak |
|---|---:|---|---:|
| default (1024 cascade, 2331 / 11074 tokens) | 41.2 s | | 4.7 GiB |
| `--opt-naf` | 42.2 s | the encoders +0.9 s (DINO stage 0.75 -> 1.62 s); the sampling is lost in the noise | 4.8 GiB |
| `--opt-fov auto` (32.37 degrees) | 46.4 s | MoGe-2 2.3 s with its load; another shape (2535 / 11975 tokens) | 5.3 GiB |
| `--opt-multiview 4`, the example sheet, fov 20 (3714 / 15189 tokens) | 83.2 s | 28 s of it loading the four float32 flows (converted to half) | 4.7 GiB |
| `--opt-multiview views` + `--opt-naf`, the same 4 views | 90.8 s | as above | 4.6 GiB |
| the sheet again, 2026-12-24 (the 1024 cascade's new re-quantization: 3714 / 14613), float32 flows / Q8_0 GGUFs | 77.1 / 56.3 s | the loads 22.6 / 2.9 s (above) | 4.6 / 4.4 GiB |
| the 4 views + `--opt-naf` + `--opt-fov auto` (26.75 degrees, the views' median; Q8_0) | 64.0 s | MoGe-2 over 4 views 4.8 s with its load; 3479 / 13875 tokens | 4.3 GiB |
| `resolution: 1536` (27837 tokens at 1536) | 121.2 s | the second shape pass 62.9 s (attention 42.5 s) and the texture 37.0 s at 27837 tokens | 10.1 GiB |

The 1536 cascade fits the B65 (32 GiB) with 22 GiB to spare; at the budget's 49151 tokens the attention alone is about
3x the helmet's (quadratic), the peak still far under the card.

**What is left.** The multi-view flows run at full precision, half on the card: the user chose that over Q8_0
(2026-12-24); stored in half they load as fast. The 1024 cascade used TRELLIS.2's re-quantization (`trunc((c + 0.5) / 512 * res / 16)`) until 2026-12-24;
by the user's decision it now rounds to `res / 16 - 1` steps as Pixal3D's pipeline does, like the 1536 option
(TRELLIS.2 itself keeps its own). Per-view fields of view (upstream's transforms.json can give each frame its own) are
not taken: one field of view for every view.

## The atlas: nothing edge-on, and twice the texels

A chart grows while each triangle stays within 60 degrees of the chart's direction so far, and that direction turns with
it round a belly: laid flat on its final plane, a chart's far end could be seen nearly from the side. A teapot's flower
had a strip with 86 to 289 texels a unit across where there are 1,050 along, a texel a row: streaks. Which shapes it
struck was luck (the same seed's teapot on the other card was whole). Such a side is now cut off into a chart of its own
(`crates/mesh` uv.rs `flatten`), judged by the surface about a triangle too, so a wrinkle does not shred a chart.

Charts are then swung onto their neighbours along shared edges and packed by their outline, no longer in shelves of
boxes (`pack.rs`, from the platform's uvremap, made quick for tens of thousands of charts). Ten models of 300,000
triangles, a 2048 atlas, before -> after:

| model | surface at under 1/5 of its texels | texels a unit | atlas covered | time (workstation) |
|---|---|---|---|---|
| teapot, the streaked one | 2.01% -> 0.00% | 1,010 -> 1,467 | 25% -> 55% | 0.6 -> 1.8 s |
| knight | 0.11% -> 0.06% | 654 -> 1,033 | 14% -> 37% | 0.9 -> 4.8 s |
| house | 0.03% -> 0.00% | 669 -> 1,011 | 27% -> 63% | 0.6 -> 2.5 s |
| truck | 0.05% -> 0.01% | 668 -> 914 | 28% -> 53% | 0.7 -> 4.0 s |
| bonsai | 0.03% -> 0.02% | 379 -> 618 | - | 0.7 -> 4.0 s |

Every engine that makes an atlas here has it (TRELLIS.2, Pixal3D, the re-UV of `model3d`).
