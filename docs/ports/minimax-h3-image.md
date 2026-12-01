# MiniMax-H3-Image (image/h3image)

MiniMax's image model (MiniMaxAI/MiniMax-H3-Image, released 2026-11-10) as the GGUF files of Hearthscale
(Hearthscale/MiniMax-H3-Image-GGUF @ 167c5e18 for Q3_K_M / Q4_K_M / Q5_K_M, @ 2cd99b1e for Q8_0, converted by
stable-diffusion.cpp master-1088 from Comfy-Org's pruned bf16 file) and Comfy-Org's own int8 ConvRot file
(Comfy-Org/MiniMax-H3-Image @ 892de7cb). Text to image and edits, 1 to 16 MP, 6 steps, cfg 1, Euler on the model's own
grid. The reference is ComfyUI (comfyanonymous/ComfyUI dba377b9: `comfy/ldm/minimax/model.py` MiniMaxH3ImageModel,
FinalLayer and `_pdd_head`; `sampling.py`; `vae.py` MiniMaxH3ImageVAE; `comfy_extras/nodes_minimax_h3.py`
MiniMaxH3ImageConditioning) and stable-diffusion.cpp 32d516c (the "minimax-h3-image" schedule), read, not run;
`reference/h3-image/ref.py` writes it out in torch on the CPU in float32 from the bf16 file.

## What it is, and what was reused

The checkpoint is MiniMax H3's 50-block denoiser (5,376 wide, 56 heads, the 2-block token refiner, the same AdaLN
timestep-curve tables, the same packed layout and rotations) with three differences: **no audio stream**
(`audio_patch_proj` / `audio_out` gone), **a bank of six output heads** (`video_out` is [6 x 96, 5376]: head 0 a full
head, heads 1-5 offsets distilled on the grid 1, 0.9675, 0.8875, 0.75, 0.5328, 0.2320, 0 - a step adds the heads of the
grid intervals it spans, weighted by their share), and **its own VAE decoder** (a 2D ViT: 24 blocks, 1,024 wide, 16
heads, rotation on half of each head over height and width; the file also carries H3's conv encoder but no latent
statistics - H3's are used). The text encoder is H3's own (Qwen3-VL 32B cut to 50 layers, the hidden state after
layer 50), presented as written; an edit shows each picture as `"Picture i: "` + its vision block.

So the engine is P-H3-Image's shape on H3's foundation (`crates/h3`), reused unchanged where it matches:

- `dit::Blocks` (the 50 blocks, int8 or k-quant expand-then-bf16 products), `TextRefiner`, `layout::Layout` /
  `Timesteps` (audio length 0), `jobs::encode_pieces` (the streamed 32B text encoder + the vision tower),
  `venc::VideoEncoder` (the edit's latents), the noise generator. The draft's own block stack (`stack.rs`, 826 lines)
  and host k-quant decoder (`weights.rs`) were dropped in favour of these.
- New in `image/h3image`: `net.rs` (the no-audio sequence, the head bank, the final layer, Euler as ComfyUI's
  sample_euler), `vae.rs` (the 2D decoder: P-H3-Image's decoder code adapted, ComfyUI's tiling that blends each tile
  with its neighbours as already blended), `lib.rs` (the image contract, sizes, edits), `check.rs`.
- Additive in `crates/h3`: **Q3_K** (`kquant.rs`). A Q3_K block (d, sixteen 6-bit scales s, values q in -4..3:
  d (s - 32) q) is exactly a Q6_K block with the same d, int8 scales s - 32 and 6-bit values q + 32; the GGUF reader
  transcodes Q3_K matrices to Q6_K as it reads them (bit-for-bit the same floats, unit-tested), so the shared Q6_K
  expansion serves them - no kernel touched, at Q6_K's size on the card. And `venc` takes H3's latent statistics when a
  VAE file has none.
- Silo `kernels/image/h3image/silo` (`dist/silo/libnextsycl-h3image.so`): P-H3-Image's attention silo copied with its
  own symbols (SageAttention's preparation passes rewritten to stream; Sage from 1,024 tokens).

## Parity (reference: ref.py, the bf16 file in float32 on the CPU; 576 x 384, seed 3, 6 steps)

The prompt's conditioning comes from the engine's text encoder (`check --stages te`, then the reference reads it): the
text encoder is the video engine's, checked in its own port. Each step is fed the reference's own latents
(teacher-forced), so a step's error is its own. B70.

| Stage | int8 ConvRot | Q8_0 | Q5_K_M | Q4_K_M | Q3_K_M (as Q6_K) |
|---|---|---|---|---|---|
| refined text | 5.8e-3 | 7.2e-3 | 3.0e-2 | 5.8e-2 | 1.2e-1 |
| stream after block 49, step 0 | 5.4e-2 | 4.3e-2 | 1.1e-1 | 1.9e-1 | 3.2e-1 |
| velocity, steps 0 .. 5 | 1.9e-2 - 5.9e-2 | 2.1e-2 - 5.3e-2 | 5.6e-2 - 1.2e-1 | 9.2e-2 - 1.3e-1 | 1.6e-1 - 2.5e-1 |
| velocity cosine, worst | 0.99825 | 0.99860 | 0.99330 | 0.99104 | 0.96938 |
| final latents, 6 steps from the reference's noise | 1.4e-1 | 1.4e-1 | 2.5e-1 | 4.2e-1 | 5.5e-1 |

- Positions, table rows, noise (torch's draws), the heads' weights each step: exact.
- VAE decoder (fp16 file, half products, float32 stream) on the reference's final latents: 2.1e-4 relative, 98.95 % of
  the bytes equal, 100 % within 1.
- The error falls with the bits as it should (Q3 > Q4 > Q5 > Q8 ~ int8); int8's step-0 velocity (1.9e-2) is P-H3-Image's
  int8 figure (2.9e-2). The 6-step end latents differ more than P-H3-Image's 8-step run did (the 576 x 384 test is far
  from the model's 4 MP and its steps are long): judge by the per-step numbers, as for H3.
- The silo's Sage forced onto the 237-token test (NS_H3I_SAGE_MIN_S=64): int8 velocities 3.5e-2 - 7.3e-2 (oneDNN's bf16
  attention 1.9e-2 - 5.9e-2) - Sage's int8 q / k cost, as in P-H3-Image; real sizes (>= 1,024 tokens) run it.
- An edit (`image edit`, one of our own renders, Q4_K_M, 1536 x 1024): the picture is kept and changed as asked (a
  scarf added). Not checked against the reference (ref.py has no edit stage).

## Speed

`image gen --local`, the second picture of a request (n = 2: no text encoder), 6 steps; "steps" is the 6 denoiser
steps, "all" adds the refiner (0.1 - 0.2 s) and the VAE decode. The text encoder (Qwen3-VL 32B Q4_K_M streamed from
pinned host memory) adds 1.8 - 2.8 s for a short prompt once the process has it pinned (12 s for the very first,
reading the file); an edit adds the vision tower and its long prompt (1,559 tokens: 26.6 s the first time) and the
picture's latents (5.2 s). Card memory: the front door's per-card reading, sampled each second (peak).

**Before / after the silo** (B70, 6 steps, seconds):

| | Q4_K_M before | Q4_K_M after | int8 before | int8 after |
|---|---|---|---|---|
| 1024 x 1024 (1 MP) | 3.85 | 3.72 | 1.95 | 1.84 |
| 2048 x 2048 (4 MP) | 11.46 | 10.52 | 7.50 | 6.54 |
| 2912 x 2912 (8.5 MP) | 23.96 | 22.27 | 16.39 | 14.57 |
| 4096 x 4096 (16.8 MP) | 53.57 | 50.27 | 39.32 | 35.77 |

**Now, by card and file** (steps / all, seconds; peak card memory GiB at 16 MP):

| | B70 Q4_K_M | B70 int8 | B65 Q4_K_M | B65 int8 | B70 Q5_K_M | B70 Q8_0 | B70 Q3_K_M |
|---|---|---|---|---|---|---|---|
| 1 MP | 3.72 / 3.9 | 1.84 / 2.1 | 5.45 / 5.7 | 2.75 / 3.1 | - | - | - |
| 4 MP | 10.52 / 11.0 | 6.54 / 7.2 | 15.88 / 16.6 | 9.94 / 10.8 | 10.58 / 11.1 | 10.83 / 11.4 | 10.66 / 11.2 |
| 8.5 MP | 22.27 / 23.2 | 14.57 / 15.6 | 34.63 / 35.9 | 22.34 / 23.7 | - | - | - |
| 16.8 MP | 50.27 / 52.0 | 35.77 / 37.6 | 79.01 / 81.4 | 55.32 / 57.8 | 50.36 / 52.3 | 50.58 / 52.3 | 50.08 / 52.0 |
| card, 16 MP | 14.4 | 21.7 | 14.4 | 21.7 | 16.5 | 22.9 | 18.8 |

Where the time goes:

- Every GGUF runs at the same speed (4 MP 10.5 - 10.8 s, 16 MP 50.1 - 50.6 s): each matrix is expanded to bf16 and
  multiplied at the 16-bit rate; the expansion is a few percent. A GGUF's size buys memory, not speed. The int8 file is
  1.4 - 2x faster (int8 products) and as close to bf16 as Q8_0.
- Attention grows with the square of the tokens (4,096 at 4 MP, 16,384 at 16 MP): from 8.5 to 16.8 MP the steps take
  2.3 - 2.5x for 2x the pixels. The silo's Sage passes saved 6 - 13 % a picture.
- The decoder: 0.09 s at 1 MP, 1.6 s (B70) / 2.3 s (B65) at 16 MP (441 tiles); the refiner, reloaded per picture,
  0.1 - 0.2 s.
- Against P-H3-Image's int8 path (the baseline asked for: 8 MP, B70 22 s): MiniMax-H3-Image int8 at 8.5 MP is 15.6 s on
  the B70 (6 steps against P-H3-Image's 8: the same per step, ~2.4 s), 23.7 s on the B65 (P-H3-Image's B65 8 MP: 34 s).

## Second pass: performance (2026-11-11)

The tables above are the first pass. This pass measured where a step goes, then tried each lever and kept only what
won. Same machine, `image gen --local`, the second picture of n = 2, 6 steps, B70 = card 0, B65 = card 1; "steps" is the
6 denoiser steps alone; the refiner and decode are listed apart.

### Where a step goes (NS_H3I_PROFILE, Q4_K_M, B70)

The new profile drains the queue after each stage of each block (so it runs a few percent slow), and the silo's Sage
reports its own phases:

| stage, ms per step (share) | 1 MP (1,074 tokens) | 16.8 MP (16,434 tokens) |
|---|---|---|
| qkv product (expansion + GEMM) | 152 (27 %) | 1,433 (17 %) |
| attention | 32 (6 %) | 2,846 (34 %) |
| out product | 48 (8 %) | 472 (6 %) |
| fc1 product | 192 (34 %) | 1,879 (23 %) |
| swiglu + fc2 product | 109 (19 %) | 1,111 (13 %) |
| norms, rope, gates | 35 (6 %) | 523 (6 %) |
| patch embed, head | 3 (1 %) | 21 (0 %) |
| total | 570 | 8,284 |

- The k-quant expansion alone (one block's four matrices, synthetic blocks): the shared kernels' Q4_K 2.00 ms, the silo's
  1.05 ms - 100 against 53 ms a step.
- Sage at 16.8 MP, 50 calls: preparation 165 ms, the ARK kernel 2,630 ms (147 TFLOPS counted as 4 S^2 D H), the result's
  conversion 46 ms. The kernel is 92 % of attention; the passes around it are 2.5 % of a step.
- The bf16 GEMM is already near the card's rate: oneDNN measured alone on the B70 (dqbench, bf16 x bf16, [N, K]
  weights) 163 - 176 TFLOPS from 4,096 rows up, 112 - 170 at 1,074 rows; the 8,192-row chunks of the shared nsd_linear
  cost +2.4 ms a block at 16,434 rows (qkv 2 x 11.63 + 0.26 ms against 21.86 in one product).

### What was tried

| change | measured | kept |
|---|---|---|
| silo expansion of Q4_K / Q5_K / Q8_0 (16 values a work-item from 16-byte loads; bit-exact: `check --stages expand`, 0 of 2,312,110,080 values differ for each file) | 53 against 100 ms a step alone; a picture, Q4_K_M B70 against the shared expansion the same day (NS_H3I_SILO_EXPAND=0): 1 MP 3.68 against 3.73 s, 4 MP 10.44 against 10.58, 16.8 MP 50.17 against 50.33 | yes (small, exact) |
| Q3_K read as stored (110 bytes a block) and expanded in the silo, instead of transcoded to Q6_K (210) | card after load 8.8 against 15.8 GiB; exact against the Q6_K form; speed: see the tables (the first version, 44 scattered byte loads a lane, was 3.6x Q4_K's expansion: 1 MP 4.51 s; staged through local memory now) | yes |
| Q8_0 products by oneDNN's int8 weight decompression (s8 values, half scales every 32 along K, fpmath bf16; repacked once at load in place, same bytes) | B70 1 MP 2.64 against 4.06 s (-35 %), 4 MP 10.02 against 10.90 (-8 %), 16.8 MP 50.18 against 50.58 | yes |
| one bf16 product over all rows (the silo's oneDNN call instead of nsd_linear's 8,192-row chunks) for the expanded kinds | dqbench alone: -2.4 ms a block at 16,434 rows; in a picture (Q4_K_M B70 16.8 MP, same day): 50.73 s against 50.33 with the shared chunked path and 50.17 with the silo's expansion + chunks | no (the silo chunks as nsd_linear does) |
| Q4_K by oneDNN decompression (u4 + scales + integer zero points; float zero points, which Q4_K's mins need, are refused) | dqbench B70, 4,120 rows: qkv 8.40 ms against bf16 5.50 + expansion; fc1 11.37 against 7.42 - 112 TFLOPS against 171 | no |
| Q3_K / Q6_K by s4 / s8 decompression (group 16) | s4 142 TFLOPS, s8 g16 154 - 166 against bf16 171 at 4,120+ rows: slower than expansion + bf16 from 4 MP up | no |
| int8 products for GGUFs (requantize at load) | would need the int8 file's memory (8 bits a value) and adds a second rounding: the int8 ConvRot file already is that, closer to bf16 | no (documented) |
| the next step's tables on a thread while the card runs this one (~40 ms of host work a step) | int8 B70 1 / 4 / 8.5 MP 1.83 / 6.50 / 14.55 s against 1.84 / 6.54 / 14.57 | no |
| the token refiner kept on the card (NS_H3I_KEEP_REFINER=1) | saves 0.08 - 0.17 s a picture for 1.49 GiB on the card | off by default (option) |
| the VAE encoder kept from the first edit | not measurable with `--local` (one request a process); it would hold the encoder on the card between edits | no (written, removed unmeasured) |
| the text encoder's file read ahead at load (posix_fadvise WILLNEED) for the first request's 12 s cold read | not measurable here: the 17 GiB file was in the page cache in every run (first pictures' text 1.7 - 4.6 s), and evicting it to measure would also evict it for production's H3 video engine, which reads the same file | no (written, removed unmeasured) |
| decoder batch 32 / 64 tiles at 16.8 MP (NS_H3I_VAE_BATCH) | decode 2.20 / 2.25 s against 2.15 at 16 | no |
| Sage kernel tiles (ARK's SageConfig: q 256 x kv 64, 2 stages) | not tried: it needs a sycl-tla build of the silo, and kernels/build.sh builds an engine's silo either from silo/*.cpp or from silo/tla (both write libnextsycl-<arch>.so) | open |

### Parity after the kept changes (576 x 384, seed 3, 6 steps, B70)

Teacher-forced velocities are unchanged within the run-to-run spread of the GPU path (the int8 per-step numbers repeat
to the last digit; the k-quant ones move in the third digit between runs even with bit-exact matrices). The 6-step free
run's end latents move more from run to run: int8 three runs 1.41e-1, 1.17e-1, 1.47e-1 with no change at all.

| | int8 | Q8_0 (decompression) | Q5_K_M | Q4_K_M | Q3_K_M (as stored) |
|---|---|---|---|---|---|
| refined text | 5.8e-3 | 7.2e-3 | 3.0e-2 | 5.8e-2 | 1.2e-1 |
| stream after block 49, step 0 | 5.4e-2 | 4.3e-2 | 1.1e-1 | 1.9e-1 | 3.2e-1 |
| velocity, steps 0 .. 5 | 1.9e-2 - 5.9e-2 | 2.1e-2 - 5.4e-2 | 5.2e-2 - 1.2e-1 | 9.2e-2 - 1.4e-1 | 1.6e-1 - 2.5e-1 |
| velocity cosine, worst | 0.99825 | 0.99853 | 0.99303 | 0.99072 | 0.96938 |
| final latents | 1.2e-1 | 1.1e-1 | 2.7e-1 | 3.8e-1 | 5.3e-1 |
| first pass: velocity / worst cosine | same digits | 2.1e-2 - 5.3e-2 / 0.99860 | 5.6e-2 - 1.2e-1 / 0.99330 | 9.2e-2 - 1.3e-1 / 0.99104 | 1.6e-1 - 2.5e-1 / 0.96938 |

### Speed now (6 denoiser steps, seconds; before = the first pass's tables above)

The second picture of n = 2 (no text encoder); "steps" only. Add the refiner (loaded per picture: 0.08 - 0.13 s) and the
decode (0.09 s at 1 MP, 0.45 at 4, 0.83 at 8.5, 1.64 at 16.8 on the B70; 0.13 / 0.64 / 1.17 / 2.33 on the B65). Card
0 had 10 - 15 GB of another, idle workload resident during these runs (the front door reported no card busy): run-to-run
spread is about 1 %.

| B70 | Q4_K_M before -> now | Q8_0 | Q5_K_M | Q3_K_M | int8 |
|---|---|---|---|---|---|
| 1 MP | 3.72 -> 3.68 | - -> 2.64 (expanded: 4.06) | - -> 3.72 | - -> 3.87 | 1.84 -> 1.83 |
| 4 MP | 10.52 -> 10.44 | 10.83 -> 10.02 | 10.58 -> 10.58 | 10.66 -> 10.61 | 6.54 -> 6.50 |
| 8.5 MP | 22.27 -> 22.22 | - -> 21.79 | - | - -> 22.30 (a) | 14.57 -> 14.55 |
| 16.8 MP | 50.27 -> 50.17 | 50.58 -> 50.18 | 50.36 -> 50.28 | 50.08 -> 49.93 | 35.77 -> 35.69 |
| card after load, GiB | 11.1 | 20.1 | 13.4 | 15.8 -> **8.8** | 18.7 |
| card peak at 16.8 MP (b) | 14.4 | 22.9 (c) | 16.5 | 18.8 -> **12.1** | 21.7 |

| B65 | Q4_K_M before -> now | int8 |
|---|---|---|
| 1 MP | 5.45 -> 5.25 | 2.75 -> 2.74 |
| 4 MP | 15.88 -> 15.63 | 9.94 -> 9.88 |
| 8.5 MP | 34.63 -> 34.38 | 22.34 -> 22.32 |
| 16.8 MP | 79.01 -> 78.74 | 55.32 -> 55.30 |

(a) the build with one product over all rows (8.5 MP is 10,629 rows: one chunk more); 1 MP is under 8,192 rows either
way. (b) the front door's reading, 10^6-byte MB / 2^30 as the first pass gave it. (c) not remeasured without the kept
refiner: the Q8_0 repack is in place (same bytes) and adds no buffer.

The int8 file's code path is unchanged by this pass (its numbers are a re-measure). In short: Q8_0 is now the fastest
GGUF up to 4 MP (-28 % at 1 MP against Q4_K_M, -7.5 % at 4 MP against its own first pass); Q3_K_M is now the smallest file
on the card (8.8 GiB after load against Q4_K_M's 11.1) at Q4_K_M's speed; Q4_K_M and Q5_K_M gain ~1 % from the silo's
expansion on the B70 and 0.3 - 4 % on the B65 (5.45 -> 5.25 s at 1 MP); the int8 file stays the fastest overall (1.4 - 2x the
GGUFs).

## Third pass: the silo's own Sage kernel (2026-11-16)

The open item above: attention is a third of a 16.8 MP step and 92 % of it ARK's Sage kernel. The silo now has its own
kernel, `kernels/image/h3image/silo/tla/` -> `dist/silo/libnextsycl-h3image-tla.so` (sycl-tla; the silo's `sage.cpp`
opens it beside itself and falls back to ARK's in `libnextsycl-flash.so` without it, or with `NS_H3I_SAGE_TLA=0`).

**What it is.** ARK's int8 prefill kernel (its `XeSageFwdKernel`, the sycl-tla `FMHAFwdEpilogue`, its runner and tiles:
256 query rows a work-group, 16 sub-groups of 16 rows, keys 64 a block, two prefetch stages) around a copy of its mainloop
(`tla/ark/sage_mainloop.hpp`, Intel's BSD notice kept) with two changes:

- the scores' dequantization scale is folded into the exponent: the block maximum is taken on the raw products (times
  the block's scale once a row) and P = exp2(fma(s, scale, -max)) - one fused multiply-add an element where ARK multiplies
  every element and then subtracts (one rounding less, one vector instruction an element fewer);
- the result is written by the epilogue as bfloat16 straight into the activations [S, H * D] (strided 2-D block
  stores, rounded once from float) instead of a half [H, S, D] buffer that a second pass converted: that pass (46 ms a
  16.8 MP step) and its 0.22 GiB buffer at 16.8 MP are gone.

**Why it is faster, and why not more.** Measured with a standalone bench (ARK's kernel and variants on the same int8
inputs, the B65 at 4,096 tokens x 56 heads unless said): taking out the products altogether still left 55 % of the time
(2.7 of 4.9 ms) - loads, the int32 -> float conversion, the row max / sum (cross-lane), the exponent and the P reorder. The
kernel is bound by that vector work and its loads more than by the matrix engine.
Every attempt to shrink it is listed; only the fma fold and the bf16 epilogue won and stayed exact:

| variant (B65, 4,096 tokens, kernel alone, median) | ms | kept |
|---|---|---|
| ARK (q 256, kv 64, 16 sub-groups, 2 stages) | 4.94 | baseline |
| ARK's own tile variants: 1 or 3 stages; q 128 / 8 sub-groups; q 512 / 32; kv 32; d chunk 64; v chunk 64 | 4.96 - 11.2 | no (ARK's default is the best of them) |
| mainloop copy, unchanged | 4.89 | - |
| + scale in the exponent's fma | 4.78 | **yes** |
| + no work-group barrier a key block | 4.81 | no |
| + rescale the accumulator only when a row's max moved (sub-group vote) | 10.3 | no (the branch wrecks the schedule) |
| transposed kernel (S^T = K Q^T, O^T = V^T P^T: one query a lane, the row max / sum in-lane, P^T straight into the DPAS B operand; own cute kernel, v stored [H, D, S]) | 5.0 - 5.4 (kv 32 / 64, d chunk 16 / 32) | no |
| transposed + lazy max (rescale only when a score passes the max by 2^8) + hand-packed P (vISA: exp, hf pack, sum) + own DPAS calls | 5.0 - 5.4; B70 16,434 tokens 50.5 ms | no (0.6 % over the kept kernel for ~300 lines of inline vISA) |
| transposed, the next block's Q K^T issued before this block's softmax (software pipeline) | 6.0 - 25 (spills) | no |
| debug: no Q K^T / P V products | 2.7 (ARK form), 3.7 (transposed) | - |

**Exact.** The attention output against float32 attention (`reference/h3-image/sagebench.cpp`, the silo's
`tla/sage.cpp` compiled in; 56 heads, random q / k / v with a per-column k offset, quantized as the silo's preparation
does; "int8 math" = float32 attention of the dequantized int8 q / k and half v, i.e. what the kernel should compute;
ARK's half result rounded to bfloat16 as the engine's conversion pass did), B70:

| tokens | kernel | vs int8 math: max / mean abs | vs float32 q k v: max / mean abs, relative |
|---|---|---|---|
| 1,074 | ARK | 1.228e-2 / 2.892e-4 | 1.188e-1 / 4.853e-3, 2.434e-2 |
| 1,074 | silo | 1.228e-2 / 2.848e-4 | 1.188e-1 / 4.853e-3, 2.434e-2 |
| 16,434 | ARK | 8.788e-3 / 1.264e-4 | 1.067e-1 / 2.454e-3, 2.781e-2 |
| 16,434 | silo | 7.821e-3 / 1.245e-4 | 1.067e-1 / 2.454e-3, 2.781e-2 |

Both errors against the int8 math are the bfloat16 result's rounding (the half results before it: 1.0e-3 / 4.2e-5 at
1,074, 9.8e-4 / 1.9e-5 at 16,434, ARK's and the fma'd mainloop's identical to the printed digits, 4,096 too); the silo
rounds once (float -> bf16) where ARK's path rounded twice (float -> half -> bf16), so its max / mean is no larger.

**Parity, 576 x 384 seed 3, Sage forced on the 237-token test** (`NS_H3I_SAGE_MIN_S=64`; the default runs oneDNN there and
its table above is unchanged), B70, the same day; ARK's int8 row repeats the first pass's to the last digit:

| | int8: silo kernel | int8: ARK | Q4_K_M: silo kernel | Q4_K_M: ARK |
|---|---|---|---|---|
| stream after block 49, step 0 | 7.07e-2 | 7.40e-2 | 1.96e-1 | 1.91e-1 |
| velocity, steps 0 .. 5 | 3.15e-2 - 8.27e-2 (mean 5.73e-2) | 3.54e-2 - 7.32e-2 (mean 5.91e-2) | 9.75e-2 - 1.42e-1 (mean 1.23e-1) | 9.97e-2 - 1.51e-1 (mean 1.25e-1) |
| velocity cosine, worst | 0.99658 | 0.99727 | 0.98985 | 0.98851 |
| final latents (free run) | 1.63e-1 | 2.07e-1 | 4.08e-1 | 3.58e-1 |

The per-step errors move both ways by about as much as the rounding paths differ; neither kernel is looser.

**Speed, B70** (kernel alone: the bench, 56 heads of 128, median of 20 (min - median spread ~5 % at 16,434 tokens; the
order alternated, each figure seen twice), TFLOPS as 4 S^2 D H; steps: `image gen --local`,
Q4_K_M, seed 7, the second picture of n = 2, 6 denoiser steps, two runs each alternated, same day):

| | ARK | silo kernel |
|---|---|---|
| kernel, 1,074 tokens (1 MP) | 0.301 ms (109.9 TFLOPS) | 0.288 ms (114.7) |
| kernel, 4,096 tokens (4 MP) | 3.18 ms median, 2.72 min (151) | 2.73 ms (176; the fma change with the half result) |
| kernel, 16,434 tokens (16.8 MP) | 52.9 ms (146.3 TFLOPS) | 50.8 ms (152.5) |
| + the result's conversion pass, 16.8 MP | 0.9 ms a call | none |
| 6 steps, 1024 x 1024 | 3.67 / 3.67 s | 3.65 / 3.65 s |
| 6 steps, 4096 x 4096 | 49.74 / 49.76 s | 48.89 / 49.01 s |
| in the engine, 16.8 MP, NS_H3I_PROFILE (a step: 50 calls) | kernel 2,556 ms (151.5 TFLOPS) + result 46 ms; attention 2,766 ms of an 8,205 ms step (34 %) | kernel 2,449 ms (158.1 TFLOPS), no result pass; attention 2,614 ms of 8,080 ms (32 %) |
| card memory | the half result buffer (0.22 GiB at 16.8 MP) | none |

So: 4 - 4.5 % on the kernel, 5.5 % on the attention op at 16.8 MP (2,766 -> 2,614 ms a step), 1.6 % on a 16.8 MP picture
(49.75 -> 48.95 s), 0.5 % at 1 MP - real and
exact, but far from the doubling a better tile shape was hoped to give: in every form tried the kernel is held by its
vector work and loads, not by the matrix engine.

**The B65** (card 1; the same build, benches and order, the same day):

| | ARK | silo kernel |
|---|---|---|
| kernel, 1,074 tokens | 0.451 / 0.451 ms (73.4 TFLOPS) | 0.426 / 0.427 ms (77.6) |
| kernel, 16,434 tokens | 81.06 / 81.13 ms (95.5 TFLOPS) | 78.43 / 78.64 ms (98.7) |
| kernel vs int8 math, 1,074 / 16,434 tokens (max / mean) | 1.228e-2 / 2.892e-4; 8.788e-3 / 1.264e-4 | 1.228e-2 / 2.848e-4; 7.821e-3 / 1.245e-4 |
| kernel vs float32, relative (both sizes) | 2.434e-2; 2.781e-2 | 2.434e-2; 2.781e-2 |
| 6 steps, 1024 x 1024 | 5.25 / 5.25 s | 5.22 / 5.22 s |
| 6 steps, 4096 x 4096 | 78.04 / 78.07 s | 76.88 / 76.97 s |

Parity with Sage forced (576 x 384, seed 3): int8 gives the B70's digits exactly on both kernels (velocities silo
3.15e-2 - 8.27e-2, ARK 3.54e-2 - 7.32e-2; worst cosine 0.99658 / 0.99727). Q4_K_M, whose numbers move in the third digit
from run to run: silo 9.96e-2 - 1.40e-1 (mean 1.25e-1, worst cosine 0.99023), ARK 1.01e-1 - 1.36e-1 (mean 1.22e-1, worst
0.99070) - the reverse of the B70's Q4_K_M ordering, inside that spread. So on the B65: 3 - 6 % on the kernel, 1.4 % on a
16.8 MP picture, 0.6 % at 1 MP, as exact as ARK's.

- **P-H3-Image** has the same layout (56 heads of 128, the same packed qkv) and since 2026-11-17 its own copy of `tla/`
  (`kernels/image/ph3image/silo/tla`, silos are per model; docs/ports/p-h3-image.md, "The silo's own Sage kernel").
- **Build** (`kernels/build.sh`): a silo with both plain sources (`silo/*.cpp` -> `libnextsycl-<arch>.so`) and sycl-tla
  ones (`silo/tla/*.cpp`) now builds the latter as `dist/silo/libnextsycl-<arch>-tla.so` (FlashVSR's tla-only silo keeps
  its name); its up-to-date check now also sees headers below `tla/` (`ark/*.hpp`).

## The grid at 1 MP: MiniMax's min_generation_area (2026-12-01)

A bug report: every card (Q4_K_M, Q3_K_M, Q5_K_M, Q8_0, int8, pdmd2) left a grid texture on pictures at 1024 x 1024,
not at 20 MP. The cause is the model, not the port: **it leaves a 16-pixel grid when drawn below its working size, in the
float32 reference too**, and MiniMax's own pipeline never draws that small - its `min_generation_area` (default
4,194,304 = 2048 x 2048; the model card: "The effective working range ... is about 4 MP to 20 MP"; diffusers'
`MiniMaxH3ImagePrepareCanvasStep` / `get_image_canvas_size`) draws a smaller request on a canvas of that area at the same
aspect (sides x sqrt(area / (w h)), rounded to 32) and resizes the picture back with Lanczos. ComfyUI's
MiniMaxH3ImageConditioning, which the port followed, has no such step (it only says "tuned for 2048x2048"). The engine
now does what MiniMax's pipeline does (`canvas_for`, `NS_H3I_MIN_AREA` / the request's `min-area` or
`min_generation_area`, 1024 = off; every card).

**How it was measured.** The fox prompt of the parity dumps, seed 3, `image gen --local` on the B70, and
`reference/h3-image/ref.py` (bf16 in float32, CPU) at 1024 x 1024 (6 steps) and for pdmd2 (`--lora --shift 12 --steps
2`) at 1024 and 2048. The grid: the luminance minus a 9 x 9 box blur (the high-pass), its 2D FFT; "line contrast" is the
energy on the spectrum's rows / columns at the period's harmonics (k N / 16; period 32: its odd harmonics, which period
16 lacks) over the rows / columns 1 - 3 bins beside them (1.00 = no grid), "fold 16" the share of the high-pass that
repeats every 16 pixels (the picture folded modulo 16, noise floor subtracted). The period is **16 px** (one latent
pixel = one VAE token), plus a 32 px (the DiT's 2 x 2 patch) component on Q3_K_M and pdmd2; no tile-stride (~192 px)
peak in any picture.

| 1024 x 1024 | P16 contrast | P32 (odd) contrast | fold 16 | after (drawn at 2048, Lanczos to 1024): P16 / P32 / fold 16 |
|---|---|---|---|---|
| ref.py, 6 steps (bf16, float32) | 1.60 | 1.02 | 0.33 % | |
| minimax-h3-image (Q4_K_M) | 1.79 | 1.07 | 0.37 % | 1.03 / 1.01 / 0.05 % |
| minimax-h3-image-q3 | 1.82 | 1.22 | 0.37 % | 1.38 / 0.97 / 0.51 % |
| minimax-h3-image-q5 | 1.52 | 1.05 | 0.28 % | 0.99 / 0.99 / 0.06 % |
| minimax-h3-image-q8 | 1.64 | 1.04 | 0.31 % | 1.01 / 0.99 / 0.05 % |
| minimax-h3-image-int8 | 1.63 | 1.05 | 0.35 % | 1.02 / 0.99 / 0.05 % |
| ref.py, pdmd2 (LoRA merged, shift 12, 2 steps) | 2.81 | 1.40 | 2.24 % | |
| minimax-h3-image-pdmd2 | 3.46 | 1.72 | 2.75 % | 1.88 / 0.99 / 1.60 % |

| 2048 x 2048 (drawn as asked) | P16 | P32 (odd) | fold 16 |
|---|---|---|---|
| minimax-h3-image (Q4_K_M) | 1.17 | 1.02 | 0.11 % |
| minimax-h3-image-int8 | 1.37 | 1.02 | 0.13 % |
| minimax-h3-image-pdmd2 | 2.12 | 1.52 | 2.27 % |
| ref.py, pdmd2 | 2.15 | 1.57 | 2.59 % |
| pdmd2, head 0 alone (NS_H3I_HEADS=first) | 2.15 | 1.46 | 2.09 % |

Another aspect, int8, 1344 x 768 (1.0 MP): drawn at 2720 x 1536 and resized back, P16 1.05 / P32 1.02 / fold 16 0.03 %;
with `NS_H3I_MIN_AREA=1024` (off) drawn at 1344 x 768, 1.23 / 0.97 / 0.20 %.

**Ruled out, with the evidence:**

- *Something size-dependent in the reference that the engine fixed* (hypothesis 1): none in the image path. ComfyUI's
  MiniMaxH3ImageModelSampling has no shift ("the flow shift is unused"), diffusers' image pipeline passes
  `pdd_config.json`'s sigmas verbatim, the rotary positions are area-normalized in both (`_axis_from_sqrt_area`, 0 - 32
  across at any size), and at 1024 the engine's positions, table rows, noise and head weights equal ref.py's exactly
  (`image check`, below).
- *The VAE decoder* (hypothesis 2): ref.py's 1024 latents through our decoder: 2.8e-4 relative, 98.98 % of the bytes
  equal (pdmd2: 3.0e-4, 98.87 %); the engine's own latents through ref.py's decoder give the engine's grid (Q4_K_M P16
  1.70, int8 1.62, pdmd2 3.51) - the grid is in the latents, whichever decoder draws them. No seam at the tile stride.
- *An engine fault in the DiT* (hypothesis 3, as ours): teacher-forced at 1024 the per-step errors are near the 576 x
  384 table's (below; the worst step a little higher: Q4_K_M 2.2e-1 against 1.3e-1, int8 8.8e-2 against 5.9e-2, both at
  step 1, cosine 0.976 / 0.996), and the reference, with no quantization at all, shows the same grid; quantization adds a little (Q4_K_M 1.79, Q3_K_M 1.82 / 1.22
  against 1.60 / 1.02; pdmd2 3.46 against 2.81 at 1024, but 2.12 against 2.15 at 2048).
- So hypothesis 4 holds: the model's own behaviour below its working size, which its makers handle with
  min_generation_area. It costs what a 4 MP picture costs: a 1 MP picture is now 10.4 s of steps (Q4_K_M; was 3.7) and
  6.5 s (int8; was 1.8) on the B70.

**pdmd2 is a second, separate texture.** The pDMD 2-step LoRA leaves a 16 / 32 px crosshatch at every size, the
reference as much as the engine (2048: 2.15 / 1.57 against 2.12 / 1.52), with either head choice. The canvas brings it
from 3.46 to 1.88 at 1024 (the Lanczos halving averages it), not to 1. The LoRA's demo Space runs a detail pass by
default (a half-size draft, resized up, encoded, 3 steps from sigma 0.7 on its refiner grid); written and measured here, it
did not help: 1024 1.32 but the picture redrawn (bokeh turned to painted blobs), 2048 3.02 at sigma 0.7 and 2.26 at 0.5 -
not kept. 4 steps instead of 2 (the card's 3 - 4 "when 2 drifts") at 2048: 2.17 / 1.19 - the 32 px part goes, the 16 px
stays. What is left on pdmd2 is the LoRA's own; the 6-step cards are the clean ones. The live editor's frames (1024) are now drawn at 2048 too (steps 0.70 -> 2.61 s on the
B70): a preview that wants the old speed passes `min_generation_area: 1024`.

**Parity at 1024 x 1024** (ref.py dumps above, teacher-forced, B70; `image check --stages dit,steps,vae`):

| | Q4_K_M | int8 | pdmd2 (int8 + LoRA, 2 steps) |
|---|---|---|---|
| refined text | 5.8e-2 | 5.8e-3 | 5.8e-3 |
| stream after block 49, step 0 | 2.3e-1 | 1.0e-1 | 3.1e-1 |
| velocity, each step | 6.2e-2 - 2.2e-1 | 2.1e-2 - 8.8e-2 | 1.7e-1 / 1.5e-1 |
| velocity cosine, worst | 0.97629 | 0.99614 | 0.98515 |
| positions, rows, noise, head weights | exact | exact | exact |
| decoder on ref.py's latents | 2.8e-4, 98.98 % bytes equal | same | 3.0e-4, 98.87 % |

The fix does not touch the network: these hold with it (the drawn canvas is an ordinary 2048 x 2048 picture, the 576 x
384 tables above). The crops: `~/src/grid-out/crops/` on hardac1 (before, after, and their high-pass, per card).

## Kept and lost

- Kept: text to image and edits (up to 16 pictures), 1 - 16.9 MP, the heads' 6-step grid and other step counts read off
  it as stable-diffusion.cpp does, every file the model has (Q3_K_M, Q4_K_M, Q5_K_M, Q8_0 GGUFs; int8 ConvRot).
- Second pass, kept: the silo's expansion for the GGUFs (exact), Q3_K held as stored (Q3_K_M now
  the smallest on the card), Q8_0 by int8 decompression, the token refiner kept as an option, the step profile
  (NS_H3I_PROFILE) and the bit-for-bit expansion check (`image check --stages expand`).
- Lost / not run: MiniMax's prompt enhancer (MiniMaxAI/MiniMax-H3-Image-PE, a Qwen3.8-27B fine-tune) - prompts are
  rendered as written; Comfy-Org's w4a8 file (needs a 4-bit codebook kernel); the bf16 file (40 GB: does not fit a card;
  it is the reference).

## Open

- Attention at 16.8 MP is still a third of a step: the silo's own Sage kernel (third pass) took it from 147 - 152 to 158
  TFLOPS; ARK's tile variants and a transposed kernel did not beat it (the table there). What is left needs less vector
  work per score (or int8 P V, which ARK has and which is looser: not tried as a default). P-H3-Image has its own copy
  since 2026-11-17.
- GGUF speed: the bf16 products run at 160 - 175 TFLOPS of the B70's; what is left is int8 math, which only the int8
  file gives exactly. A Q4_K kernel that reads nibbles inside an XMX GEMM could save the expansion (53 ms a step) and
  the extra weight traffic at 1 MP; oneDNN's own (u4) was slower.
- Edit parity against the reference (ref.py has no edit stage); the vision tower and VAE encoder are H3's, checked in
  the video port.
- The license: hosted service to third parties needs MiniMax's written authorization (see the cards).

## The pDMD 2-step LoRA (2026-11-11)

akhaliq/minimax-h3-image-pdmd-2step @ ef1e3b9a: pDMD's 2-NFE LoRA (pdmd2026, Apache-2.0; rank 128 on attention + FFN of
the 50 blocks and the 2 refiner blocks) in ComfyUI's layout (`minimax_h3_pdmd_2nfe_comfyui.safetensors`, Iwannapose's
conversion), at strength 1, sampled in 2 steps instead of 6. Card `minimax-h3-image-pdmd2` (int8 ConvRot + the LoRA);
the LoRA alone `minimax-h3-image-pdmd-2step-lora` (rides on any MiniMax-H3-Image card, brings steps 2 / shift 12).

### Fit (checked before building anything)

- The LoRA's 208 modules against our files' tensors by name and shape (safetensors / GGUF headers): all 208 fit, 0
  missing, 0 wrong shape, in Hearthscale's Q3_K_M / Q4_K_M / Q5_K_M / Q8_0 GGUFs and Comfy-Org's int8 ConvRot file. The
  "pruned" checkpoint is 20.1B parameters at the full widths (5,376; qkv 3 x 7,168; fc1 28,672; fc2 14,336; 50 blocks):
  what MiniMax's 33.1B count adds is the per-block AdaLN projections (~13B) the pruned file replaces with its
  timestep-curve tables - none of them LoRA'd. Nothing bigger needed downloading.
- The same check on P-H3-Image's files: the int8 ConvRot file and the Q8_0 GGUF (tensors prefixed
  `model.diffusion_model.`, stripped by the reader) fit all 208, as does H3 FL2VA int8 (`p-h3-image-lora`'s base). The
  P-H3-Image engine needs no change to run it (a load-time LoRA on its side path, `options.sigmas` "1,0.923077,0"): not
  run here, no card made.
- The ComfyUI conversion against the diffusers original (`lora_model_0.safetensors`) by byte ranges, blocks 0 and 37:
  qkv A is [A_q; A_k; A_v], B block-diagonal (zeros elsewhere), fc1 B's halves swapped to ComfyUI's [gate; value];
  alpha / rank 1 everywhere (qkv 384 / 384). ComfyUI and this engine split qkv as contiguous [q | k | v].
- One difference between the routes: MiniMax-H3-Image's six-head bank. ComfyUI (the route the LoRA's card verified)
  blends the heads by the PDD grid at every step; the diffusers route (training, the demo Space) has one head
  [96, 5376]. The engine follows ComfyUI; `NS_H3I_HEADS=first` takes head 0 alone.

### How it runs

- **Side path, not merged**: crates/h3's `out += B (A x)` after each of a block's four products and the refiner's, in
  bfloat16 (the video engine's LoRA code; integer `alpha` tensors are now read - the conversion stores I64). 1.82 GiB on
  the card. Merging was not built: an int8 ConvRot or k-quant matrix would have to be expanded, added to and quantized
  again (a second rounding), and all the side path costs is +10 - 14 % (below). The fused qkv B stays block-diagonal
  at rank 384: 2/3 zeros, ~0.57 GiB and ~1.4 % of a block's multiply-adds that three rank-128 products would save
  (nextcuda stores it compact) - not done.
- **Schedule**: ComfyUI's MiniMaxH3SigmaShift (shift_video 12) + BasicScheduler "simple": the 1,000-entry flow table read
  at even indices, 2 steps -> 1, 0.923077, 0; the heads still weighted by their own grid. Unit-tested against ComfyUI's
  arithmetic; nextcuda's 2-step list is the same.
- **img2img / detail pass / edit from a picture**: on a shifted schedule a strength below 1 is the start sigma itself
  (the live editor's contract: s0 taken back to the shift's time, even steps from there; 0.55 at 2 steps -> 0.55,
  0.367, 0); on the heads' grid it stays ComfyUI's denoise. `options.start-sigma` gives the demo Space's detail grid (s0,
  0.943 s0, 0.733 s0, 0 at 3 steps). The start is s0 noise + (1 - s0) the picture's latents (ComfyUI's CONST scaling; the
  posterior sampled under seed 42 as MiniMaxH3ImageVAE.encode does). `reference: false`: a text-only img2img; with the
  reference the edit is anchored and starts from the picture.
- **Caches** (`live.rs`, the card's settings): the text encoder's result and the refined text for the last 8 prompts
  (key: prompt + picture hashes), the VAE latents of the last 8 pictures per size and use; the token refiner kept.

### Parity (ref.py `--lora --shift 12 --steps 2`: the bf16 file in float32, the LoRA merged in float32; 576 x 384, seed 3; B65)

| | int8 | Q8_0 | Q5_K_M | Q4_K_M | Q3_K_M |
|---|---|---|---|---|---|
| refined text (refiner LoRA'd) | 5.8e-3 | 7.4e-3 | 3.0e-2 | 5.8e-2 | 1.2e-1 |
| stream after block 24, step 0 | 7.2e-3 | - | - | 2.7e-2 | - |
| stream after block 49, step 0 | 1.6e-1 | 1.4e-1 | 2.8e-1 | 4.2e-1 | 5.4e-1 |
| velocity, steps 0 / 1 | 6.7e-2 / 9.1e-2 | 5.1e-2 / 8.0e-2 | 1.3e-1 / 1.8e-1 | 2.5e-1 / 2.9e-1 | 3.8e-1 / 3.5e-1 |
| velocity cosine, worst | 0.99587 | 0.99681 | 0.98405 | 0.95678 | 0.92670 |
| final latents (2 steps from the reference's noise) | 2.9e-1 | 2.1e-1 | 4.6e-1 | 6.4e-1 | 7.5e-1 |
| no LoRA, same schedule: block 49 / velocity 0 | 5.4e-2 / 1.9e-2 | 4.3e-2 / 2.1e-2 | | 1.8e-1 / 1.1e-1 | |

- Schedule, head weights, noise, decoder: exact (the decoder 3.2e-4, 98.6 % of the bytes equal, 100 % within 1).
- The side path is exact to the base model's own error: after blocks 0 / 1 / 24 the stream's error is the same with and
  without the LoRA (int8 6.5e-3 / 4.8e-3 / 7.2e-3 against 6.2e-3 / 4.7e-3 / 6.0e-3; Q4_K_M 2.8e-2 / 1.9e-2 / 2.7e-2
  against 2.8e-2 / 1.9e-2 / 3.2e-2). The extra error grows in blocks 25 - 49, where the LoRA reshapes the stream (its own
  effect in the reference: 2.6 % of the stream after block 24, 53 % after block 49, 42 % of the step-0 velocity): the
  2-step network amplifies the quantization error already there, ~3x at every quant, Q8_0 included.
- So: **int8 and Q8_0 take the LoRA acceptably** (worst cosine 0.996 - 0.997); Q5_K_M marginal (0.984); Q4_K_M (0.957)
  and Q3_K_M (0.927) visibly worse, as P-H3-Image's Q4 + LoRA was. Only the int8 card is made.
- `NS_H3I_HEADS=first` against the reference's head-0 run: velocity 6.7e-2 / 1.4e-1 (the same story).
- The pictures: the reference at 576 x 384 shows a crosshatch texture (either head choice). At 1 - 4 MP the engine's
  2-step pictures follow the prompt and compose well but keep a fine crosshatch on flat textures (sand), as the
  reference does; the 3-step polish from sigma 0.5 removes it (crisp detail, composition held). The strength-1 edit
  changes the scene strongly and keeps the composition (nextcuda's finding too); their sigma-0.55 edit was not run.

### Speed (B70; the denoiser steps alone / the decode; the text encoder cached after the first request)

| B70, seconds | int8 + LoRA 2 steps | 3 steps | 4 steps | int8 no LoRA 2 | Q8_0 + LoRA 2 | Q4_K_M + LoRA 2 / 3 / 4 | Q4_K_M no LoRA 2 |
|---|---|---|---|---|---|---|---|
| 1024 x 1024 (1 MP) | 0.70 / 0.09 | 1.06 | 1.41 | 0.62 | 0.96 | 1.31 / 1.98 / 2.63 | 1.23 |
| 2048 x 2048 (4 MP) | 2.61 / 0.44 | 3.76 | 5.02 | 2.29 | 3.82 | 3.90 / 5.74 / 7.64 | 3.57 |
| 2912 x 2912 (8.5 MP) | 5.49 / 0.85 | 8.13 | 10.83 | 4.87 | 7.95 | 8.07 / 11.99 / 15.98 | 7.42 |
| 4096 x 4096 (16.8 MP) | 13.18 / 1.63 | 19.82 | 26.43 | 11.99 | 17.94 | 17.99 / 26.96 / 35.94 | 16.83 |
| card memory (the engine's count) | 22.1 - 22.3 GiB | | | 20.2 - 20.5 | 23.4 - 23.6 | 14.5 - 14.6 | 12.7 - 12.8 |

- Against the stock 6 steps (the second pass: int8 B70 steps 1.83 / 6.50 / 14.55 / 35.69 s) 2 steps + LoRA is 2.6 -
  2.7x faster; the side path costs +10 - 14 % (int8), +6 - 9 % (Q4_K_M).
- A whole picture with the prompt cached (steps + decode), int8 B70, 2 steps: 1 MP 0.79 s, 4 MP 3.05 s, 8.5 MP 6.34 s,
  16.8 MP 14.81 s (the LoRA card's H200 bf16 figure at 16 MP: ~17.4 s).
- Not measured: the B65 bench tables (the queue put every bench on the B70); the B65's 1 MP frame is in the live table.

### A live editor's latency (`image check --stages live`: int8 + LoRA, 1024 x 1024, B65, one process)

| request | wall s | what ran |
|---|---|---|
| frame, cold (the first request) | 17.06 | the text encoder's first read 15.0 (file into pinned memory), 2 steps 1.31, decode 0.72 |
| same prompt, next seed | **1.20** | 2 steps 1.05 + decode 0.15 (text and refiner cached) |
| prompt edited (a few words) | 2.50 | the text encoder 1.28 (58 tokens, pinned) + the steps + decode |
| edit of frame 0, cold | 24.98 | vision tower + 1,052-token encode 19.2, the picture's latents 2.78, 2 steps 2.83 |
| the same edit, next seed | **2.88** | 2 steps 2.75 (the picture's tokens ride along) + decode; all else cached |
| the edit's prompt changed | 12.08 | the encode again with the picture 9.2 (vision tower + 1,052 tokens); latents cached |
| polish of frame 0 from sigma 0.5, 3 steps | 3.36 | VAE encoder load + encode 1.66 (cached the next time), 3 steps 1.55 |

The platform's 5070 + 3060 figures for comparison (theirs): generate warm 4.2 s, full edit 8 s, img2img from 0.55 5.4 s.
What is cached: per prompt + pictures the encoder's rows and the refined text (a new prompt re-runs the whole encoder,
the vision tower too: the vision prefix is not cached apart); per picture and size its latents. The text encoder
(Qwen3-VL 32B Q4_K_M) streams from pinned host memory at each encode: the floor for a new prompt (1.3 s short, 9 s with
a 1 MP picture). Cheaper prompt edits need the encoder resident (no room beside int8 on 32 GB) or the vision prefix
cached by picture - not done.

Cancel: the engine looks for a cancel every 10 blocks (`POLL_BLOCKS`) and after each step: at 1 MP a step is 0.35 s on
the B70 (0.52 s on the B65), so the denoise stops within 0.07 - 0.1 s (one fifth of a step); not inside the text encoder
(1.3 - 9 s) or the decode (0.09 s). Cancel-to-free through the front door end to end was not measured.

### The live editor's API (the platform's contract, checked)

| item | state |
|---|---|
| capabilities `generate`, `edit`, `img2img`, `few_step` | `few_step` added (NS_H3I_STEPS <= 4); the rest already there; `state` and `copies_now` already in system.models |
| image.edit `strength` < 1 = start sigma; `reference` true / false | added for shifted schedules; `reference` already parsed by the image server (default true) |
| caches of the picture's latents and the conditionings | added (8 / 8); the vision prefix apart: not done |
| cancel by label within a fraction of a step | added (every 10 blocks); end-to-end time not measured |
| rsvp_s on image.generate / image.edit | already (both run a model: backplane RUNS_MODEL; tested); a shorter later value does not shorten a hold; `rsvp_s: 0` releases only once no earlier hold stands - not an immediate release |
| system.unload ends the model's hold | added: the hold (rsvp_s or keep) is removed on unload (tested) |
| seed fixed between frames, `size` on the grid (768 x 768) | already (the grid is 32, seeds as given) |

No new method was needed: `image.generate` / `image.edit` with `wait`, `label`, `queue: false` and `image.cancel
{label}` cover rapid frames; a preview size then a polish is two calls (the polish an `image.edit` with
`reference: false`, a `strength` and `options.start-sigma`).
