## Cosmos3-Nano (NVIDIA): the port

NVIDIA's 16B omni world model - text, pictures and video in; video with its sound, pictures, actions and text out -
ported for **text, image or video to video with sound** on the B70 / B65. `nvidia/Cosmos3-Nano` @ 2cb71cf6 (rev of 2026-12-15),
reference: its own Diffusers pipeline (`Cosmos3OmniPipeline`, diffusers 0a0bdb3, transformers 5.27.1). Engine
`video/cosmos3` (arch `cosmos3`), kernels `kernels/video/cosmos3`, card `model-cards/video/cosmos3-nano-int8.yml` (not
registered), page `wfe/cosmos3` (the studio's `/cosmos3`; `/open/<cosmos3 model>/` through the front door), reference
`reference/cosmos3/ref.py`. The design follows nextcuda's Cosmos3-Edge port (docs/ports/cosmos3.md there, e3405c7):
the prompt runs once.

**Licence**: OpenMDW 1.1 (the Linux Foundation's permissive model licence): use, modify and share, commercially too;
a redistribution keeps the agreement and the notices of origin; rights end for whoever sues claiming the model
infringes a patent or copyright; nothing on the outputs. The model card says "ready for commercial and
non-commercial use".

### The model

```text
  transformer  36 MoT layers of 4,096 on Qwen3-VL-8B's text model (32 query heads over 8 key/value heads of 128, SwiGLU
               of 12,288, per-head q / k RMS norms, interleaved 3-D mRoPE 24/20/20, theta 5e6), every layer twice:
               the understanding pathway (to_q/k/v, to_out, mlp, the norms: the prompt, causal) and the generation
               pathway (add_q/k/v, to_add_out, mlp_moe_gen, *_moe_gen norms: the latent tokens, full attention over
               [the prompt's keys | their own]). In: proj_in (2 x 2 patches of 48 latent channels), audio_proj_in (64
               channels at 25 a second) + audio_modality_embed, + the timestep embedding (Timesteps(256) -> MLP);
               out: norm_moe_gen -> proj_out / audio_proj_out (velocities). 15.1B values (with lm_head; action heads too).
  video VAE    Wan2.2-TI2V-5B's AutoencoderKLWan (48 channels, x16 in space with a 2 x 2 patch, x4 in time, residual up
               blocks with DupUp3D shortcuts), decoded a latent frame at a time.
  sound        Cosmos3AVAEAudioTokenizer's Oobleck decoder: 64 channels at 25 Hz -> 48 kHz stereo (1,920 samples a
               latent frame; strides 8 6 5 4 2, SnakeBeta, weight-normed convolutions).
  sampler      diffusers' UniPC (bh2, order 2, x0 from a flow velocity) over the shipped config's karras sigmas 200 ->
               0.147 mapped to s / (s + 1) - the README's flow_shift=10 has no effect there (karras is on) -, the
               timestep int(sigma x 1000). CFG 6 over an empty negative prompt by default; vision and sound each their
               own scheduler state.
  prompt       the pipeline's templates: "<prompt>. The video is 5.0 seconds long and is of 24 FPS. This video is of
               480x832 resolution." (the negative: "... is not ..."), the Qwen chat template with the video system
               prompt and the generation prompt, then <|im_end|> <|vision_start|>. Positions: text 0..L on all axes;
               vision (frame x 24/fps + L + 15000, row, column); sound (k x 24/25 + L + 15000, 0, 0).
```

What differs from Edge (nextcuda's 4B): 36 layers of 4,096 (Edge 28 of 2,048), SwiGLU (Edge squared ReLU), no
k_norm_und_for_gen, theta 5e6, and **the sound head and the sound decoder** (Edge has neither).

### How it runs here

- **The prompt runs once.** The understanding pathway never attends to the latents, so its keys and values for the
  generation pathway are the same at every step: `Dit::understand` runs the prompt's 36 layers once (cond and uncond)
  and keeps each layer's normalized, roped keys and values (half, 8 heads); a step runs the generation pathway alone
  over the vision + sound tokens. (The pipeline reruns the whole prompt every pass.)
- **Two cards: the guidance's two passes side by side.** Each card holds the whole transformer; card 0 runs the cond
  pass, card 1 the uncond one, the host combines the velocities and steps UniPC (a few MB a step each way). No
  inter-card traffic inside a pass. One card runs both passes in turn.
- **Weights.** `nextsycl video cosmos3-pack` (the card's `make`) packs the seven bfloat16 shards (30 GB) into one
  14.6 GB file: every decoder-layer matrix and the token embedding as int8 rows over float32 scales (max|w| / 127,
  half to even), the rest as shipped, lm_head and the action heads left out. On the card the generation pathway is
  dequantized once to half (13.9 GB: int8 -> bfloat16 -> half, the values the reference's `--weights int8` uses), the
  understanding pathway stays int8 (7.0 GB) and is dequantized a layer at a time for a prompt.
- **Arithmetic.** Residual stream float32, matrix inputs and outputs half (oneDNN through `nsd_linear`), per-head
  RMS norm + rope `nsd_rms_rope`, the joint attention `nsd_attention_qk` (ARK's half flash; keys and values spread to
  the 32 query heads by `kv_expand`), the prompt's causal GQA attention the engine's own `attn_causal`. The reference
  runs bfloat16 throughout.
- **VAE.** Every causal 3-D convolution runs over a stream (its two frames before carried from the last chunk, zeros at
  the start; the time upsample's stream starts at the second chunk - the pipeline's "Rep"), so a latent frame at a time
  gives the whole clip's output; half volumes channels-last, `nsd_conv3d_ex` / `nsd_conv2d`, the engine's pad, channel
  RMS norm, 2x upsample, DupUp3D and time interleave.
- **Sound.** Weight norm folded at load, float32 `nsd_conv1d` / `nsd_conv_transpose1d` (the output padding of the
  stride-5 block is the extra output length), the engine's SnakeBeta. It runs on the last card while card 0 decodes
  the video.

### Image to video, video to video (the VAE's encoder)

- **The encoder** (`vae.rs` `encode`): Wan2.2's WanEncoder3d with residual down blocks - patchify (2 x 2: 12
  channels), conv_in, four down blocks of two residual blocks (160 -> 160 -> 320 -> 640 -> 640), a stride-2 3 x 3
  downsample after zero padding right / below (blocks 0-2) and, in blocks 1 and 2, a time downsample (kernel 3, stride
  2, over the stream's last frame and the chunk; the first chunk passes as it is), each block plus AvgDown3D's
  shortcut (channel-grouped means, zero frames in front to a whole factor; block 3's an identity); the mid block (res,
  one-head attention, res), RMS norm + SiLU, conv_out to 96 channels, quant_conv; the posterior's mean (the first 48),
  normalized. A chunk at a time as `_encode`: the first frame alone, then 4 at a time - every causal convolution over
  its stream as the decoder's. New kernels: `patch_in`, `pad_rb`, `avgdown_add` (c3.cpp).
- **Image to video** (`image` / `first_frame`): the picture as `_preprocess_conditioning_image` makes it - scaled to
  cover the canvas (antialiased bilinear in float, PyTorch's / PIL's triangle filter), cropped in the middle, rounded
  to whole levels -, repeated over every frame, encoded; latent frame 0 held clean.
- **Video to video** (`video`, `cond_frames` default `0,1`, `keep first|last`): the clip's frames resized to the
  canvas as the pipeline's VideoProcessor does (PIL's bilinear, `Picture::resize_bilinear`), the first (or last)
  `4 max(cond) + 1` placed at the start and the last repeated after them, encoded; the latent frames in `cond_frames`
  held clean.
- **Held frames** as the pipeline: their latents stay the encoder's (UniPC leaves a frame with zero velocity where it
  is), their tokens take no timestep embedding, their velocity is zeroed.

| check (448x256, 17 frames, 2 steps, B65) | image to video | video to video |
|---|---|---|
| the encoder's input (our preprocessing vs the pipeline's) | cos 0.999994, rel 3.4e-3 | equal (rel 0) |
| the encoder alone on the pipeline's own input | cos 0.999983, rel 5.9e-3 | cos 0.999959, rel 9.1e-3 |
| step 0 velocity, cond / uncond (vision) | cos 0.99982 / 0.99976 | cos 0.99948 / 0.99962 |
| the VAE decoder alone | 55.6 dB | 59.3 dB |
| the clip end to end (2 guided steps) | 28.7 dB | 26.5 dB |

### The negative prompt

NVIDIA's examples pass their recommended negative prompt, `assets/negative_prompt.json` (a JSON description of what
to avoid, ~3,500 tokens) as `json.dumps` writes it; the pipeline's own default is empty. The file is part of the
model repository - OpenMDW 1.1's "Model Materials" (the agreement covers the related artifacts, with no restriction on
use) - so the card ships it (`negative-prompt`) and the engine takes it when a request gives no negative
(`NS_C3_NEGATIVE=nvidia`, the default; `empty` for the pipeline's own). `prompt::py_compact` writes it as Python's
`json.dumps` does, checked against Python's own output (`C3_NEG`). Its cost in clip time (a longer prompt pass and
~3,500 more keys in the uncond pass's attention) is queued to be measured (`out/q-nvneg` against `out/q-base` on hardac1).

### Checked against the reference

`reference/cosmos3/ref.py run` drives `Cosmos3OmniPipeline.__call__` itself on brainiac's CPU (the transformer's 36
layers read from the shards one at a time as each runs) and dumps every stage; `video job check --dir DIR` (here
`c3run ... '{"kind":"check",...}'`) runs the same request through the engine and compares. Prompt "A red fox trots
across a snowy meadow at sunrise, its breath steaming in the cold air.", empty negative, seed 7, CFG 6, with sound.
Three references: **bf16** (the pipeline as shipped: bfloat16 throughout), **und8** (the same with the weights the
engine reads: the prompt pathway and the embedding rounded to int8 rows, the generation pathway exact) and **f32 und8**
(und8 computed in float32: the yardstick both bfloat16-family runs are measured against). B65, 2026-12-21.

| stage | 448x256, 17 frames, 4 steps: engine vs f32 und8 | the pipeline (bf16 und8) vs f32 und8 |
|---|---|---|
| token ids (cond 82, uncond 63) | exact | exact |
| mRoPE positions (1,980 x 3) | exact | exact |
| starting noise, vision + sound (torch.randn, CPU generator) | to the last bit but one-ulp ln/cos/sin differences (rel 3e-8) | - |
| step 0 velocity, cond: vision / sound | rel 1.7e-3 / 1.6e-3 (cos 0.999999) | rel 2.4e-2 / 1.1e-1 (cos 0.99971 / 0.9936) |
| step 0 velocity, uncond: vision / sound | rel 5.7e-3 / 2.5e-3 | rel 2.4e-2 / 1.0e-2 |
| latents after step 0: vision / sound | rel 6.6e-4 / 2.6e-4 | rel 4.2e-3 / 1.7e-2 |
| after step 1 | rel 2.0e-2 / 6.3e-3 | rel 8.2e-2 / 6.4e-2 |
| after step 3 (the end) | cos 0.980 / 0.931 | cos 0.927 / 0.908 |
| VAE alone on the reference's last latents (17 frames) | 54.7 dB (vs the pipeline's bfloat16 VAE) | - |
| sound decoder alone on the reference's last sound latents | cos 0.99949, rel 3.2e-2 (vs its bfloat16 decoder) | - |

**The engine is 15-70x closer to float32 than the pipeline itself is**: its residual stream is float32 and its
products half (11 bits of mantissa against bfloat16's 8), where the pipeline rounds everything to bfloat16. The
latents after a few guided steps differ more than the velocities do - in every pair, the pipeline against its own
float32 run too (cos 0.91 after 4 steps): guidance 6 multiplies the two passes' differences and a few large steps
from sigma 0.995 lean hard on each prediction, so rounding anywhere is carried along a trajectory that diverges
(the clips are the same scene, details moved). The sound's last latent frame (past the clip's end: 17 frames at 24
fps are 17.7 sound frames) is the most sensitive token in every run.

The tiny case (256x256, 9 frames, 2 steps) against the bf16 pipeline: ids exact, noise to the bit but ulps, velocity
cos 0.99939 / 0.99926 (vision cond / uncond), VAE alone 46.2 dB, sound decoder alone cos 0.99964. And the packed
int8 rows (`NS_C3_GEN=int8`: the whole transformer int8) against the reference rounded the same way (`--weights
int8`): velocity cos 0.99974; the int8 rows' own effect, the pipeline bf16 against itself with int8 weights: velocity
cos 0.99953, latents after 2 steps cos 0.998, clip 25.1 dB - why the generation pathway reads the exact shards by
default (they are on the 4TB drive: 30 GB, beside the 14.6 GB packed file the prompt pathway reads).

The scheduler alone: `UniPc` against diffusers' UniPCMultistepScheduler on random velocities over 4 steps, the sigmas
equal as float32 and every step's sample within 1e-4 (`sched.rs` unipc_matches_diffusers, `C3_UNIPC`).

### Speed and memory

hardac1, 2026-12-21, 832 x 480, 121 frames (5 s at 24 fps) with sound, 35 steps, guidance 6, the fox prompt below
(106 / 63 prompt tokens; 12,090 vision + 127 sound tokens a pass):

| | load | prompts | denoise (35 steps, 2 passes each) | VAE decode | sound decode | the clip |
|---|---|---|---|---|---|---|
| B65 alone | 26 s | 0.3 s | 259.6 s (7.42 s a step) | 34.3 s | 15.7 s (after the VAE) | **294.7 s** |
| B70 + B65 (cond on the B70, uncond on the B65; the VAE on the B70, the sound on the B65 side by side) | 94 s (two cards) | 0.2 s | 183.7 s (5.25 s a step) | 15.6 s | 15.6 s (beside it) | **~200 s** |
| B70 alone | 53 s | 0.3 s | 166.5 s (4.76 s a step) | 20.6 s with the sound | 8.5 s (beside it, the same card) | **187.7 s** |
| B65 alone with the silo (sound 15.7 -> 1.5 s) | 50 s | 0.3 s | 260.7 s (7.45 s a step) | 18.5 s with the sound | 1.5 s | **280.1 s** |
| B65 alone, `NS_C3_MM=int8` (int8 products) | | | 211.5 s (6.04 s a step: 1.23x) | 34.3 s | 15.7 s | 246 s |

- **A pass**: B70 2.33 s, B65 3.7 s for 12,217 tokens: the products are 2 x 6.95B x 12,217 = 170 TFLOP and the
  joint attention 4 x 12,217 x 12,323 x 128 x 32 x 36 = 89 TFLOP, so ~111 TFLOP/s on the B70, ~70 on the B65.
- **Two cards are not twice one today**: run side by side in one process, the B70's pass took 4.2 s and the B65's
  4.7-5.9 s (alone 2.33 / 3.7): the two cards' work in one process slows each other (host side: the SYCL / Level Zero
  submission path or oneDNN, not yet found). 5.25 s a step against the B70's 4.67 alone - so the card runs one card
  (`gpus: '0'`) and leaves the B65 free; `'0,1'` still works.
- **Memory** (B70 + B65 run): 22.4 / 23.2 GiB in use on the cards after the first step (19.4 GiB of weights: the
  generation pathway's 12.9 GiB of half, the prompt pathway's 6.5 GiB of int8; the rest a pass's activations and
  the prompts' keys); the VAE's decode at most 23.7 GiB in use on its card (the denoiser's activations freed first).
  One card holds both prompts' keys and the sound decoder too: ~26 GiB.
- **The prompt** runs once (0.2-0.3 s for both): the pipeline reruns it on every pass.
- The picture (frames 0, 60, 120 of the B65 clip) is the prompt's scene: a red fox trotting through snow at sunrise,
  crows, pines, the camera tracking it; the sound has footstep-like transients. The int8-products clip is the same
  scene with small changes (a crow's colour).

Prompt: "A red fox trots across a snowy meadow at sunrise, its breath steaming in the cold air. Snow crunches under
its paws and a crow calls from the pines. The camera tracks it from the side." Seed 7.

#### Two cards

In one process the two cards' passes slow each other down: run side by side from two threads, the B70's pass took
4.2 s and the B65's 4.7-5.9 s (alone 2.33 / 3.7). Two processes, one a card, the same 4-step run side by side: the
B70 3.78 s a step, the B65 7.35 s - each as fast as alone. So the slowdown is inside the process (the two devices'
submissions through one SYCL / Level Zero runtime: not the cards, the bus or the host), and the engine can put the
second card in **a process of its own** (`NS_C3_SPLIT=process`, `worker.rs`: the engine starts its own program again
with NS_C3_WORKER=1 and sends it the prompt, the rotary table and each step's tokens over pipes - 9 MB each way a
step at 480p, the velocity back). The pass with the longer prompt (NVIDIA's negative prompt: ~3,500 tokens of keys
more) stays on card 0 (the B70), the other goes to the worker. Its end-to-end run on both cards is queued (`chainE`: `diag1proc` against `diag1t`,
threads); until it is measured the split stays opt-in and the card runs on one card.

#### The silo

`kernels/video/cosmos3/silo` (oneDNN on the GPU's queue; `NS_SILO=0` turns it off):

- **The sound decoder's convolutions** on oneDNN's direct convolution (1-D conv with dilation, the transposed conv
  with its output padding) in place of the shared kernels' loops: the same result against the reference (cos 0.999493
  with and without the silo), the 5 s clip's sound **15.7 s -> 1.5 s** on the B65; the whole clip (832x480x121, 35
  steps, B65 alone) **294.7 s -> 280.1 s**.
- **Weight-only int8** (`NS_C3_MM=w8`): the packed int8 rows widened to half inside oneDNN's product (weight
  decompression, one float32 scale a row) - no half copy of the generation pathway (6.5 GB less on the card). At
  12,217 tokens a pass the products are compute-bound, so this saves memory, not time; its clip time and picture
  against the exact run are queued (`q-w8`). `NS_C3_MM=int8` (int8 x int8, nsd_int8_linear) is the one that is faster
  (1.23x, B65), a take of the same scene at 19.6 dB against the exact clip (two runs of the exact engine on the two
  cards differ by 25.0 dB: the trajectory carries rounding).
- **The VAE's convolutions**: already oneDNN's convolution primitive (`nsd_conv3d_ex`: a JIT implicit GEMM on Xe2,
  the weights reordered once) - unlike nextcuda's Edge port, whose shared path unfolded the windows (im2col) first,
  which is what its silo removed. Profiled on the B65 (121 frames): 4,365 allocations (3.05 s) and 712 waits (13.7 s,
  the GPU's work included) of an 18.5 s decode; the engine now frees a residual block's buffers at its one wait
  rather than waiting a convolution (2 of every 3 waits gone).
- **Step caching** (`NS_C3_CACHE=deepcache`, off by default): DeepCache over the layer stack - from 30% to 90% of the
  steps every 3rd step runs every layer and keeps layers 1-34's change of the residual stream, the others add it back
  and run only the first and the last layer. Approximate by construction; its clip time and picture against the exact
  run are queued (`q-dc`); it stays off unless that holds.
- **The 20-step flow schedule** (`schedule: flow`, shift 10, steps 20: the served defaults') is an option; its
  comparison with the card's 35 karras steps is queued (`q-flow20`).

### Left out, and why

- **The guardrail** (`cosmos_guardrail`: a separate package of its own models - a text classifier and a video
  content filter on top of other checkpoints): not a part of Cosmos3-Nano's weights, a port of its own; the pipeline
  runs with it off when asked (`enable_safety_checker=False`). Not cheap.
- **The action modes** (forward / inverse dynamics, policy): their DomainAware heads are in the shards (left out of
  the packed file), but each mode needs the action JSON caption the action model was trained on, the resolution tiers
  with padded canvases and the latents cropped back, action tokens with their own positions (start offset 1) and
  schedulers, and the actions written out - a robotics interface of its own beside the clip API. Not cheap; the
  encoder they need (the first frame, the clip) is now here.
- **The reasoner** (text out): the understanding pathway with lm_head and a KV-cached decode, plus the Qwen3-VL vision
  tower for pictures - an llm engine (the llm kind's contract: sessions, prompt caching) rather than a video one. Not
  cheap; the understanding pathway's code is here to start from.
- **SageAttention**: int8 queries and keys - approximate by construction, so it cannot keep the parity the user asked
  for; not tried (the joint attention is a third of a pass: ~1.1x at best from HunyuanVideo-1.5's 1.3x on its
  attention).

### Open

- **Queued on hardac1** (the GPUs were held by the GLM / Muse context runs for most of the day; each waits for its
  cards' lock, then writes `/var/mnt/4TBSSD/cosmos3-work/out/<name>.{run,log,json,mp4}`): `q-w8`, `q-dc`, `q-flow20`,
  `q-nvneg` (chainA, card 1: clip time and `compare.sh q-base ...` PSNR / contact sheet against `q-base`), `diag1t` /
  `diag1proc` (chainB2 / chainE: the two cards in one process against the worker), and the test front door
  (`testdoor.sh`: not started yet).
- **The test front door** (`testdoor.sh`, the build copy's nextsycl.conf: its own registry with cosmos3-nano-int8
  pulled `--from` the 4TB, ports 8300-8309, sockets and studio folders under cosmos3-work, containers `c3test-*`,
  its own GPU lock file; card 1 held from production with gpu_lock while it runs): video.generate, video.status and
  `/open/cosmos3-nano-int8/` through it. Not run yet.
- Production runs 002b41d9 (cosmos3-nano-int8 registered by the coordinator); a gate baseline once the user says.
- Run statistics: through the studio as every video model's (rule 9), nothing engine-specific.
