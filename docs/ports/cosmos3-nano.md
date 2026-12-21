## Cosmos3-Nano (NVIDIA): the port

NVIDIA's 16B omni world model - text, pictures and video in; video with its sound, pictures, actions and text out -
ported for **text to video with sound** on the B70 / B65. `nvidia/Cosmos3-Nano` @ 2cb71cf6 (rev of 2026-12-15),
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
| B70 alone (3 steps measured: 4.67 s a step) | 45 s | - | 163 s calculated (35 x 4.67) | 15.6 s (measured on the B70 above) | ~16 s more on the same card | **~195 s** calculated |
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

#### Faster: ideas, not done

1. **Two cards in two processes** (or find the in-process contention): the B70 + B65 step would be max(2.33, 3.7) =
   3.7 s, 1.26x the B70 alone; or split the generation tokens (not the passes) across the cards.
2. **int8 products** (`NS_C3_MM=int8`, built and measured above: 1.23x on the B65 - its quality is a take of the same
   scene, not the reference's numbers); a silo GEMM with int8 weights and half activations (weight-only) would keep
   the exactness and halve the weights' bandwidth.
3. **Fewer steps**: the served defaults' flow schedule (`NS_C3_SCHEDULE=flow`, shift 10-12) at 20 steps (NVIDIA's
   served default for Edge) is 1.75x; not judged by eye yet.
4. **Step caching** (DeepCache / TeaCache over the 36 layers) and **SageAttention** (int8 q / k: the attention is a
   third of a pass): as HunyuanVideo-1.5's (1.9x and 1.3x there).
5. **The VAE's convolutions in the silo** (nextcuda's implicit GEMM made its decode 2.4x): 15.6 s on the B70 now.
6. **The sound decoder's convolutions** as GEMMs (the shared `nsd_conv1d` is a direct loop: 15.6 s of float32).

### Open

- **Not ported**: image to video and video to video (the VAE's encoder: Wan2.2's, 1.4 GB file holds it), the action
  modes, the reasoner (text out: lm_head is left out of the packed file), the cosmos guardrail, NVIDIA's prompt
  upsampler and recommended negative prompt (the card leaves the negative empty, as the pipeline's default).
- **Not registered, not deployed**; no gate baseline yet (`tooling/gate-baselines.json` has the run, no cards: record
  one once it is registered: `NS_GATE_RECORD=1`).
- The two-card contention above; the B70-alone full clip measured end to end (only its 3-step run and its decode).
- The page (`wfe/cosmos3`, the studio's `/cosmos3`) and engine C3 on video.generate are built and type-checked, not
  yet exercised through the front door (the model is not registered).
- Run statistics: through the studio as every video model's (rule 9), nothing engine-specific.
