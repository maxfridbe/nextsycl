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

TODO

### Speed and memory

TODO

### Open

TODO
