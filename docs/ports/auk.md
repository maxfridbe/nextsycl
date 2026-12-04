# AuK: port record

AuK (Tencent Hunyuan, 2026; weights and code MIT; https://huggingface.co/tencent/AuK, revision 790742b7) is a 1.5B flow-matching speech model
whose text encoder is the Qwen2.5-Omni-3B Thinker (Qwen Research License: non-commercial). nextsycl runs it as the arch `auk`
(`audio/auk`, kernels `kernels/audio/auk`, card `model-cards/audio/auk.yml`).

## The model

- **Text encoder**: Omni Thinker. Text LLM 36 layers of 2048 (16 / 2 heads of 128, qkv bias, RoPE 1e6, FFN 11008). Audio tower 32 layers of 1280
  (20 heads), 128 mel, 200-frame chunks, avg-pool 2, ln_post, projection to 2048: it embeds the reference recording into the prompt.
  Hidden states 1..35 plus the normed layer 36 are each layer-normed (no affine), weighted by softmax(layer_weights) x layer_scale and summed.
- **DiT** (Flux2Edit): 1536, 24 heads of 64, 10 double-stream then 20 single-stream blocks, adaptive LayerNorm, q/k RMS norms, SwiGLU, GPT-J rope
  (done by reordering q/k rows at load). Euler over 32 steps, time grid with sway -1, cfg 2 (the unconditional pass has the text rows and the
  reference zeroed).
- **VAE** (BigVGAN flow VAE): 24 kHz, hop 480, 64-d latents. The encoder embeds the reference; the decoder (causal transposed convs, AMP blocks,
  anti-aliased SnakeBeta) makes the audio. Weight norm is folded on the host.

## The port

Linear layers use the shared diffusion kernels (`Nsd`); AuK-specific SYCL kernels (`ns_audio_auk_*`): adaptive LN, channels-last grouped conv
(+Mish), pool, anti-aliased snake, leaky ReLU, axpy, Euler step. Tower, text encoder and DiT run in half with float32 accumulation; the VAE in
float32. Clone length: `seconds` else guessed from the text (or the reference transcript).

## Parity (PyTorch float32 CPU reference, `reference/auk/ref.py`; `nextsycl audio check DUMP --dir ...`, B70)

| stage | rel error | cos |
|---|---|---|
| log-mel | 8.1e-7 | 1.000000 |
| audio tower rows (100) | 6.6e-4 | 1.000000 |
| prompt ids (147) | identical | |
| Thinker layer 1 / 18 / 36 | 6.5e-4 / 3.7e-4 / 4.1e-3 | 1.000000 / 1.000000 / 0.999992 |
| fused text rows | 8.5e-4 | 1.000000 |
| VAE encoder mean / log std | 7.1e-7 / 1.9e-7 | 1.000000 |
| reference latents; decoded reference | 1.1e-6; 7.6e-7 | 1.000000 |
| flow v at step 0, cond / uncond | 7.6e-4 / 3.6e-4 | 1.000000 |
| flow v mid, cond / uncond | 5.9e-4 / 6.6e-4 | 1.000000 |
| generated latents (8 steps) | 2.3e-2 | 0.99974 |
| generated waveform | 4.6e-2 | 0.99894 |

The end-to-end difference is the half-precision drift of an 8-step ODE amplified by cfg 2; each stage on its own is at 1e-3 or better.

## Speed (7.9 s of speech, 32 steps, cfg 2, cloned from a 8.5 s recording; weights 9.8 GiB)

| card | prompt | flow | decode | total (after load) | speed |
|---|---|---|---|---|---|
| B70 | 1.8 s | 3.7 s | 1.4 s | 6.9 s | 1.1 x real time |
| B65 | 1.8 s | 6.6 s | 1.5 s | 9.9 s | 0.8 x real time |

Load 4 s (page cache warm). Video memory in use was not measured (the xe driver exposes no sysfs counter here); weights are 9.8 GiB, the card says 12.5 GiB as an estimate.

## Clone quality (Libra evaluation's four LibriSpeech speakers, two sentences each, seed 1; WavLM x-vector likeness to a held-out clip, Whisper-small WER)

| system | likeness (mean of 8) | WER |
|---|---|---|
| AuK, reference + transcript | 0.967 | 0.000 |
| AuK, reference only | 0.967 | 0.000 |
| Qwen3-TTS Base, in context | 0.961 | 0.008 |
| Qwen3-TTS Base, x-vector | 0.953 | 0.000 |

Per speaker (121 / 4970 / 1089 / 2300), AuK with transcript: 0.964 / 0.958 / 0.956 / 0.988. With the same-speaker threshold near 0.86 all are clones; AuK is at or slightly above Qwen3-TTS Base.

## Open

Instruction-designed voices (`--instructions`) were not scored. Chinese was not tested. No streaming. Video memory not measured.
