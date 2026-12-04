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

## Speed (32 steps, cfg 2, cloned from a 8.5 s recording; weights 9.8 GiB; load 6 s, page cache warm)

Two requests: a sentence (7.9 s of speech, 396 latent frames, 1,084 rows a pass) and a ~30 s text (45.6 s of speech, 2,280 frames, 3,075 rows).
"before" is the shared kernels (`NS_SILO=0 NS_AUK_TILES=0 NS_AUK_CACHE=0`, which is what the engine was before the silo); "after" is the
default. cold: the process's first request (every kernel's first use); warm: the next. Total = prompt (pp) + flow (tg) + decode, wall,
`NS_AUK_REPEAT=2`. x real time = seconds of speech / total.

| card, request | | prompt pp | flow tg (steps/s) | total cold | total warm | x real time (cold / warm) |
|---|---|---|---|---|---|---|
| B70, sentence | before | 1.8 s cold, 0.3 warm | 3.3 s (9.6) | 6.8 s | 4.0 s | 1.2 / 2.0 |
| B70, sentence | after | 0.4 s cold, 0.2 warm | 1.7 s (18.8) | 2.7 s | 2.4 s | 2.9 / 3.4 |
| B70, 30 s text | before | 1.7 s cold, 0.3 warm | 12.6 s (2.5) | 16.8 s | 14.4 s | 2.7 / 3.2 |
| B70, 30 s text | after | 0.4 s cold, 0.3 warm | 5.3 s (6.0) | 8.7 s | 8.2 s | 5.3 / 5.6 |
| B65, sentence | before | 1.7 s cold, 0.3 warm | 5.8 s (5.5) | 10.3 s | 6.8 s | 0.8 / 1.2 |
| B65, sentence | after | 0.3 s cold, 0.3 warm | 2.5 s (12.6) | 3.8 s | 3.5 s | 2.1 / 2.3 |
| B65, 30 s text | before | 1.7 s cold, 0.4 warm | 22.2 s (1.4) | 27.3 s | 25.1 s | 1.7 / 1.8 |
| B65, 30 s text | after | 0.5 s cold, 0.4 warm | 7.7 s (4.2) | 12.6 s | 12.2 s | 3.6 / 3.7 |

A flow step is ~750 queued operations (23,968 in 32 steps, counted by `NS_AUK_PROFILE=1`) before and after: the tuning is in what they cost,
not how many there are. The host side of a step is 4 ms of a 53 ms step on the B70, so the flow is not launch-bound (a command graph would
buy nothing, and the sage attention launch cannot be recorded in one anyway: "Graph nodes cannot depend on events from outside the graph").

## Tuning (the silo, `kernels/audio/auk/silo`, library `dist/silo/libnextsycl-auk.so`; `NS_SILO=0` runs on the shared kernels)

Where the time went (B70, sentence; `NS_AUK_PROFILE=1`, each op drained): the flow step was 110 ms, of which the positional convolution of
the embedding was 54 ms (the shared `ns_audio_auk_gconv` runs an item an output over the whole 31-tap kernel from global memory); the
matmuls run at 80-104 TFLOPS and are not the problem.

| change | where | effect |
|---|---|---|
| `ns_aks_gconv`: a work-group a (group, 4 rows), the rows its taps reach in local memory, 4 x 3 sums a lane, weights laid out [group, tap, in, out] at load; same summation order | silo | step 110 -> 60 ms (embed 54 -> 4.6 ms) |
| the flow's per-step buffers kept in the context, the time sinusoids and modulations computed in place | engine | fewer allocations; host 4 ms a step |
| flow attention reads q, k, v where the projection left them (`attention_qk`, strided) instead of a copy to dense per head | engine | attention 0.42 -> 0.18 s of the flow, step 60 -> 53 ms |
| `ns_aks_attn_short`: the audio tower's 100-row attention in one kernel (the diffusion kernels build a oneDNN graph for each shape) | silo | tower 0.89 -> 0.27 s the first time |
| a recording's tower rows and VAE statistics kept (`NS_AUK_CACHE`, 8 recordings) | engine | a repeated voice's prompt 1.8 s -> 0.06 s of work |
| VAE decoder and encoder over windows of one fixed length (`NS_AUK_TILES`), run once at load | engine | the 1.2 s decoder and 0.7 s encoder kernels' first use paid at load (+2 s), not by the first request, and not again for each new length |

The decoder windows are 176 latents (48 of context, 112 given, 16 not given at the end): against the whole decode, the same 1,000 latents give
rel 5e-6 (`nextsycl audio check --stages tile`); the encoder's 224-frame windows (80 of context both ways) give rel 3e-7. Window size
matters for exactness: 128-frame encoder windows with 32 of context were rel 3.4e-3 and were dropped.

What did not pay: a SYCL command graph of the step (the sage launch cannot be recorded; the host side was never the limit); tiled decoding is
slower than one whole decode once the shapes are warm (a 45.6 s clip: 2.6 s against 1.4 s on the B70, 4.2 against 2.3 on the B65, the overlap)
and is kept for the cold shapes of a server. Left: the grouped convolution is at 4.6 ms a step against ~1.5 ms by bandwidth; the small
element-wise ops (adaln, gate add, rope, swiglu: ~25% of the flow) could be fused; the sage attention (the shared kernel) runs 33 -> 76
TFLOPS-equivalent after the copy removal but the diffusion kernels are not touched.

Exactness: the teacher-forced stages above are unchanged at their digits (tower 7.4e-4, text 8.5e-4, flow v 3.6e-4 - 8.0e-4); the end-to-end
waveform differs from the reference at 5.5e-2 - 6.0e-2 with the silo against 5.1e-2 - 6.1e-2 with `NS_SILO=0` over four runs each: the
sampler is not deterministic (sage attention, half precision), and two runs of the same build differ by ~6e-3. Clone evaluation, same four
speakers: likeness 0.9665 (reference + transcript) and 0.9672 (reference only), WER 0.000, against 0.9665 / 0.9673 and 0.000 before.

## Tuning, round 2 (flow tg = the 32 steps, warm; B70 / B65, sentence and 30 s text; each item measured on its own after the one before)

| step | B70 sentence | B70 text | B65 sentence | B65 text | kept |
|---|---|---|---|---|---|
| round 1 (before) | 1.704 s | 5.272 s | 2.536 s | 7.719 s | |
| 1. both guidance passes through the single-stream blocks as one (2x rows) | 1.673 | 5.272 | 2.478 | 7.731 | no |
| 2. `ns_aks_gconv` rewritten (silo) | 1.607 | 4.870 | 2.355 | 7.105 | yes |
| 3. fused element-wise ops (silo) | 1.467 | 4.434 | 2.096 | 6.464 | yes |
| 4. `auk-int8` card (option `NS_AUK_INT8`) | 1.256 | 4.005 | 1.889 | 5.993 | option |

Totals now (prompt + flow + decode, warm; cold = the process's first request; x real time):

| card, request | | cold | warm | x real time (cold / warm) |
|---|---|---|---|---|
| B70, sentence | round 1 / now / int8 | 2.7 / 2.5 / 2.3 s | 2.4 / 2.1 / 1.9 s | 2.9 / 3.1 / 3.4 and 3.4 / 3.8 / 4.2 |
| B70, 30 s text | round 1 / now / int8 | 8.7 / 7.8 / 7.4 s | 8.2 / 7.4 / 6.9 s | 5.3 / 5.8 / 6.2 and 5.6 / 6.2 / 6.6 |
| B65, sentence | round 1 / now / int8 | 3.8 / 3.3 / 3.1 s | 3.5 / 3.0 / 2.8 s | 2.1 / 2.4 / 2.5 and 2.3 / 2.6 / 2.8 |
| B65, 30 s text | round 1 / now / int8 | 12.6 / 11.3 / 11.6 s | 12.2 / 11.0 / 10.5 s | 3.6 / 4.0 / 3.9 and 3.7 / 4.1 / 4.3 |

(The warm totals of "now" and int8 are the measured prompt, flow and decode added; round 1's are its table's.)

1. **Batching the two guidance passes** (tried, removed). The 20 single-stream blocks (two thirds of the work) ran once over both passes' rows, the
   double-stream blocks and attention per pass (the attention kernel takes one sequence). Flow v unchanged (7.7e-4 / 3.6e-4 against 7.8e-4 / 3.6e-4).
   It buys 1.8% on the sentence and nothing on the text on the B70, 2.3% and nothing on the B65: the products are compute-bound at 1,084 rows (80-107
   TFLOPS), so reading the weights once instead of twice saves almost nothing, and it doubles the working buffers. Not kept.
2. **The positional convolution**: 4.66 ms a step for the two convolutions -> 0.82 ms (`embed` 0.149 s -> 0.026 s of the flow). Round 1's tile re-read its
   group's 1.1 MB of weights from L2 for every 4 rows (1.8 GB a convolution) and did a local-memory read per 3 multiply-adds. Now a work-group of 4
   sub-groups takes (group, 16 rows), the sub-groups split the taps and add their partial sums in local memory, a lane's outputs are lane, +32, +64
   (whole cache lines) and the inputs are read as float4: the arithmetic bound (~0.4 ms) is near. The float32 sums are added in another order (taps s, s + 4, ...
   in sub-group s, then the four partials): flow v at the digits of the noise.
3. **Fused element-wise ops**: (a) a gated residual add and the next adaptive layer norm in one kernel (`ns_aks_gate_adaln`: x += gate * product, then
   LN(x) (1 + scale) + shift to half), which also reads the product as the half the matrix multiply writes - the shared `nsd_linear` writing a float32
   result is the half product plus a widening pass - so attn out 0.159 -> 0.142 s, ff down 0.237 -> 0.215 s and adaln + gate add 0.211 -> 0.103 s of the
   flow; the next block's norm comes out of the previous block's last add. (b) q and k's RMS norm and rotation in one launch for both streams
   (`ns_aks_qk_rope`, 8 lanes a head, the partner feature through a sub-group shuffle): 0.077 -> 0.064 s. The remaining ops are at the memory's rate
   (swiglu 0.065 s, modulations 0.076 s = 1.13 GB of weights a step). `NS_AUK_FUSE=0` runs the shared kernels. Flow v: 8.0e-4 / 3.6e-4 / 6.0e-4 / 6.2e-4.
4. **int8** (`auk-int8` card, `NS_AUK_INT8=1`, never the default): the attention and MLP matrices of the 30 blocks in int8 ConvRot (Hadamard-rotated in
   groups of 256, a scale a row, activations quantized per row as they arrive: the shared `nsd_int8_linear`, as MiniMax Music's flow does); modulations,
   embeddings, the Thinker, the tower and the VAE stay as they are. Weights 9.8 -> 8.9 GiB (the Thinker is most of the rest; peak video memory was
   not measured). Quality, teacher-forced against the reference: flow v0 cond / uncond 4.9e-3 / 4.6e-3, mid 7.1e-3 / 7.1e-3 (default 8e-4 / 3.6e-4 /
   6e-4 / 6.2e-4), cos 0.99998. Clone evaluation (4 speakers x 2 sentences, reference + transcript / reference only): likeness 0.9667 / 0.9664,
   WER 0.000 / 0.000, against the default's 0.9665 / 0.9673 and 0.000 / 0.000 - unchanged within noise. The Thinker text encoder was not made int8
   (its warm prompt is 0.06 s of the 2.1 s).

Exactness of the default after round 2: `check --stages dit` 8.0e-4 / 3.6e-4 / 6.0e-4 / 6.2e-4 (round 1: 7.5e-4 / 3.6e-4 / 6.0e-4 / 6.2e-4); the clone
evaluation of the new default: likeness 0.9665 (reference + transcript) and 0.9673 (reference only), WER 0.000, as in round 1. `NS_SILO=0` is the shared
path and unchanged. Left: the modulations' 1.13 GB a step (an int8 or half-width form), the shared sage attention (0.18 s, 76 TFLOPS-equivalent), the
VAE decode (0.4 s of a sentence, 2.7 s of the text).

## Clone quality (Libra evaluation's four LibriSpeech speakers, two sentences each, seed 1; WavLM x-vector likeness to a held-out clip, Whisper-small WER)

| system | likeness (mean of 8) | WER |
|---|---|---|
| AuK, reference + transcript | 0.967 | 0.000 |
| AuK, reference only | 0.967 | 0.000 |
| Qwen3-TTS Base, in context | 0.961 | 0.008 |
| Qwen3-TTS Base, x-vector | 0.953 | 0.000 |

Per speaker (121 / 4970 / 1089 / 2300), AuK with transcript: 0.964 / 0.958 / 0.956 / 0.988. With the same-speaker threshold near 0.86 all are clones; AuK is at or slightly above Qwen3-TTS Base.

## Open

Instruction-designed voices (`--instructions`) were not scored. Chinese was not tested. No streaming. Video memory not measured. The tower's first use on a new recording length still costs ~0.3 s (its convolutions are per-shape).
