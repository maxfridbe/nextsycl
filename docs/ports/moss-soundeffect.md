# MOSS-SoundEffect v2.0: port record

MOSS-SoundEffect v2.0 (OpenMOSS / MOSS AI, May 2026) makes sound effects from a description: nature, city scenes,
creatures, human actions, short musical clips, 48 kHz mono, up to 30 s. nextsycl runs it as the `audio/mosssfx` engine
(arch `mosssfx`, card `model-cards/audio/moss-soundeffect-v2.yml`, guide `model-cards/guides/moss-soundeffect.md`, silo
`kernels/audio/mosssfx/silo`, page `wfe/mosssfx`).

## Sources

- **Weights**: https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0 (revision 517659da, createdAt 2026-05-25), a
  diffusers-style folder: `transformer/diffusion_pytorch_model.safetensors` (5.66 GB, **float32**, 825 tensors),
  `text_encoder/` (Qwen3-1.7B, two shards 3.44 + 0.62 GB, bfloat16), `tokenizer/tokenizer.json`, `vae/vae_128d_48k.pth`
  (1.49 GB, float32). On hardac1: `/var/mnt/4TBSSD/nextsycl-models/moss-soundeffect-v2` (13.2 GB in all).
- **Code**: https://github.com/OpenMOSS/MOSS-TTS, `moss_soundeffect_v2/` (commit 6d24d68): `pipeline_moss_soundeffect.py`,
  `diffsynth/pipelines/wan_audio.py`, `diffsynth/models/{wan_audio_dit,wan_video_dit,dac_vae,qwen3_text_encoder}.py`,
  `diffsynth/prompters/wan_prompter.py`, `diffsynth/schedulers/flow_match.py`.
- **ilintar's GGUF** (https://huggingface.co/ilintar/moss-soundeffect-gguf, revision b5556f20, for pwilkin's OpenMOSS
  C++/GGML runtime): `moss-soundeffect-2.0.gguf` (4.07 GB: the Qwen3 text encoder) and `moss-soundeffect-2.0.extras.gguf`
  (2.99 GB: the DiT, the DAC decoder, the scheduler's settings). Downloaded beside the original
  (`/var/mnt/4TBSSD/nextsycl-models/moss-soundeffect-v2-gguf`) but **not used**: its README calls it "BF16 without an
  intermediate FP16 cast", yet upstream's DiT is float32, so the GGUF's DiT is bfloat16-rounded (not bit-identical) -
  the engine reads the original files and keeps the DiT in half, finer than bfloat16. Its tensor names and the VAE's
  folded weights and `snake.inv` (1 / (alpha + 1e-9)) would make a GGUF loader a small addition.

## License

Apache-2.0 (weights and code; the text encoder is Qwen3-1.7B's, Apache-2.0). Commercial use allowed. The GGUF repository
says Apache-2.0 as well.

## The model

```text
prompt -> "{prompt.strip()} duration: {round(s, 1):.1f}s" -> ftfy, html.unescape x2, whitespace collapsed
       -> Qwen3 tokenizer, padded / cut to 512 with a mask -> Qwen3-1.7B (28 x 2048, GQA 16/8, RoPE 1e6): hidden_states[-1]
          (the final-normed state), rows past the prompt zeroed                                   -> context [512, 2048]
negative prompt "" -> no tokens -> context all zero
noise: torch.randn((1, 128, 1500), generator=CPU manual_seed(seed))     (always a 30 s latent: max_inference_seconds)
FlowMatchScheduler(shift 5, sigma_min 0, extra_one_step): sigmas = shift(linspace(1, 0, N + 1)[:-1]), timesteps x 1000
N Euler steps (100):  v = v_neg + 4 (v_pos - v_neg);  x += v (sigma_next - sigma), the last to sigma 0
   WanAudioModel (1.3B): patch_embedding (1x1 conv 128 -> 1536), 30 DiT blocks (Wan 2.1's: adaLN from t_mod, q / k RMS
   norm over all 1,536, 1-D RoPE theta 1e4 over the whole head, cross-attention to text_embedding(context) unmasked over
   all 512 rows, GELU-tanh MLP 8960), head (LN, modulation + t, Linear 1536 -> 128)
DAC decoder (continuous): post_quant_conv 1x1 -> conv k7 128 -> 2048 -> 5 blocks (strides 8, 5, 4, 3, 2: Snake, transposed
   conv k 2s, 3 residual units dil 1/3/9) -> Snake, conv k7 64 -> 1, tanh       -> 48 kHz, 960 samples a frame (50 Hz)
the waveform cut to int(48000 s) samples
```

Findings on the way (also sent to the CUDA port's agent):
- The pipeline denoises the full 30 s latent for every request and cuts the waveform: a 1 s and a 30 s clip cost the same.
- The cross-attention sees all 512 context rows: the zeroed padding rows go through text_embedding to one constant row
  (its biases), and the attention is not masked - so the padding is part of the model's conditioning, kept here.
- The VAE checkpoint is a plain weights file (data.pkl holds only OrderedDict, FloatStorage and `_rebuild_tensor_v2`;
  `torch.load(weights_only=True)` reads it): `{state_dict (weight_g / weight_v), metadata.kwargs}` - encoder_dim 128,
  encoder_rates [2, 3, 4, 5, 8], latent 128, decoder_dim 2048, decoder_rates [8, 5, 4, 3, 2], continuous. Read here by
  `nextsycl_gguf::pth` without Python.
- The odd strides' transposed convolutions have output_padding 1: every block is exactly stride x its input.
- transformers 4.57's Qwen3 `hidden_states[-1]` is the normed last state (the reference checks `te_last` = `te`).

### How the engine runs it

- **Text encoder** (`te.rs`): the prompt's tokens only (right padding + causal: the padded rows never reach the valid
  ones), zero rows to 512. The checkpoint's bfloat16 matrices converted to half (`NS_MSFX_TE_DT=f16`, default): rel
  8.2e-4 against the float32 reference, against 1.2e-2 with bfloat16 products; the residual stream float32, the products
  into it written float32 (a Qwen3's residual leaves half's range); a non-finite output is refused with a pointer to
  bfloat16.
- **DiT** (`dit.rs`): the shared kernels (nsd: oneDNN products and fused attention, layer / RMS norms, rotary, gated
  adds) in half from the float32 checkpoint (`NS_MSFX_DT=bf16` for the reference's own autocast type); since the speed
  round (below) the silo's fused products, norms and rotaries and the flash self-attention by default
  (`--opt-dit-kernels shared --opt-attention batch` is the path described here). The adaLN's
  modulated norm is the shared layer norm with weight 1 + scale and bias shift. The shared rotary rotates the halves (i,
  64 + i), Wan the adjacent pairs: the self-attention's q / k rows (weights, biases, norm weights) are reordered in each
  head at load (evens first), which leaves q . k unchanged. The two guidance branches run as one batch of 3,000 rows
  through the products and the self-attention (`attention_batch`), each with its own context's keys and values, made
  once a request (30 blocks x 512 rows a branch). The time embeddings of all steps are made at once (float32 products).
  The guidance and the Euler step are on the host (1.5 MB a step each way).
- **Noise**: torch's CPU `randn` rebuilt (`sample.rs`: mt19937 seeded with the seed's low 32 bits, 24-bit uniforms,
  ATen's `normal_fill` over blocks of 16): a seed gives the reference's own noise (rel 1.8e-7: libm's against ATen's
  vectorized log / sincos), so the whole clip can be checked against the reference and a seed means the same sound
  in both.
- **VAE** (`vae.rs`): float32, weight norms folded at load (float64), the convolutions on the silo's oneDNN primitives
  (`kernels/audio/mosssfx/silo/msfxs.cpp`, a copy of ACE-Step's silo: a transposed convolution as its stride phases).
  Only the frames asked for and 16 more are decoded (`NS_MSFX_DECODE_MARGIN`; `full` decodes the 30 s): the decoder's
  receptive field is a few frames, and the samples kept equal the whole latent's decode to 7e-7.
- **Prompt text** (`sample.rs`): the pipeline's suffix with Python's round-half-even to a tenth, html.unescape (the
  common named and numeric entities) twice, whitespace collapsed; ftfy's `fix_text` is not applied (plain text is
  unchanged by it; mojibake repair is not ported).

## Check

`nextsycl audio check <dump> --dir <model dir> --stages tokens,noise,sigmas,te,ctx,time,dit,steps,free,vae,clip`
against `reference/mosssfx/ref.py` (the package's own pipeline, float32 on the CPU, torch 2.14, transformers 5.19 in the
reference venv; shims stand in for ftfy and audiotools). Prompt "A dog barking loudly in a park.", 10 s, seed 0, cfg 4,
shift 5. B70.

| stage | 10 steps | 100 steps |
|---|---|---|
| tokens (17) and the text | identical | identical |
| noise (torch randn, rebuilt from the seed) | rel 1.8e-7 | |
| sigmas | identical | |
| text encoder (half; bfloat16: 1.2e-2) | rel 8.2e-4 | |
| DiT text embedding of the context | rel 3.2e-4 | |
| time embedding / projection, step 0 | rel 1.8e-7 / 2.1e-7 | |
| DiT step 0: patch embedding, block 0, block 29, head | 1.1e-7, 1.6e-4, 2.0e-4, 3.5e-4 | |
| velocity, each step teacher-forced (prompt / empty branch) | 3.5e-4 to 4.1e-4 | step 0: 3.5e-4 |
| guided velocity (v_neg + 4 (v_pos - v_neg)) | 1.2e-3 to 1.9e-3 | step 0: 1.2e-3 |
| free run from the reference's noise: latents | rel 1.2e-3 | **rel 6.9e-4** (cos 1.000000) |
| VAE decode of the reference's latents, 30 s / 10 s + margin | 7.5e-7 / 7.1e-7 | 5.5e-7 / 5.3e-7 |
| **the whole clip** (prompt to waveform, the seed's own noise) | rel 7.4e-3 | **rel 2.2e-3** (cos 0.999998) |

So the engine makes the reference's sound for a seed, not just a sound like it. Also run: a Chinese prompt (6 s) and a
~200-token prompt (finite through the half text encoder).

## Speed and memory (2026-12-23; B70 = GPU 0, B65 = GPU 1; 100 steps, cfg 4)

Every clip is a 30 s latent, so the time hardly depends on the length asked. Through `audio serve` (a request as a client
sees it, the WAV written), a warm server:

| | B70 | B65 |
|---|---|---|
| an 8 s clip | 14.4 s (0.56x real time) | 21.2 s |
| a 30 s clip | 13.9 s (2.2x real time) | 20.6 s |
| a 10 s clip, `audio check --stages clip` (no server) | 13.5 s (0.74x) | |
| a DiT step (both branches, 2 x 1,500 rows) | 132 ms | |
| VAE decode: 10 s + margin / 30 s | 0.47 s / 0.55 s | |
| text encoder (17 tokens) | 15 ms | |
| on the card loaded / at the peak of a 30 s clip | 5.8 / 8.3 GB | 5.8 / 8.3 GB |
| load (files in the page cache) | ~10 s | |

A DiT step is ~8.6 TFLOP (two branches x 30 blocks x 144 GFLOP: the MLP 83, q / k / v / o 28, the cross q / o 14, the
self-attention 14, the cross-attention 5): 132 ms is ~65 TFLOPS of half products, about a third of the B70's 183.5
(the speed round below found a quarter of the step in the small kernels).

## Speed round (2026-12-24, the B65)

A DiT step's parts on the shared kernels, each synced (`--opt-profile`, `NS_MSFX_PROFILE`), ms a step on the B65:

| part | shared kernels (before) | silo (after) |
|---|---:|---:|
| small kernels: 4 layer norms, the q / k / cross-q RMS norms, 2 rotaries, 3 gated adds a block | **51.7** | 11.7 (no gated adds: fused) |
| q k v products | 15.5 (three) | 15.4 (one of 4,608) |
| self-attention | 18.1 (oneDNN's batched kernel, both branches copied to its layout) | 14.5 (the flash kernel a branch, q k v where the product left them) |
| o product + the gated residual add | 9.6 | 7.1 (the add an epilogue) |
| cross q product / cross-attention | 5.4 / 5.6 | 5.6 / 5.6 |
| cross o product + the residual add | 9.0 | 7.1 |
| MLP up + GELU | **53.3** | 30.2 (GELU an epilogue, before the rounding to half) |
| MLP down + the gated residual add | 32.5 | 31.8 |
| patch, head, copies, the host | 0.8 | 0.4 |
| **a step (synced / as it runs)** | 201.4 / 200 | 129.5 / **124** |

The shared layer norm gives a row one work-item looping over its 1,536 values twice (3,000 rows: a few thousand
work-items for the card); the shared product writes the 8,960-wide MLP middle in half for a GELU pass to read and write
again, and every residual add reads the product's half output back. The silo (`kernels/audio/mosssfx/silo/dit.cpp`,
`dit.rs` `Plan`) does what the profile asked:

- **products with fused epilogues** (the trellis2 silo's `mm.cpp`, copied and changed): oneDNN with the bias, then
  GELU-tanh before the rounding to half (MLP up), or binary_mul by the gate and a sum into the float32 stream (o, cross
  o, MLP down: the residual add, the output never written in half); one q k v product of 4,608 (q and k reordered as
  before, then concatenated with v at load);
- **a fused modulated layer norm**: a sub-group of 32 a row, the row in registers (the trellis2 silo's `norm.cpp`),
  weight 1 + scale and bias shift as before;
- **Wan's q / k RMS norms and the rotary positions in one pass** over the fused product's rows (q and k at once, in place,
  in float32 between them: one rounding to half instead of two), the rotary table one row a position (made once a
  request, no longer a host computation and a 1.5 MB upload every step);
- **the self-attention through the flash kernel** (`nsd_attention_qk`, libnextsycl-flash.so) a branch at a time on q k v
  at their offsets in the fused rows (stride 4,608), instead of oneDNN's batched kernel and its three layout copies.

Both guidance branches were already one batch of 3,000 rows. Each change on its own, a 10 s clip through `audio check
--stages dit,steps,clip` (no server; the whole clip from the prompt to the waveform, the seed's own noise; B65):

| configuration (`dit-kernels`, `attention`, `graph`, `dit-dtype`) | s a clip | ms a step | whole clip vs upstream | DiT step 0 head / step 99 guided |
|---|---:|---:|---:|---|
| shared, batch (as before; the rotary table now made once) | 20.53 | 199-200 | 2.46e-3 | 3.5e-4 / 6.7e-3 |
| shared, flash | 20.09 | 195 | 2.19e-3 | 3.5e-4 / 6.7e-3 |
| silo, batch | 13.55 | 128 | 2.44e-3 | 3.1e-4 / 4.9e-3 |
| **silo, flash (the default)** | **13.25 - 13.37** | **124** | **2.48e-3** (2.25e-3 another run) | 3.2e-4 / 4.9e-3 |
| silo, flash, a command graph | 13.27 - 13.30 | 124 | 2.48e-3 | as above |
| int8 rows (shared int8 product, per-row activations), silo, flash | 19.28 | 188 | 1.36e-1 | 3.2e-2 / 4.3e-1 |
| int8 rows turned by Hadamard blocks of 256 (ConvRot), silo, flash | 15.54 | 150 | 1.43e-2 | 5.9e-3 / 7.4e-2 |

(The whole clip's error moves by ~1e-4 between runs of one configuration: oneDNN's and the attention's summation
order. The silo's DiT step is closer to the reference than the shared one's - block 0 8.5e-5 against 1.6e-4, the last
block 3.4e-5 against 2.0e-4 - from the half roundings it drops.)

- **The command graph** (`--opt-graph 1`): the step recorded at the second step of a request and replayed (oneDNN's
  products and the flash kernel record fine) gains nothing measurable on the B65 (four alternating runs: 13.25 / 13.27
  without, 13.27 / 13.30 with): the step is 124 ms of the card's work, its ~400 launches already hidden behind it. Off by
  default; kept for cards where the step is shorter.
- **int8** (`--opt-dit-dtype int8`, an option, not the default): the step's products (q k v, o, cross q and o, the MLP)
  as int8 rows over a float32 scale a row, through the shared int8 product (activations quantized a row on the card),
  the context's keys and values and the head in half. With plain per-row activations the activations' outliers cost
  1.4e-1 on the whole clip; turned by the shared product's Hadamard blocks of 256 (the matrices turned the same way at
  load: ConvRot, `nn.rs` `hadamard_rows`) 1.4e-2 - six times the half path's error - and still **slower** on the B65
  (15.5 s against 13.3): the shared int8 product's GEMM at these shapes (3,000 rows) runs at roughly 70-110 TOPS (estimated from the parts below),
  no faster than half's 75-82 TFLOPS here, and its GELU and residual adds are passes again (int8 products: q k v 12.5, o 11.7,
  cross q 7.2, cross o 10.9, MLP up 45.0, down 33.3 ms a step). It saves 1.06 GiB on the card (4.82 / 6.05 GiB before
  the clip / at its peak, against 5.88 / 7.11).
- **Memory** is unchanged by the round: 5.88 GiB in use before a 10 s clip and 7.11 GiB at its peak (`audio check`,
  every process), shared and silo alike; through `audio serve` 6.0 GB loaded, 8.4 GB at the peak of a 30 s clip.

Through `audio serve` on the B65 (`--opt` defaults, a warm server, the WAV written): **an 8 s clip 13.5 s, a 30 s clip
13.4 s** (they were 21.2 / 20.6 s). The products are now 97 ms of the 124 (7.5 TFLOP: 77 TFLOPS, 78% of the B65's 98.3),
the attention 20 ms, the norms 12 ms. The B70 was not measured in this round (its card was in use).

## Not done / left

- **The B70's numbers after the speed round** (its card was busy): the shared path's 132 ms a step there should drop as
  on the B65 (the same kernels, a card with 1.6x the units).
- **int8 that pays**: the step's activations quantized inside the layer norm and the GELU's epilogue, and an int8
  product of the silo's own with the residual adds as its epilogues - worth it only if oneDNN's int8 GEMM at 3,000 rows
  reaches its large-matrix rate (164-189 TOPS on the B65); today's shared int8 product does not (above).
- The 30 s latent is upstream's design; denoising only the frames asked for would be faster for short clips but is
  not what the model does (not offered).
- ftfy's mojibake repair; batching several requests (the pipeline takes a list of prompts; the engine makes one at a
  time); the DAC encoder (the pipeline's audio-to-audio path, `input_audio` / `denoising_strength`, is not in the
  upstream `__call__` of the release and not ported).
- The ilintar GGUF as an alternative file set (above).
- Not registered, deployed or pushed (the user decides); the front door's `audio.generate` reaches it through the audio
  server (instructions = the description) and the page `/open/moss-soundeffect-v2/` is `wfe/mosssfx`.
