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
  adds) in half from the float32 checkpoint (`NS_MSFX_DT=bf16` for the reference's own autocast type). The adaLN's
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
self-attention 14, the cross-attention 5): 132 ms is ~65 TFLOPS of half products, most of the B70's rate - the products
are the limit, not the small kernels.

## Not done / left

- **No tuning round**: the DiT runs on the shared kernels (the silo holds the VAE's convolutions only). Small kernels
  (four layer norms a block, the norm-and-rotary passes) are a few percent at most; graphs, a fused modulated norm and
  int8 products are the candidates.
- The 30 s latent is upstream's design; denoising only the frames asked for would be faster for short clips but is
  not what the model does (not offered).
- ftfy's mojibake repair; batching several requests (the pipeline takes a list of prompts; the engine makes one at a
  time); the DAC encoder (the pipeline's audio-to-audio path, `input_audio` / `denoising_strength`, is not in the
  upstream `__call__` of the release and not ported).
- The ilintar GGUF as an alternative file set (above).
- Not registered, deployed or pushed (the user decides); the front door's `audio.generate` reaches it through the audio
  server (instructions = the description) and the page `/open/moss-soundeffect-v2/` is `wfe/mosssfx`.
