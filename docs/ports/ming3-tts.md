# Ming-3.0-tts: port record

Ming-3.0-tts-0.5b (inclusionAI / Ant Group, 2026; MIT) speaks Chinese, English, Japanese, Korean, German, French and
Spanish (and Cantonese and Sichuanese) at 44.1 kHz. A Qwen2 language model reads the prompt and writes one hidden state a
step; a flow-matching DiT turns it into the next 64-d AudioVAE latent (12.5 a second); a stop head ends the clip.
nextsycl runs it as the arch `ming3` (`audio/ming3`, kernels in `kernels/audio/ming3`), card
`model-cards/audio/ming3-tts.yml`, guide `model-cards/guides/ming3-tts.md`. **Cloning a voice from a recording works**
(the recording's CAM++ speaker embedding and its AudioVAE latents go into the prompt, with its transcript).

## Sources

- **Weights**: https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5b (revision ffd36ab5): `model.safetensors` (bf16,
  1.48 B parameters, 2.96 GB), `campplus.onnx` (the speaker model, 3D-Speaker CAM++, Apache-2.0), `config.json`,
  `tokenizer.json`. The card pins sizes and sha256.
- **Code**: https://github.com/inclusionAI/Ming-3.0-tts (`modeling_bailingmm.py`, `fm/` the flow head and aggregator,
  `audio_tokenizer/` the AudioVAE, `tts_tasks.py` the prompts, `frontend/`). `reference/ming3/ref.py` runs it in float32
  on the CPU (transformers 4.57.3) and dumps every stage.

## The model

| part | shape |
|---|---|
| language model | Qwen2, 24 layers of 896, 14 q / 2 kv heads of 64, qkv bias, SwiGLU 4,864, RoPE 1e6, full attention; the final-normed hidden state is used (no lm_head) |
| flow head | 8 blocks of 1,024 (16 heads, RMS norm, GELU-tanh FFN 4,096, interleaved rotary), rows per branch `[t + c(z), x(history), x(y)]`; 10 Euler steps over a swayed EPSS schedule; guidance `p + (p - null) cfg`, cfg 2 |
| aggregator | cls row + latent through 8 blocks, Linear 1,024 to 896: the next input row (and the prompt's latent rows) |
| stop head | Linear(896, 2); stop when p(stop) > 0.5 and step > 3 |
| speaker | CAM++ (kaldi fbank 80 bins, FCM head, 12/24/16 dense CAM layers) 192-d, spk_head Linear(192, 896) into the `<|vision_pad|>` row |
| AudioVAE (44.1 kHz) | encoder: frames of 882, 24 Qwen2 layers (window 64) then a 4-layer aggregator over 4 frames + cls; decoder: x4 upsample, 24 layers, 3,530 head, exp magnitude and phase, ISTFT (3,528, hop 882) |

## The port

- **Own kernels** (`kernels/audio/ming3/mg3.cpp`): gemv with K = 896 (the shared ones assume other shapes), attention
  for head 64 with a window or a cache, the cache store, ISTFT preparation, the DiT's row builder, the aggregator's.
  Shared kernels (the Qwen3-TTS / VoxCPM2 / diffusion ones) are called and never changed.
- **One sync per step**: the LM, the ten DiT steps (the time embeddings are fixed per step: precomputed per session),
  the aggregator and the stop head run on the card without a read back; the host reads the latent and the stop
  probability.
- **Host**: CAM++ runs in float32 on the host from a small ONNX protobuf reader (`onnx.rs`, `campplus.rs`: no
  onnxruntime); torchaudio's resample (sinc_interp_hann) and kaldi's fbank are written out (`dsp.rs`); the text
  splitter, the task prompts (structured captions for design / emotion / dialect / IP) and the prompt layout are
  `front.rs`; the tokenizer is the shared `nextsycl-tok`.
- **Prompt budget**: the reference caches 512 positions (`MAX_CACHE_LEN`): steps <= 512 - prompt rows. A prompt that does
  not fit is refused with the numbers, not cut. A 15 s recording leaves room for about 25 s of speech.
- **Zero speaker row**: a voice made from a description or a built-in voice uses the zero row the reference's
  `use_zero_spk_emb` makes (not spk_head's bias).

### Three things the reference does that the code does not say

1. **The encoder runs four layers, not 24.** `Encoder` builds the Qwen2 stack (24 layers) and then sets
   `config.num_hidden_layers = 4` on the config it shares with the aggregator: the forward pass loops over
   `layers[:config.num_hidden_layers]`, so the checkpoint's other 20 encoder layers are never used. Running all 24 gave a
   latent mean at cos 0.79; four gives 0.999999.
2. **The LM's residual stream passes 65,504.** Layer 3's down projection takes inputs to 2e4 and sums to 7e4 (the
   residual reaches 7.4e4): half precision overflows to inf and then NaN for the rest of the prompt. The down projections
   are done by the engine's own float32 kernel (rows in groups of 8); every other product is half with float32 sums.
3. **The generation loop's 1-wide attention mask.** The reference's `sample` passes `attention_mask = ones(1, 1)` for the
   cached steps; transformers 4.57 pads it with zeros on the right to the cache length, so a step then sees only the
   first key and the speech is garbage (it ran on 40 steps and never stopped). With the mask over the whole cache (what
   the older pins, where a one-row query ignored the mask, did) the reference stops at step 23 on the dump below, as the
   port does. `ref.py` uses the full mask (`--short-mask` keeps the loop's).

## Parity

Reference dump: the library's `lingguang.wav` (3.36 s, transcript 诶，你今天有空吗？我们能不能聊聊这件事啊？) cloned, text
雨后的山谷很安静。, float32 CPU, noise recorded, 10 steps, cfg 2. `nextsycl audio check DUMP --dir MODEL`
(stages text, prompt, spk, venc, prefill, steps, decode); relative error = |a - b| / |b| over the whole array.

| stage | B70 | B65 |
|---|---|---|
| text fragments, tokenizer (13 cases), prompt tokens (104 rows) | identical | identical |
| resample to 16 kHz / 44.1 kHz | 5.9e-8 / 6.4e-7 | same |
| kaldi filter bank | 2.4e-6 | same |
| speaker embedding (CAM++, 192-d) | 3.4e-6 (cos 1.000000) | same |
| VAE encoder (mean, scale) | 3.0e-4 (cos 1.000000) | same |
| prompt embeddings | 3.9e-4 | same |
| LM last row after the prompt (z0) | 8.3e-4 | 8.6e-4 |
| z each step, teacher-forced (23 steps) | max 8.7e-4, mean 6.4e-4 | max 9.3e-4, mean 6.6e-4 |
| latent each step from the reference's z and noise | max 6.9e-3, mean 1.2e-3 | max 3.5e-3, mean 8.7e-4 |
| stop probability (absolute) | 4e-7 | 1e-7 |
| aggregator row | 7.5e-7 | same |
| free-running: stops at | step 23 (reference 23) | step 23 |
| free-running latents | mean 3.4e-2, cos 0.998 | mean ~3e-2, cos 0.997 |
| decoder speech from the reference's latents | rel 3.2e-3, cos 0.999995 | cos 0.999996 |

Free-running, the half-precision differences grow through ten Euler steps and the guidance (and through the 23 steps of
feedback) until the latents differ at the 3% level; the stop step and the speech's character agree, as two runs of the
reference in two precisions do.

## Speed

B70, `audio gen` of a 32 s text (cloned voice, 7 sentences, 6 fragments of the splitter; seed 1), 2026-12-04:
**tg** 404 latent frames in 8.2 s = **49.6 frames/s (4.0x real time)**, the whole call 32.0 s of speech in 8.5 s
(3.8x); the prompt (pp, 104-180 rows) 0.3 s; the decoder 0.1 s. B65: **39 frames/s (3.1x)**, 10.7 s for 32 s. A sentence
(5.5 s of speech) takes 1.7-1.9 s on the B70 including the model's first-call set-up. One frame is the LM step, ten DiT
steps of eight blocks (two branches) and the aggregator, one sync.

## Memory

The engine loads 2.55 GiB of weights (the checkpoint 2.96 GB less the token embedding it reads a row at a time). The
working buffers (KV cache 13 MB, the prefill rows, the DiT's 6-row blocks, the decoder's frames) add well under a GiB;
the card says 3.5 GiB. **Not measured**: this box's drivers expose no per-process card memory, so 3.5 is an estimate.

## Clone quality

Four speakers of the Libra evaluation (reference/libratts/plan.py: LibriTTS clips of 8.5-14.6 s with their transcripts),
two new sentences each, cloned from the speaker's clip and its transcript, scored by `reference/libratts/score.py`
against a held-out clip of the same speaker: WavLM-base-plus-sv x-vector cosine (same-speaker threshold about 0.86),
Whisper small WER.

| speaker | sentence 1 | sentence 2 | WER |
|---|---|---|---|
| 121 | 0.964 | 0.961 | 0 / 0 |
| 4970 | 0.929 | 0.934 | 0 / 0 |
| 1089 | 0.945 | 0.940 | 0 / 0 |
| 2300 | 0.970 | 0.969 | 0 / 0 |
| **mean** | **0.952** | | **0** |

For comparison on the same four speakers and held-out clips (the Libra evaluation's own runs): the real voice's clip
against itself 0.969, Qwen3-TTS Base in context (with transcript) 0.961, Qwen3-TTS Base x-vector 0.953. Ming-3.0-tts is
within 0.01 of Qwen3-TTS Base's clone. The same checks through the audio server (`/internal_api/v1/audio/speech`, a
base64 `ref_audio` + `ref_text`; a voice saved with `/internal_api/voices/add` and used by name): likeness 0.929 and 0.926
to the held-out clip, the transcripts word for word; a designed voice (`instructions`), a built-in voice with `[Sigh]`
(the sigh is not in the transcript: Whisper drops it; unverified by ear), Chinese and the `emotion` task transcribe
correctly. A clone without `ref_text` is refused (400) with a clear message.

## What is not ported / left

- The reference's text normalizer (WeTextProcessing FSTs: numbers, dates, units) - the same as the reference with
  `normalizer=None`; write numbers as words.
- Voice design (`task` STYLE / FREEFORM / IP) and the dialect / emotion / basic tasks are ported from tts_tasks.py and
  run (emotion and design checked by transcript); no reference dump compares them stage by stage, only the clone.
- A cloned voice from a recording without its transcript (the model does not do it).
- Streaming output; the 512-position budget means no clip beyond about 40 s a fragment (longer text is cut at clauses
  and spoken fragment by fragment).
- Quality of the non-clone tasks was judged by transcript only, not by ear or a metric.

## Licence

Ming-3.0-tts (weights and code) MIT; campplus.onnx is 3D-Speaker's CAM++ (Apache-2.0) as the checkpoint ships it. Clone
only your own voice or one you have permission to use.
