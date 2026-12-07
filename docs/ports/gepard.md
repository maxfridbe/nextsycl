# Gepard 1.1: port brief

Gepard (nineninesix.ai, 2026; arXiv 2609.04222: "GEnerative, Prosody-aware, Autoregressive text-to-speech for Realtime
Dialogue") is a small streaming speech model: English (US, UK), Spanish (Mexico), Portuguese (Brazil) and Dutch at
22,050 Hz, in a preset voice or one cloned from a few seconds of recording (no transcript). nextsycl runs gepard-1.1 as
the `audio/gepard` engine (arch `gepard`, card `model-cards/audio/gepard.yml`, kernels `kernels/audio/gepard`, silo
`kernels/audio/gepard/silo`). #4 on the speech list in TODO.md.

## Sources

- **Weights**: https://huggingface.co/nineninesix/gepard-1.1 (revision 5477fa2f, created 2026-09-05; gepard-1.0 2026-06-22):
  `model.safetensors` (1.1 GB, bf16: 555.7M parameters, half of them the 248,320 x 1,024 token table), `tokenizer.json`
  (Qwen3.5's), `gepard_config.json`. 1.1 is a GRPO pass over 1.0 that changed only the attention's q / v projections (fewer
  dropped and invented words; cloning unchanged).
- **Codec**: https://huggingface.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps (revision fc00890b): the `.nemo` (a tar of
  `model_config.yaml` and `model_weights.ckpt`, 425 MB float32 with its discriminators; encoder and decoder 239 MiB).
- **Preset voices**: https://github.com/nineninesix-ai/gepard-inference (commit eb87bc49) `ref_audio/platform_voices/ref_codes.pt`:
  42 voices' codec codes ([1, T, 32] int64, at most 15 s each): 39 platform voices (en-US Boston / New York / Bay Area,
  en-GB London, es-MX, pt-BR, nl-NL) and 3 demo clips.
- **Code**: gepard-inference (`gepard_inference/modeling.py`, `runner.py`, `ref_compressor.py`, `codec_ops.py`,
  `text_repetition.py`, `codec_wrapper.py`), NeMo's `nemo/collections/tts/modules/audio_codec_modules.py` (HiFiGANEncoder,
  CausalHiFiGANDecoder, GroupFiniteScalarQuantizer) and `nemo/collections/common/parts/utils.py` (HalfSnake).

## License

Gepard's weights, code and preset voices: Apache-2.0. The NanoCodec: NVIDIA Open Model License Agreement (June 2024) -
commercial use allowed under its terms. It clones voices: clone only your own or ones you have permission to use.

## The model

```text
recording -> 22,050 Hz, first 15 s, zeros to whole frames of 1,024 -> NanoCodec encoder (HiFi-GAN, 24 -> 768 channels,
             down 2 2 4 8 8, replicate padding) -> [32, T] -> FSQ (8 codebooks x levels 8 7 6 6) -> codes [T, 32]
preset   -> its codes [T, 32]
codes -> RefCompressor: dequantized to [-1, 1], Linear 32 -> 1,024, sinusoidal positions; 8 learned queries through 2
         Q-Former blocks (self-attention, cross-attention, SwiGLU 4,096; pre-norm RMS), RMS norm, x output_scale -> 8 rows
prompt = [8 speaker rows] [SOT text EOT] x (R - 1) [SOT text EOT SOS]     (R = ceil(16 / n) for n < 13 text tokens, at most 8)
backbone: Qwen3.5, 14 full-attention layers of 1,024 (8 query heads of 256 over 2 key heads, q / k norms, the output gated
          by sigmoid of q_proj's second half, rotary over the whole head at base 1e7, SwiGLU 3,584; norms scale by 1 + w)
each step: 32 heads (one Linear a channel: 8 / 7 / 6 / 6 codes) on the last row -> a code each, sampled independently
           (temperature 0.3); the stop head (sigmoid > 0.5, from the second frame) ends it; at most 2,000 frames
           the frame back in: 32 tables of 32 concatenated -> Linear 1,024 -> GELU -> Linear -> LayerNorm (no affine) x scale
frames -> per-dimension codes / (L / 2) - 1 -> NanoCodec decoder (causal HiFi-GAN: 864 channels, up 8 8 4 2 2, half-snake,
          residual layers of kernels 3 / 7 / 11 x dilations 1 / 3 / 5) -> 1,024 samples a frame (21.53 a second), clamped
```

Optional text guidance (the runner's `cfg_scale`): a second branch with the same speaker rows and no text
([SOT EOT SOS]); each head's logits uncond + cfg (cond - uncond); `cfg_frames` guides only the onset. Off by default
("baked into the weights" per the card).

What the port does differently from the reference, on purpose:

- Matrices half on the card (the checkpoint's bf16, exact in half), activations float32 (the reference runs bf16 on the
  GPU; the check runs it float32 on the CPU).
- q_proj's rows are reordered at load ([8 queries | 8 gates] instead of a head's query and gate side by side) and stacked
  with k / v into one product; the RMS norms' 1 + w folded into the weights.
- The frame embedding's first product is folded into its tables at load (a row a (channel, code): 224 x 1,024 on the host;
  a frame sums 32 rows), exact up to float32 summation order.
- The Q-Former's products run on the card, its attention (8 queries) and norms on the host; a voice's 8 rows are cached
  (the last 8 voices).
- Sampling is the engine's own (splitmix64 draws): a seed gives the same speech here, not the reference's.
- The reference resamples a recording with librosa (soxr); the engine with FireRedTTS3's windowed sinc.
- A long text is split into groups of sentences of about 30 words, each its own utterance, joined by 120 ms of silence (the
  reference has no splitter; the model was trained on utterances of a few seconds and its longest made clip is ~23 s).
  `split: 0` turns it off. No text normalization in either.
- Streaming: `generate_streamed` hands out sound every 32 frames (the first after 8), each piece a window of the causal decoder with its context (tuning round 2).

## Check

`nextsycl audio check <dump dir> --dir <model dir>` against `reference/gepard/ref.py` (gepard_inference and NeMo's codec
modules with NeMo's other imports stubbed, float32 on the CPU, the codec built from the `.nemo`'s own config and
checkpoint). Two dumps, B70, half weights:

- `matt`: preset `matt_boston_m`, "Please remember to bring your notebook tomorrow, because we will review every chapter
  before the exam.", temperature 0.3, seed 0, 115 frames (5.34 s).
- `clone121`: LibriSpeech 121's 8.46 s clip (121-121726-0000) cloned, "The old bridge was finally repaired after the
  storm, and the village came out to watch the first cart cross it.", 135 frames (6.27 s).

| stage | matt | clone121 |
|---|---|---|
| prompt ids (with the repetition and the specials) | identical (21) | identical (26) |
| codec encoder [32, 183] | | rel 4.4e-6 (cos 1.000000) |
| codes (FSQ) | | 0 of 5,856 differ |
| speaker rows (compressor) | rel 3.1e-4 | rel 4.3e-4 |
| prefill (29 / 34 rows) | rel 5.0e-4 | rel 5.0e-4 |
| rows drawn from, teacher-forced (116 / 136) | rel 4.8e-4 | rel 4.5e-4 |
| codebook logits | rel 3.9e-4 | rel 4.0e-4 |
| stop logits | rel 9.7e-5 | rel 8.4e-5 |
| each head's likeliest code | 3,710 of 3,712 agree | 4,348 of 4,352 agree |
| codec decoder (the reference's frames) | rel 3.2e-6 | rel 3.0e-6 |

The backbone's 5e-4 is half-weight round-off (the same with and without the silo, below); the codec, float32 on both
sides, agrees to 3e-6. Run free, a sampled utterance differs from the reference's as two seeds do.

## Speed and memory (2026-12-06; B70 = GPU 0, B65 = GPU 1; half)

Generation (tg) in frames a second: 21.5 is real time (a frame is 1,024 samples, 46 ms). Warm (`--stages speed`: the third
of three runs; the first pays oneDNN's primitives, 0.8 s), the `matt` text in `matt_boston_m` (117 frames, 5.43 s).

| | B70 shared | B70 silo | B65 shared | B65 silo |
|---|---|---|---|---|
| generation (tg), frames a second | 235.6 | 549.9 | 213.6 | 494.6 |
| x real time, generation alone | 11.0 | 25.6 | 9.9 | 23.0 |
| 5.43 s of speech, whole request (warm) | 0.537 s (10.1x) | 0.249 s (21.8x) | 0.610 s (8.9x) | 0.294 s (18.5x) |
| prompt (prefill, pp) + codec decoder, warm | 0.040 s | 0.036 s | 0.062 s | 0.058 s |
| the first request of a process (oneDNN's primitives) | 1.30 s | 1.02 s | 1.40 s | 1.19 s |
| a 15 s recording's clone, first use (codec encoder + compressor) | | 0.7 s | | |
| launches a frame | about 200 | 1 graph of about 80 nodes | | |
| on the card after the runs | 1.22 GiB | 1.34 GiB | 1.22 GiB | 1.34 GiB |

The host process holds 0.64 GiB. A frame reads about 470 MB of weights (the backbone 14 x 27 MB, the heads and the frame
embedding); at 550 frames a second the B70 moves about 260 GB/s of its measured 460 GB/s - what is left is the per-frame
host round trip (the logits read back, the next embedding's first product written: about 0.3 ms) and the attention's
plain kernels.

### Tuning (the silo, `kernels/audio/gepard/silo/`)

- `gps.cpp`: the decode step as five launches a layer - FireRedTTS3's silo product copied (an RMS norm read into the
  product, SwiGLU taken out of the gate / up product, the residual added in place), and the attention of head 256 as
  three kernels that read the position from device memory (q / k norm + rotary + the cache's store; the scores; the
  softmax with the gated weighted sum).
- The step (the frame embedding's GELU / product / layer norm / scale, 14 layers, the final norm, the 225 heads, the
  position's advance) is one recorded SYCL graph, replayed each frame. Its sessions are kept between requests (at least
  256 prompt rows and 2,512 positions, so the pointers stay valid; made again larger when a prompt does not fit), one for
  the guided branch and one for guidance's text-free one; the first step runs eager so oneDNN's primitives exist before
  the recording.
- The silo gives the shared path's numbers to the printed digits (teacher-forced logits rel 3.87e-4 / 4.04e-4 both ways).
- `NS_GP_FAST=0` (or `NS_SILO=0`) runs the shared kernels a launch at a time; `NS_GP_GRAPH=0` the silo's kernels eager.

Left: the host round trip a frame could go (the 32 draws on the card, the frame embedding's rows gathered there - a
second graph per request would then run frames back to back); the attention's scores are a work-item a position.

### Tuning round 2: latency (2026-12-07)

The first request of a process cost about 1 s more than the next, and so did every request whose utterance had a length
not seen before: the codec decoder's convolutions are oneDNN's, and oneDNN makes a primitive a shape (62 of them for the
decoder's ~60 distinct convolutions, ~0.6 s on a B65). A stream handed out each group of sentences whole. Changes:

| change | file | switch | what | numerics |
|---|---|---|---|---|
| the decoder in windows | `codec.rs` (`decode`, `decode_in`, `decode_window`, `context_frames`, `windows`) | none | every decode is a window of 64, 128 or 256 frames (64: the decoder's left context, 26 frames, rounded up with 32 more): an utterance in the shortest that holds it, a longer one in 256-frame windows stepping by 230 (each window's first 26 frames the context), zeros after the last frame; one set of work buffers (the largest window's, 140 MB) kept. Three shapes, so their primitives are made once (at load) | exact by causality: an output frame depends on at most `context_frames()` frames before it (the post / pre convolutions, each stage's longest residual chain, the transposed convolution's previous input, summed in output samples). The check decodes both ways: one pass 3.4e-6 / 3.0e-6, windows 3.2e-6 / 4.0e-6 against the reference (matt / clone121) |
| streaming by frames | `lib.rs` (`speak`, `frames`' `on_frame`) | options `stream-first` (8), `stream-every` (32) | a streamed answer's first sound after 8 frames (0.37 s of speech), then every 32, each a 64-frame window ending at the newest frame | the same samples as the whole decode |
| warm at load | `lib.rs` (`warm`) | `NS_GP_WARM=0` | the decoder's three windows decoded once, the guided branch's silo session made (its step recorded), prompts of 32 / 64 / 96 / 128 rows prefilled, every preset's speaker tokens computed (42 voices kept): 2.2-2.4 s at load on a B65 | none |
| prompts in buckets | `lib.rs` (`Branch::start`, `bucket`) | none | a prompt's rows padded with zero rows to a multiple of 32 before the prefill (a few product shapes, made at load); the padded rows' cache positions are written by the steps before any step reads them, and the prompt's rows never see them (causal) | the prompt's rows through other GEMM shapes: float rounding |
| first names in the server | `glue/serve/src/audio.rs`, `home/precheck.rs`, `audio/contract` (`builtin_voice`) | none | `voice: "tara"` is `tara_bay_area_f` (a unique first name of a built-in voice, when no saved voice has that name), as the command line already took it | - |

Through `nextsycl audio serve` (B65, `response_format: pcm` at 22,050 Hz so no resampler sits in between; `ttfa.py` times
the response head, the first audio bytes and the end; the server warm except as noted):

| | before | after |
|---|---|---|
| first audio, a 4.6 s answer streamed, the first request of the process | 1.08 s | 0.058 s |
| first audio, a new text (a length not seen before) | 0.86-0.88 s | 0.048 s |
| first audio, three sentences (6.9 s) | 0.96 s (the first group whole) | 0.052 s |
| the whole 4.6 s answer, its length seen before | 0.25 s | 0.31 s |
| the whole three-sentence answer | 0.39 s | 0.49 s |
| `voice: "tara"` | 400 | 200 (`tara_bay_area_f`) |

A stream costs a little more in all (each 32-frame piece decodes a 64-frame window: about 2.5 windows of work for a 4.6 s
answer instead of one pass of its own length) and gives its first sound 15-20x sooner; an answer of a new length no longer
pays oneDNN's primitives. (The `pcm` format is always streamed by the server, so its "whole" row is a stream too; at
pcm's default 24 kHz the answer passes ffmpeg's resampler, which holds the sound to the end - ask for `sample_rate`
22050, or wav, for the first audio as above.)

`nextsycl audio check --stages speed` (B65, the `matt` text, 5.43 s of speech; not streamed):

| | before | after |
|---|---|---|
| the first request of the process | 1.19 s | 0.296 s (0.93 s with `NS_GP_WARM=0`) |
| a request again (warm) | 0.294 s | 0.296 s |
| prompt + decode | 0.058 s | 0.060 s |
| tg (frames a second) | 495 | 496 |
| load | 0.7 s | 2.2-2.4 s (the warm-up) |

The card holds the largest window's decoder buffers between requests (about 0.14 GiB more than before; the silo's
sessions were kept already). The front door's precheck takes a first name as the server does (`builtin_voice`); not
tried through :8000.

Tried and not kept: nothing measured slower; the cfg branch's session is still made on its first use (about 0.1 s).

## Clone and voice quality

Four LibriSpeech speakers (121, 4970, 1089, 2300), each cloned from one clip (`ref`, no transcript: Gepard does not take
one), two sentences each, seed 1, B70 (before the silo). Likeness: WavLM-base-plus-sv x-vector cosine against a held-out
clip of the speaker (`reference/libratts/score.py`, same-speaker threshold about 0.86); words: Whisper small's WER.

| system | likeness (mean of 8) | WER (mean of 8) |
|---|---|---|
| Gepard 1.1 | 0.943 (0.913-0.976) | 0.000 (0 words of 160) |
| Gepard 1.1, 4 presets (tara, matt, john_london, jessica_ny), same sentences | - | 0.008 (one word of 128: "before" heard as "for") |
| FireRedTTS3 Base (fireredtts3.md, same clips and sentences, with transcripts) | 0.953 | 0.008 |
| Qwen3-TTS Base, in-context (libra-tts.md) | 0.961 | 0.008 |
| the real voice (the cloned clip against the held-out one) | 0.969 | - |

Per speaker (sentence 1 / 2): 121 0.954 / 0.962, 4970 0.929 / 0.916, 1089 0.926 / 0.913, 2300 0.976 / 0.969. On these clean
read-speech clips Gepard clones better than its own report suggests (its Seed-TTS-eval SIM 0.585 is a different scorer and
set), a little below FireRedTTS3 and Qwen3-TTS Base, with no transcript.

## Served

Through the audio server (`nextsycl audio serve --dir <model dir>` in the build copy, B70, warm except the first): a preset
(`voice: tara_bay_area_f`, 3.0 s of speech, 0.87 s the first request), a clone (`ref_audio`, LibriSpeech 4970, 1.40 s with
its encoding), a streamed answer (`stream: true`, three sentences, 6.9 s of speech in 0.95 s) and an unknown voice (400, the
presets listed); Whisper writes each one's text word for word. The server checks `voice` against the keys before the
engine sees it; since round 2 it takes a unique first name too (`tara`), as the command line does.
Not deployed, not tried through the front door (:8000).

## Not verified / left

- Only English checked (the reference dumps and the scores); Spanish, Portuguese and Dutch untested here.
- CFG (`cfg` > 1) and `cfg-frames` run the second branch as the runner does (cfg 2 on the B70: 308 frames a second, the
  sentence transcribed word for word) but were not compared with a reference dump.
- Long text: the splitter is unit-tested; a multi-group request was not listened to or scored.
- Streaming carries no decoder state: each piece decodes its 64-frame window again (the context frames twice); a state
  carried between pieces would save that work (about 2.5x the decoder work of one pass on a short answer).
- No saved-voice enrolment path beyond cloning a saved voice's recording each time (cached by its samples' hash).
