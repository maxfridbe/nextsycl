# Fun-CosyVoice3-0.5B voice conversion (audio.styletransfer)

`audio/cosyvoice` (arch `cosyvoice3`, card `cosyvoice3-vc`; Apache-2.0, FunAudioLLM): a source recording's words, timing and
delivery re-spoken in another voice, from a recording of that voice or a saved voice. It is the model's `inference_vc` path
(github.com/FunAudioLLM/CosyVoice) without its language model: the source's speech tokens go straight to the flow-matching
decoder, conditioned on the target's tokens, mel and speaker embedding. CosyVoice2 / 300M were not needed: CosyVoice3's path
works through the model's own code (below). The API is `audio.styletransfer`, the CLI `nextsycl audio convert`.

## Pipeline

```text
source  -> 16 kHz -> Whisper 128-band log mel (host, float64 FFTs) -> S3 tokenizer v3 (12-layer Whisper-style encoder, FSMN memory, FSQ) -> 25 tokens/s of 6,561
target  -> the same tokens; its 24 kHz 80-band Matcha mel [m1, 80]; CAM++ (campplus.onnx on the card) 192-d x-vector
flow    -> [target tokens, source tokens] -> embedding -> pre-lookahead conv -> x2 rows (mu) ; 10 Euler steps (cosine schedule), guidance 0.7,
           DiT: 22 blocks, 1,024 wide, 16 heads, adaLN-zero over the time embedding, causal grouped-conv position embedding;
           the made mel = the rows after the target's
hift    -> F0 predictor (causal convs) -> harmonic source (host) + its 16-point STFT -> causal convs, Snake ResBlocks -> inverse STFT, 24 kHz
```

Own kernels (kernels/audio/cosyvoice/cv.cpp, `ns_audio_cv_*`): adaLN norm, interleaved rotary, the DiT input rows, the grouped causal
conv + Mish, the FSMN memory, and the vocoder's small steps. Everything else is shared: oneDNN products / attention / convolutions
(`Nsd`, mm3's conv1d), the speaker encoder crate. The DiT runs in half (matrices and activations; an f32 residual stream), both
guidance passes as one batch of 2, every step's adaLN modulations precomputed in one GEMM; the tokenizer and the vocoder in float32.

Facts that cost time: the checkpoint's DiT rotary is F5-TTS's partial one - 64 channels of the 1,024-wide row are rotated *before*
the heads are split, so only head 0 of q and of k turn (rotating all heads gave rel 1e-1; this gives 3e-3). The reference's noise is fixed
buffers in the code (a normal table for the flow, uniform ones for the vocoder's source; `rand_ini` is unused because the phase is
downsampled between frames); the engine draws its own from the request's `seed`, and `check` forces the dumped ones.

## Parity (reference/cosyvoice3/ref.py: the model's own code, float32 on the CPU; dump of a 9.8 s source and a 12 s target)

`nextsycl audio check DUMP --model cosyvoice3-vc` (B65, B70 the same):

| stage | rel error | note |
|---|---|---|
| Whisper mel (source) | 5.8e-7 | |
| tokenizer encoder output | 1.4e-4 | tokens: 0 of 246 (source) and 0 of 298 (prompt) differ |
| fbank / CAM++ x-vector | 2.0e-6 / 5.0e-6 | |
| Matcha mel (prompt) | 5.2e-6 | |
| token embedding, speaker affine, pre-lookahead (mu) | 0 / 2.5e-7 / 4.9e-7 | |
| DiT first pass (cond, uncond) | 3.3e-3 | half matrices; cos 0.999994 |
| flow mel (10 steps, teacher-forced noise) | 2.9e-3 | cos 0.999996 |
| F0 | 9.2e-7 | |
| harmonic source | 1.7e-3 | |
| speech (HiFT, forced source noise) | 1.2e-2 | cos 0.99993 |

## Quality (LibriSpeech, 4 pairs: each speaker's held-out clip converted into the next speaker's voice, target's own prompt clip as the reference)

WavLM-base-plus-sv x-vector cosine to the target's *held-out* clip and to the source clip itself, WER of Whisper small against the
source transcript (reference/cosyvoice3/score.py), mean of 4:

| | to target | to source | WER |
|---|---|---|---|
| nextsycl (B65 / B70 output) | 0.916 | 0.694 | 4.2% |
| reference code (CPU fp32) | 0.913 | 0.695 | 4.2% |
| unconverted source vs target | 0.557 | - | - |
| target's own prompt vs held-out (ceiling) | 0.969 | - | - |

(Seed-VC's evaluation lists CosyVoice with SECS 0.844 and WER 19%; ours is a different set and a different speaker model - the
comparison to take is the first two rows.) Per pair: to_target 0.926 / 0.885 / 0.952 / 0.899, WER 0.11 / 0 / 0 / 0.06.

## Speed and memory (warm, second run in one process; NS_CV_TIMES=1 prints the stage times)

| | B70 (GPU 0) | B65 (GPU 1) |
|---|---|---|
| RTF (conversion time / source seconds), 9.6-13.1 s sources | 0.106 - 0.158 | 0.200 - 0.302 |
| first call in a process | 0.17 - 0.27 | 0.27 - 0.41 |

Stage times on the B70, a 13 s source with a 12 s target (657 mel frames): flow 1.3 s, vocoder 51 ms (0.68 s the first time: oneDNN's
first use), tokenizer + prompt prep ~0.7 s the first call only (the target's tokens / mel / x-vector are cached by its samples). The
flow dominates: about 10 TFLOP of half products and attention in 1.3 s. Not tuned yet (a silo with fused adaLN + attention is the next
step; the guidance passes could also share the target part).

VRAM: 2.4 GB peak on the card for a 13 s source (1.6 GiB weights: tokenizer f32 0.97, flow half 0.67, vocoder 0.08, CAM++ 0.03);
host RAM: peak RSS 3.0 GB (loading reads the 0.97 GB ONNX and the 1.33 GB flow.pt, freed after).

## API

```json
POST /rpc/audio.styletransfer
{"source": "upload:up_1_take1.wav", "target": "upload:up_2_narrator.wav", "seed": 7}
{"source": "<base64 WAV>", "voice": "narrator", "rate": 48000, "response_format": "wav"}
```
Answer (`wait` default): `{"created", "data": [{"url": ".../v1/audio/files/<name>.wav", "rate": 24000, "format": "wav, 32-bit float, mono", "b64_json"?}], "run": {"took", "seconds", "rate", "seed", "voice", "realtime_factor"}, "job": {...}}`.
400: no `source`, neither `target` nor `voice`, an unknown saved voice, an undecodable recording, a source over 30 s, a `model` that is not a
voice converter. Any sample rate in (resampled with the windowed-sinc resampler), channels mixed; `rate` resamples the answer.

## Gaps

Sources over 30 s are refused (no chunking yet); no streaming form; the DiT is untuned; singing and non-speech are not checked; only
the CosyVoice3 weights (no CosyVoice2 / 300M card); the noise differs from the reference's fixed buffers by design (the speech check
forces theirs).
