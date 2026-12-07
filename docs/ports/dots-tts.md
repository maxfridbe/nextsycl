# dots.tts (SOAR): port record

dots.tts (studio-dots-ai, June 2026; arXiv 2606.07080) is a 2B fully continuous autoregressive text-to-speech model at
48 kHz with zero-shot voice cloning. nextsycl runs its SOAR checkpoint (`dots-studio/dots.tts-soar`, the one with the
highest speaker likeness) as the `audio/dotstts` engine (arch `dotstts`, card `model-cards/audio/dots-tts.yml`, kernels
`kernels/audio/dotstts`).

## Sources

- **Weights**: https://huggingface.co/dots-studio/dots.tts-soar (revision 2f9b3e18, createdAt 2026-06-04):
  `model.safetensors` (4.4 GB, bf16: the LLM, patch encoder, flow head, projections), `vocoder.safetensors` (724 MB,
  float32: the AudioVAE), `speaker_encoder.safetensors` (29 MB, CAM++), `latent_stats.pt` (the latents' mean and
  variance), `tokenizer.json`. The base, MeanFlow (`-mf`, 4 steps, guidance fused into the student), one / two-step
  sCM and streaming checkpoints share the architecture; only SOAR is carded (see Gaps).
- **Code**: https://github.com/studio-dots-ai/dots.tts (`src/dots_tts/models/dots_tts/{model,core}.py`,
  `modules/backbone/{encoder,dit,dit_inference}.py`, `modules/vocoder/bigvgan.py`, `modules/speaker/*`, `runtime.py`).

## License

Apache-2.0 (code and weights; the CAM++ speaker encoder inside is 3D-Speaker's, Apache-2.0). Commercial use allowed.
It clones voices: clone only your own or ones you have permission to use.

## The model

```text
recording -> librosa trim (30 dB) -> 48 kHz (Kaiser sinc) -> zero-padded behind to whole patches (7,680 samples)
          -> AudioVAE encoder (causal convs 1 -> 768 over /1,920, a 4-layer LSTM, a 1x1 conv): mean, log std [t, 128]
          -> sampled (mean + noise x std), the last patch dropped, normalized (global mean / std)   -> prompt patches
          -> CAM++ (48 -> 16 kHz, Kaldi fbank, masked stats pooling with a variance floor 0.01) -> x-vector [512]
             -> xvec_proj(1.5 x x-vector): Linear 512 -> 1,024 + LayerNorm = g
LLM (Qwen2.5-1.5B, 28 x 1,536, GQA 12/2, RoPE 1e6) over "[文本]{transcript}\n{text}[文本对应语音]<|audio_gen_start|>"
    then one span row a prompt patch (the patch encoder's output in place of the span token's embedding)
patch encoder: a patch's 4 raw latents -> causal conv (k 2, stride 2) -> 2 rows -> 24 causal layers of 1,024 (RMS
    norms, MHA 16 x 64, no positions, SiLU MLP) -> the 2 rows side by side -> 1,536
flow head (DiT, 18 x 1,024, adaLN from c = t_emb(t) + g, q / k RMS norms, RoPE 1e4, GELU-tanh MLP) over the sequence
    [hidden_proj(LLM row), latent_proj(4 latents)] a patch, then [hidden_proj(LLM row), coordinate_proj(noisy patch)];
    10 Euler steps (torchdiffeq's fixed grid), guidance 1.2 against [hidden_proj(0) rows, g = 0]
EOS head on the LLM row (Linear, SiLU, Linear -> 2; softmax > 0.8): the next patch is the last
AudioVAE decoder (1x1 conv, LSTM, conv_pre with 2 latents ahead, 6 causal transposed convs x [3 AMP blocks of
    anti-aliased SnakeBeta], conv_post, clamp) over the made latents (the first, which regenerates the prompt's last
    patch, dropped) -> 48 kHz
```

Two clone modes: continuation (a recording and its transcript: the recording's latents lead the generation) and
x-vector only (the recording alone: only the speaker vector conditions the flow head). Without a recording the model
speaks in a random voice (the reference says it is meant only for fine-tuned single-speaker checkpoints): refused.

### How the engine runs it

- **The flow head's KV cache.** In the reference's eager path every Euler step recomputes the whole sequence. Every row
  before the patch's conditioning row is causal, so its keys and values depend only on earlier rows and the condition
  - which differs per step (time) and branch (speaker or none). The engine keeps a cache per (step, branch): 20
  conditions x 18 blocks, half, and after each patch runs the 5 rows that became causal (the old conditioning row and
  the patch's 4 latents) through every block for all 20 conditions at once (100 rows). An evaluation is then the block
  alone: 2 branches x 5 rows (the conditioning row and the 4 noisy latents), attending to the cache and themselves.
  This is what the reference's optimized `DiTSolver` does too (KV prefill + block steps).
- **Precision.** Matrices half on the card (bf16 -> half keeps every value but those below half's normal range), activations float32.
  The LLM's products are float32 rows against the half matrix (eight rows a pass, the decode's product), never a half
  GEMM: a Qwen2's residual stream leaves half precision's range. The LLM's and the patch encoder's caches are float32
  (half caches cost 10x in parity: LLM prefill 4e-3 -> 5e-4), the flow head's half (2 GiB+ at long lengths). The
  AudioVAE is float32 throughout, on oneDNN's convolutions.
- **Speaker.** The shared `crates/speakerenc` CAM++ on the card, with a new opt-in `std_floor` (0.1 here): the reference
  calls CAM++ with lengths, and 3D-Speaker's masked pooling floors the variance at 0.01 (without it the x-vector is 9e-2
  off). Other engines keep floor 0 (unchanged). The reference crops a random 10 s of a longer recording for CAM++; the
  engine takes the first 10 s.
- **Determinism.** The prompt's latent sample and the flow's noise come from the request's seed (splitmix64 +
  Box-Muller), not torch's generator: a run matches the reference only when the check feeds it the reference's noise.

## Check

`nextsycl audio check <dump> --dir <model dir> --stages tokens,speaker,frontend,vae,prefill,patches,free,codec,speed`
against `reference/dotstts/ref.py` (the package's own code, float32 on the CPU, optimize off; its noise recorded).
Input: LibriSpeech 121's 8.46 s clip and transcript, text "Please remember to bring your notebook tomorrow.", seed 42,
10 steps, guidance 1.2; 21 patches (3.2 s). B65.

| stage | result |
|---|---|
| schedule ids (37, then the spans) | identical |
| trim + 48 kHz resample of the WAV | rel 4.2e-7 |
| 48 -> 16 kHz (CAM++'s input) | rel 5.9e-8 |
| fbank | rel 2.4e-6 |
| x-vector (card) | rel 3.1e-6 (4.3e-6 from its own fbank) |
| g = xvec_proj(1.5 x x-vector) | rel 1.5e-7 |
| AudioVAE encoder: mean / log std | rel 3.2e-5 (cos 1.000000) |
| AudioVAE decode of the prompt's means | rel 1.4e-6 |
| patch encoder over the prompt (48 patches) | rel 4.4e-4 |
| LLM prefill rows (85) | rel 5.2e-4 (cos 1.000000) |
| flow sequence after the prefill, guided / unguided | rel 6.0e-4 / 3.3e-4 |
| patch 0 (the first flow evaluations; the regenerated prompt patch) | rel 4.6e-4 |
| patches, teacher-forced (the reference's patches fed back, its noise) | 21 of 21; rel 7.8e-3 all, 3e-4 to 3e-2 each |
| LLM row after each patch | rel 1.9e-4 |
| stop probabilities | 20 of 20, largest difference 3e-6 |
| decode of the reference's latents (3.2 s) | rel 9e-7 |

Run free with the reference's noise, the same 21 patches come out; the first four within 6e-4, then the run takes its
own path (as two precisions of the reference do).

Findings on the way: the CAM++ variance floor (above); `latent_stats.pt` is pickle protocol 2, whose arrays' bytes are
`_codecs.encode(latin-1 text)` strings (read without Python, `read_stats`); `torch.load` of it needs weights_only=False.

## Clone quality

Four LibriSpeech speakers (121, 4970, 1089, 2300), each cloned from one clip and its transcript, two sentences each,
seed 1, B65, after the tuning below. Likeness: WavLM-base-plus-sv x-vector cosine against a held-out clip of the speaker
(`reference/libratts/score.py`, same-speaker threshold about 0.86); words: Whisper small's WER.

| system | likeness (mean of 8) | WER (mean of 8) |
|---|---|---|
| dots.tts SOAR, recording + transcript | **0.960** (0.932-0.990) | **0.000** |
| dots.tts SOAR, recording alone (x-vector) | 0.950 (0.913-0.987) | 0.000 |
| dots.tts SOAR before the tuning (same clips) | 0.960 | 0.000 |
| FireRedTTS3 Base (fireredtts3.md, same clips) | 0.953 | 0.008 |
| Qwen3-TTS Base, in-context (libra-tts.md) | 0.961 | 0.008 |
| AuK (auk.md) | 0.967 | |
| the real voice (the cloned clip against the held-out one) | 0.969 | |

Per speaker (mean of the two sentences): 121 0.957, 4970 0.952, 1089 0.944, 2300 0.989; recording alone 0.952, 0.939,
0.924, 0.983. A 27 s paragraph (one generation, two seeds): WER 0.000 and 0.028 (Whisper joined
"lighthousekeeper").

## Speed and memory (2026-12-07; B70 = GPU 0, B65 = GPU 1; half; 10 steps, guidance 1.2)

Generation (tg) is patches a second (6.25 = real time; a patch is 4 latents, 0.16 s). Prompt (pp) is the recording's
trim, resample, AudioVAE encode and CAM++ (kept for the last 4 recordings: a voice used again costs nothing).

| | B70 | B65 |
|---|---|---|
| tg, a sentence (21 patches, `--stages speed`) | 22-23 patches/s (3.6x) | 18.5-19.5 (3.0x) |
| tg, a 27 s paragraph (168 patches, `audio gen`) | 26.4 patches/s (4.2x) | 22.1 (3.5x) |
| 27 s paragraph, the whole call, a fresh process (pp + tg + decode, oneDNN's first use) | 9.0 s (3.0x) | 11.1 s (2.4x) |
| a 3.2 s sentence, warm (pp cached, decode bucket made) | 1.1 s (2.9x) | 1.4-1.5 s (2.2x) |
| pp: 8.5 s recording, first / again | 0.8 s / 0.04 s | 0.9 s / 0.06 s |
| decode: 3.2 s of speech, first of its length bucket / warm | 1.25 s / 0.17 s | 1.2 s / 0.29 s |
| on the card after load | 4.6 GiB | 4.6 GiB |
| peak on the card, a request sized for 60 s (the default; the flow head's caches and the decoder's buffers) | 8.2 GiB | 8.2 GiB |
| host memory, peak | 0.6 GiB | 0.6 GiB |

Where a patch went on the B65 before / after the tuning (`NS_DTS_PROFILE=1|2`, the queue drained after each part):
flow 55 -> 36 ms (10 evaluations: products 19.4 ms, attention 14.6 -> 5.2, q / k norm + rotary 12.1 -> 1.3, norms and
gates 4.7 -> 3.6, GELU 1.1), caching the 5 new rows for the 20 conditions 12.5 -> 5.7 ms, LLM step 7.4 -> 5.4 ms, patch
encoder 3.3 -> 2.3 ms.

### Tuning (one round, the engine's own kernels; no silo)

- `ns_audio_dts_qk_rope`: q and k of a projection in one launch, a sub-group a head (each lane a rotary pair), instead
  of FireRedTTS3's work-item-a-head `ns_audio_fr_qk_rope` twice.
- `ns_audio_dts_attn`: heads of 64 / 128 on a decode-style kernel (8 sub-groups of 16 share a row's keys with running
  softmaxes, merged in local memory; after mm3.cpp's) instead of a work-group's scores in local memory with one lane a
  feature over every key (`NS_DTS_ATTN=plain` keeps the old one).
- `ns_audio_dts_ln_mod` takes the gated residual first (x += y * gate, then the adaptive norm): one launch for two.
- The AudioVAE's convolutions run on lengths rounded up to 32 latents (1.28 s): oneDNN makes a primitive a shape, so a
  few shapes serve every request (decode 1.2 s -> 0.29 s on the B65 for 3.2 s of speech). Exact: the decoder is causal
  after conv_pre, which sees the same zeros (the padding goes in after the LSTM); the encoder's last convolution (2
  ahead) and what follows run on the real length.

Tried and dropped: a 16-row float32 decode product for the flow head's 10-row products (a silo, `dtss.cpp`): 75 ms a
patch against oneDNN's half GEMM's 55 (it filled too few work-groups for 1,024-wide outputs; with K split over
sub-groups still 71).

Bit-identical before / after the tuning on the check's patches (teacher-forced 7.81e-3 both); clone scores above.

## Not verified / left

- **Other checkpoints**: MeanFlow (`dots.tts-mf`: a duration embedder, no guidance branch, 4 steps), the fixed one /
  two-step sCM ones, base. The architecture is the same; MeanFlow needs the duration embedding and a one-branch path;
  sCM its own solver. Not ported.
- **Streaming**: the reference streams the decoder (its causal state carried); the engine decodes once at the end.
- **Text normalization** (WeTextProcessing) and the language auto-detection (lingua) are not ported: the reference's
  default is no tag and no normalization; `language` adds the tag (`[EN]` ...). Write numbers as words.
- Only English checked; no long-text split (the reference has none either: up to 500 patches = 80 s, prompt included).
- First-use cost: each new length bucket (1.28 s steps) of the decoder pays oneDNN's primitive creation once a
  process (about 1 s on the B65).
- Speed left: the flow head's products (19 ms a patch on the B65, oneDNN half GEMM at about 315 GB/s), launches (about
  250 an evaluation: a recorded graph would need the position in device memory, as FireRedTTS3's silo does), the
  decoder's LSTM (a launch a step).
- The server path (`/v1/audio/speech`, saved voices) is the generic speech path and was not run against this engine;
  `nextsycl models pull dots-tts` untested (files placed by hand in /var/mnt/4TBSSD/nextsycl-models/dots-tts/soar).
