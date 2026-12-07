# dots.tts (SOAR): port record

dots.tts (studio-dots-ai, June 2026; arXiv 2606.07080) is a 2B fully continuous autoregressive text-to-speech model at
48 kHz with zero-shot voice cloning. nextsycl runs its SOAR checkpoint (`dots-studio/dots.tts-soar`, the one with the
highest speaker likeness) as the `audio/dotstts` engine (arch `dotstts`, card `model-cards/audio/dots-tts.yml`, kernels
`kernels/audio/dotstts`, silo `kernels/audio/dotstts/silo`; the faster checkpoints dots-tts-mf, dots-tts-mf-1step, dots-tts-mf-2steps).

## Sources

- **Weights**: https://huggingface.co/dots-studio/dots.tts-soar (revision 2f9b3e18, createdAt 2026-06-04):
  `model.safetensors` (4.4 GB, bf16: the LLM, patch encoder, flow head, projections), `vocoder.safetensors` (724 MB,
  float32: the AudioVAE), `speaker_encoder.safetensors` (29 MB, CAM++), `latent_stats.pt` (the latents' mean and
  variance), `tokenizer.json`. The base, MeanFlow (`-mf`, 4 steps, guidance fused into the student), one / two-step
  sCM and streaming checkpoints share the architecture; MeanFlow, one-step and two-step sCM are carded too (below).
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

## Speed and memory (2026-12-07, before the silo; B70 = GPU 0, B65 = GPU 1; half; 10 steps, guidance 1.2)

The tables below are round 1 (the shared kernels). With the silo (tuning round 2) SOAR makes 38.6 / 32.1 patches a second
on a B70 (short / long; 6.2x / 5.1x real time) and 34.2 / 28.0 on a B65; the faster checkpoints 60-102 (B70): see
"Tuning round 2" and "The faster checkpoints".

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

### Tuning round 2: the silo (`kernels/audio/dotstts/silo/`, 2026-12-07)

FireRedTTS3's recipe: a patch as two recorded SYCL graphs, everything that changes from patch to patch in device memory.
The guidance branch was already batched with the guided one (2 x 5 rows a pass, round 1).

| change | file | switch | what | numerics |
|---|---|---|---|---|
| the patch as two graphs | `lib.rs` (`generate_patches`' silo path), `dtss.cpp` (`ns_dtss_graph_*`) | `NS_DTS_GRAPH=0` (eager), `NS_DTS_FAST=0` / `NS_SILO=0` (the shared path) | graph 1: the steps' evaluations and solver updates; graph 2: the made patch through the flow head's cache (the old conditioning row and the 4 latents for every condition), the patch encoder (its window of the last latent and the 4, denormalized on the card), one LLM step, the next conditioning row, the stop head, the positions' advance. The host writes the noise, reads the patch and the two stop logits. Recorded after the first patch ran unrecorded (oneDNN's primitives made), freed at the request's end (recording ~8 ms) | - |
| positions in device memory | `dtss.cpp` `ns_dtss_qk_rope_store`, `ns_dtss_attn`; `ops.rs` `Pos`, `rope_attend`, `store_attend` | - | three ints (the flow block's, the patch encoder's, the LLM's); the q / k norm + rotary kernel also stores k and v at the row's position (the patch encoder, which has no positions, through a zero-frequency table: cos 1, sin 0, exact) | identical math |
| products straight from oneDNN | `dtsm.cpp` `ns_dtss_linear` (FireRedTTS3's `frm.cpp`, copied) | - | half rows by half weights, the result float32 (or half for the next product) from the accumulators, bias / GELU as post-ops, **deterministic** (`set_deterministic`: oneDNN's float32-out kernels otherwise sum in a varying order - the same request gave other speech; `NS_DTS_DNN_DET=0` to compare) | the shared path rounded each product's result to half first: float rounding |
| norms and attention write half | `ns_dtss_ln_mod`, `ns_dtss_attn` | - | the adaptive norm (with the gated residual) and the attention write the next product's half input: a block is 8 launches (was ~16) | the same values rounded once |
| the cache step's attention by group | `attn_rows_t` | `NS_DTS_ATTN_ROWS=0` | the 5 rows of a (condition, head) in one work-group: each key read once for the five (20 conditions x 16 heads); the evaluation (2 x 16 work-groups would idle the card) keeps a work-group a row with 16 sub-groups over a long cache (`NS_DTS_ATTN_WIDE=0`: 8) | the same order of sums |
| the LLM's prompt in two half GEMMs | `ns_dtss_split`, `ns_dtss_combine`, `lm.rs` | `NS_DTS_SPLIT=0` | each row scaled by its max / 1,024 and split into hi = half(x), lo = half(x - hi): one half GEMM of 2 x the rows (the matrix read once), recombined in float32 - the residual stream's range is why the prompt ran 8 rows a pass of the float32 decode product | prefill rows rel 4.94e-4 (4.93e-4 before) |
| the prompt's flow rows on the silo | `dit.rs` `cache_rows_fast` | - | the prompt's rows cached with the silo's kernels | float rounding |
| the solver steps | `ns_dtss_update`, `ns_dtss_block_in`, `ns_dtss_stage`, `ns_dtss_pe_in` | - | the Euler step (or sCM's affine step) writes z and its half copy; the block's and the cache's half inputs assembled in one launch each | Euler's expression unchanged |

Check (B65, d1): prefill rel 4.94e-4; flow sequence 5.7e-4 / 3.3e-4; patch 0 3.8e-4; teacher-forced patches 3.5e-3 to
8.2e-3 between builds (7.8e-3 before: each patch's error is round-off amplified by the flow, the same patches within
1e-3 to 3e-2); LLM rows 1.9e-4; stop probabilities 20 of 20 (7.6e-6). Run free with the reference's noise, the same 21
patches. Clone set (8 clips, seed 1, B65): likeness 0.959, WER 0.000 (0.960 / 0.000 before).

Where a patch goes now (`NS_DTS_PROFILE=1`; ms; short = the 3.2 s sentence, long = the 27 s paragraph's 170 patches):

| | B65 short | B65 long | B70 short | B70 long |
|---|---|---|---|---|
| shared: flow / patch encoder / LLM / caching | 22.0 / 2.3 / 5.5 / 5.7 | 26.1 / 2.6 / 5.9 / 9.6 | 19.9 / 1.9 / 5.2 / 3.7 | 23.3 / 2.2 / 5.7 / 5.8 |
| silo: graph 1 (flow) / graph 2 (the rest) | 18.4 / 10.8 | 22.3 / 13.4 | 16.2 / 9.8 | 19.1 / 12.0 |
| generation (tg), patches a second, shared -> silo | 28.2 -> 34.2 | 22.6 -> 28.0 | 32.5 -> 38.6 | 27.1 -> 32.1 |

The flow's 10 evaluations are ~150 launches each; at 1.6-1.8 ms an evaluation against the weights' 0.94 ms floor (432 MB
at 460 GB/s), the rest is the small kernels' boundaries - the graphs alone gained little (eager silo 20.7 vs graphs 21.3
patches a second on the B65 sentence, the check's count): the work, not the launching, is the limit. Graph 2's floor is
the LLM step (2.6 GB of half weights a patch, ~5.6 ms).

Tried and not kept: the five-row attention for the evaluations too (2 x 16 work-groups: flow 26.4 ms a patch at the
paragraph's end against 19.7 - too few work-groups for the card); the silo's prompt caching saves nothing measurable
(102 -> 106 ms; kept, one path).

## The faster checkpoints (dots-tts-mf, dots-tts-mf-1step, dots-tts-mf-2steps)

dots-studio published three distilled checkpoints of the same architecture (`config.json`'s DiT / LLM / VAE blocks are
SOAR's; only `model.safetensors` differs - the vocoder, speaker encoder, statistics and tokenizer are byte-identical, so
the cards share SOAR's file keys). The engine tells them apart:

- **MeanFlow** (`dots.tts-mf`, 2026-06-04): the flow head has a duration embedder (`velocity_field_predictor.duration_embedder`,
  the time embedder's twin): c = t_emb(t) + d_emb(dt) + g over `torch.linspace(0, 1, n + 1)`, one branch (guidance is
  fused into the student), z += dt v. The engine sees the embedder and samples so; the card: 4 steps (the authors' NFE).
- **One step** (`dots.tts-mf-1step`, 2026-08-10): flow matching, one Euler step, guidance 0 (its config.json's sampling
  contract). The engine's Euler path with steps 1; guidance 0 runs one branch (the unguided one's result is multiplied
  by 0). Card: steps 1, cfg 0.
- **Two-step sCM** (`dots.tts-mf-2steps`, 2026-08-10): TrigFlow at tau = pi / 2 then 1.3 (fm_sigma 0): the flow-matching
  state x / (sin + cos), time cos / (sin + cos); denoised = cos (scale fs) - sin ((cos - sin) fs - v / scale); re-noised
  at the next tau with fresh noise (the seed's next draw). `NS_DTS_SOLVER=scm`, `NS_DTS_TAU_MID=1.3` (the card's env);
  any other step count is refused. The engine folds each step into z = a z + b v + d noise (float32 coefficients from
  the reference's float32 cos / sin; `schedule` is unit-tested).
- Not carded: `dots.tts-mf-2steps-stts` (a streaming variant with its own latent statistics), `dots.tts-base`.

Clone set (the same 8 clips, seed 1, B65; WavLM likeness against the held-out clip, Whisper small WER):

| card | steps x branches | likeness | WER | per speaker (121 / 4970 / 1089 / 2300) |
|---|---|---|---|---|
| dots-tts (SOAR, silo) | 10 x 2 | 0.959 | 0.000 | 0.957 / 0.952 / 0.940 / 0.988 |
| dots-tts-mf | 4 x 1 | 0.959 | 0.000 | 0.957 / 0.937 / 0.954 / 0.987 |
| dots-tts-mf-1step | 1 x 1 | 0.957 | 0.000 | 0.951 / 0.939 / 0.952 / 0.985 |
| dots-tts-mf-2steps | 2 x 1 (sCM) | 0.952 | 0.000 | 0.941 / 0.933 / 0.949 / 0.984 |
| the real voice | | 0.969 | | |

Speed (silo, half; a warm `nextsycl audio serve`, the recording's prompt cached: the whole request as the client sees it,
WAV answer; tg from the profile: 1,000 / (graph 1 + graph 2 ms)):

| | B65 tg short / long | B65 3.2 s sentence | B65 27 s paragraph | B70 tg short / long | B70 3.2 s sentence | B70 27 s paragraph |
|---|---|---|---|---|---|---|
| SOAR, shared (before) | 28.2 / 22.6 | 1.38 s | 9.9 s | 32.5 / 27.1 | 1.07 s | 7.7 s |
| SOAR, silo | 34.2 / 28.0 | 1.09 s | 8.4 s | 38.6 / 32.1 | 0.85 s | 6.7 s |
| MeanFlow (4 steps) | 62.6 / 55.1 | 0.72 s | 5.1 s | 68.6 / 60.6 | 0.55 s | 4.1 s |
| one step | 94.2 / 85.2 | 0.59 s | 4.3 s | 102.1 / 92.9 | 0.43 s | 3.1 s |
| two-step sCM | 80.8 / 72.4 | 0.60 s | 4.2 s | 87.9 / 79.2 | 0.45 s | 3.3 s |

(6.25 patches a second is real time. The paragraph's lengths differ a little by checkpoint: 24.8-27.7 s.) With the flow
head this cheap the rest of a patch (the LLM step and the patch encoder, ~9 ms) and the request's fixed costs - the
prompt (~0.2 s: LLM prefill 95 ms with the split products, the prompt's flow rows 100 ms at 20 conditions, 15-40 ms at
1-4) and above all the AudioVAE decode (~1.5 s of the paragraph's 4.3 s on the B65) - are what is left.

## Not verified / left

- **The AudioVAE decoder** is now the largest part of a fast checkpoint's request (about 1.5 s for 27 s on the B65:
  float32 oneDNN convolutions and the anti-aliased SnakeBeta kernel, a work-item an output looping over 12 taps), and each
  new length bucket (1.28 s) pays oneDNN's primitives once a process (~1 s): windows of a fixed size after the LSTM (as
  Gepard's decoder now does) and a faster snake are the next step.
- **Int8 flow-head weights** (the evaluations read 432 MB each): about 4 ms a SOAR patch, needs its own quality check.
- **Streaming**: the reference streams the decoder (its causal state carried); the engine decodes once at the end.
- **Text normalization** (WeTextProcessing) and the language auto-detection (lingua) are not ported: the reference's
  default is no tag and no normalization; `language` adds the tag (`[EN]` ...). Write numbers as words.
- Only English checked; no long-text split (the reference has none either: up to 500 patches = 80 s, prompt included).
- The silo's split prefill makes a GEMM shape per 32 prompt rows (its primitives on first use, ~60 ms each bucket).
- The server path (`/v1/audio/speech`, saved voices) is the generic speech path and was not run against this engine;
  `nextsycl models pull dots-tts` untested (files placed by hand in /var/mnt/4TBSSD/nextsycl-models/dots-tts/soar).
