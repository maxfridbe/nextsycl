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
- **Speaker encoder**: CAM++ runs on the card through the shared `crates/speakerenc` (`kernels/audio/speakerenc/spk.cpp`, float32; `campplus.rs` only turns the ONNX file into its plan; 26 MiB, 20 ms to load; 0.010 s for 3.3 s of speech, 0.027 s for 15.7 s, against 0.11 / 0.39 s on the host; card vs host rel 2e-6; `NS_MG3_CAMPP=host` keeps the host path). Only the kaldi fbank stays on the host. The rest of the host side: the ONNX protobuf reader (`onnx.rs`, `campplus.rs`: no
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
   are done by float32 kernels (the engine's, rows in groups of 8, or the silo's tiled one for a prompt); every other product is half with float32 sums.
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

`audio gen` of a 32 s text (cloned voice, 7 sentences, 6 fragments of the splitter; seed 1) and of one sentence (5.2 s of
speech), 2026-12-04, two runs each (they agree to 0.1 frames/s). tg = latent frames made a second (12.5 is real time), pp
= the prompt rows' time:

| | before (shared kernels) | silo (NS_SILO=0: shared kernels) | after (silo) |
|---|---|---|---|
| B70, 32 s text: tg | 49.6 frames/s (4.0x) | 51.7 | **88.0 frames/s (7.0x)** |
| B70, 32 s text: whole call | 8.6 s | | **4.9 s** (6.5x) |
| B70, one sentence: tg / whole | 1.3 s / 1.7 s | 1.3 s / 1.7 s | **0.7 s / 1.0 s** |
| B65, 32 s text: tg | 39.1 frames/s (3.1x) | 41 (sentence) | **57.7 frames/s (4.6x)** |
| B65, 32 s text: whole call | 10.7 s | | **7.3 s** |
| B65, one sentence: tg / whole | | 1.6 s / 2.0 s | **1.1 s / 1.4 s** |
| pp (104-180 rows) | 0.3 s | 0.3 s | 0.2 s (B70), 0.3 s (B65) |
| host launches a frame | about 1,300 kernels | about 1,300 | 2 command-graph launches |

("NS_SILO=0" is today's tree with the silo off: it differs from "before" only by the prompt change below.)

### Tuning (silo `kernels/audio/ming3/silo`, `audio/ming3/src/model/fast.rs`)

The frame was 20 ms, made of about 1,300 small kernels. What paid:

1. **The silo's own fused products** (`mgs.cpp`): one gemv takes half weights and float32 activations for 1, 2 or 6 rows,
   with the RMS norm read into the product (the batched sum of squares, one barrier), the GELU or SwiGLU taken out of it,
   and the residual add; the matrix is read once for its rows, two matrix rows a sub-group and eight weights a lane, K
   split over sub-groups when N is narrow. The LM's rotary + cache store is one kernel, the 1-row attention one kernel
   (a work-group a head, the position read from device memory), the DiT's rotary + grouped attention one, the flow's
   input rows (with both x_embedder dots) and its final norm + projection + guided update one each. The kernel count a frame
   fell well under the 1,300 (not counted exactly).
2. **Two command graphs** (`ext_oneapi_graph`): the LM step and the flow + aggregator + stop head are recorded once per
   session and replayed (position and noise read from device buffers, so one recording serves every frame): two launches a frame.
   The graph and direct launches of the same kernels run at the same speed (the card is the limit; a graph boundary costs
   under 1 us), so the gain is the fusion, not the launch.
3. **Prompt**: the prompt rows' down projections (the float32 ones: sums past half precision) are a tiled float32 product
   (64 rows x 32 outputs a group, each weight read once a tile of rows, not once a group of 8): 80 ms -> 42 ms of a
   fragment's first two steps. The prompt pass runs a multiple of 32 rows (the extra rows are causal-masked after the real
   ones), so oneDNN's per-shape primitives (a few ms each) are made once and reused by the next fragment, and the session
   (buffers and graphs) is kept for the next fragment: a fragment's set-up 9 ms -> 2.6 ms.

Where a frame goes now (B70, `NS_MG3_PROFILE=1`, kernels timed one at a time so each includes its own launch): the DiT is
about 70 % of it (qkv, ffn up and ffn down 28 us each, out 15 us, attention 9 us, 440 calls each a frame), the LM 11 ms of
every 100. What did not pay: rows of the matrix a sub-group 1 or 4 (R = 2 wins), 4 weights a lane, an unrolled k loop,
other sub-group targets (512 to 4,096 within 2 %). The gemv is instruction-bound, not memory-bound: re-running the 6.3 MB qkv
product with its matrix hot in cache still takes 18.5 us, and with its x reads removed the kernel took about the same.
**Left** (done in round 2 below as opt-in options): an XMX (joint_matrix) product for the DiT's 6-row products, and int8 weights.

**Exactness**: `nextsycl audio check` on the dump above, silo on: B70 worst relative error 4.95e-3 (the stage table's
6.9e-3 before), z0 7.7e-4, z per step max 8.5e-4, stop step 23, free-running cos 0.9976, speech cos 0.999996; B65 worst
3.6e-3, stop 23; NS_SILO=0 6.9e-3 as before. Clone evaluation (the four speakers, two sentences): mean likeness 0.953
(0.952 before), WER 0 on all eight; per speaker 0.964 / 0.960, 0.936 / 0.931, 0.943 / 0.940, 0.973 / 0.974.

Switches: `NS_SILO=0` (shared kernels), `NS_MG3_FAST=0` (the engine's own per-launch path, silo ops unused),
`NS_MG3_GRAPH=0` (the silo's kernels launched directly, no graphs), `NS_MG3_PROFILE=1`, `NS_MG3_TIMES=1`; round 2's opt-ins
`NS_MG3_XMX=1`, `NS_MG3_INT8=1` (tuning: `NS_MG3_XKS`, `NS_MG3_XT`, `NS_MG3_XUB`).

### Round 2: matrix-engine products and int8 weights (opt-in, off by default)

Both are options of the silo (`mgs.cpp`: `ns_mgs_xgemv`, `ns_mgs_quant8`); the default path is untouched (every number above
stands: `audio check` worst 4.95e-3 on the B70 as before, clone 0.9526 / WER 0 in this round's re-run).

- **`NS_MG3_XMX=1`**: the flow transformer's and the aggregator's products (6 and 2 rows) on DPAS, with the activations rounded to
  half. C^T = W x^T: the weight tiles (8 rows x 16 of K, read as they lie) are the A operand, the activations the B operand (16 of K
  x 16 tokens, 6 used), packed to half by a small kernel before each product (the norm is taken there) and read from cache by the
  product. A sub-group owns an 8-row tile and every 4th block of 32 K; the shares' sums are added after one barrier. The
  language model's one-row products stay on the gemv (a row of 8 DPAS rows would waste 7/8 of it).
- **`NS_MG3_INT8=1`** (the `ming3-tts-int8` card): the flow transformer's 8 blocks as per-row int8 (scale = max |w| / 127, made on
  the card at load; the half copies dropped; the aggregator's blocks keep half weights, the prompt's recording rows still run
  them on the shared path). The same DPAS product widens each int8 tile to half in local memory (exact) and scales the row's sum.
  It implies the matrix-engine product. Not done: the language model in int8 (its prompt pass runs on the half matrices through
  oneDNN, so no memory is saved, and its one-row products are 11 % of a frame).

What did not work first: staging the activations in local memory inside the product (barriers and conflicts: 56 frames/s, slower
than the gemv; each work-group staged all of K), tokens in the 16 columns with lanes striding by K, loads of 1 / 2 / 4 blocks
ahead of the DPAS (within 2 %), 2 tiles a sub-group, K split 2 or 8 ways for half weights (-3 % / -10 % against 4).

Per kernel (B70, one sentence, `NS_MG3_PROFILE=1`, each kernel timed alone with its launch): qkv 25.0 / 19.8 / 15.4 us (default /
XMX / int8), ffn up 32.9 / 23.7 / 19.0, ffn down 31.8 / 23.2 / 17.8, out 15.4 / 12.0 / 11.1.

`audio check` (reference dump, B70): the XMX stages are as good as the default's (z per step max 8.2e-4 vs 8.5e-4, latent per step
max 4.65e-3 vs 4.95e-3, stop probability 3.6e-7, aggregator row 1.6e-4 vs 5e-7 - the aggregator's half products -, stops at step 23,
free-running cos 0.9974 vs 0.9976, speech cos 0.999996). int8: z the same (the language model is untouched), **latent per step max
1.14e-1, mean 1.6e-2** (default 4.95e-3 / 1.05e-3: the flow's weights at 8 bits cost a latent about 1.6 % a step), stops at 23,
free-running cos 0.9972, speech cos 0.999996. The B65's check: default worst 3.64e-3, XMX 4.90e-3 (latent per step; stops at 23, free-running cos 0.9974), int8 1.13e-1 (mean
1.6e-2, stops at 23, cos 0.9972). The clone evaluation was run on the B70 only.

Clone evaluation (the four speakers, two sentences each, WavLM likeness / Whisper small WER, `reference/libratts/score.py`),
B70, this round's run:

| | likeness | WER | per speaker (sentence 1 / 2) |
|---|---|---|---|
| default | **0.9526** | 0 | 121 .964 / .960, 4970 .936 / .931, 1089 .943 / .940, 2300 .973 / .974 |
| `NS_MG3_XMX=1` | 0.9503 (-0.0023) | 0 | .964 / .963, .916 / .933, .943 / .941, .972 / .970 |
| `NS_MG3_INT8=1` | 0.9482 (-0.0044) | 0 | .957 / .956, .922 / .929, .940 / .934, .973 / .975 |

Both stop where the default does (frames of the eight clips 60-75 against 62-74, no babble: WER 0). The drop is inside the 0.005
bar the brief set but not inside the default's own run-to-run noise on one speaker (4970's first sentence .936 / .916 / .922);
int8 is the choice to make with that in mind.

Speed (2026-12-04, seed 1, `audio gen` of the 32 s text and of one sentence, two runs each; tg = latent frames a second, whole =
the call including the prompt and the decoder; B70 / B65):

| | default | XMX | int8 |
|---|---|---|---|
| B70, 32 s text: tg | 85-88 frames/s | 110.5 (1.27x) | **132.4 (1.52x)** |
| B70, 32 s text: whole | 5.3 s | 4.0 s | **3.3 s** |
| B70, one sentence: tg / whole | 0.7 s / 1.2 s | 0.6 s / 0.9-1.0 s | 0.5 s / 0.8-0.9 s |
| B65, 32 s text: tg | 57 frames/s | 86.5 (1.5x) | **103.2 (1.8x)** |
| B65, 32 s text: whole | 7.4 s | 5.1-5.7 s | **4.2 s** |
| B65, one sentence: tg / whole | 1.2 s / 1.5 s | 0.7 s / 1.0-1.1 s | 0.6 s / 1.0-1.1 s |
| prompt (pp) | 0.3 s | 0.3 s | 0.3 s |
| launches a frame | 2 graphs | 2 graphs | 2 graphs |

Memory: the engine's weights are 2.55 GiB (default and XMX), **2.46 GiB with int8** (the flow's blocks 0.19 GiB -> 0.1; the
rest of the checkpoint is as it was); the product's scratch is 128 KiB. As above this box exposes no per-process card memory,
so the card's 3.5 GiB stays an estimate (int8 3.4).

The same configuration serves both cards (the B65 gains more: the gemv was more instruction-bound there), so no silo variant was
made. The prompt's multi-row products were not moved to DPAS (its time is the oneDNN half products and the tiled float32 down
projection; 0.2-0.3 s of a fragment).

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

## Flow steps and guidance (study, 2026-12-04)

The flow head's Euler steps (card `defaults.steps`, 10) and guidance (`defaults.cfg`, 2.0) are the model's settings: the
card states them, the audio server puts them over the engine's coded values (steps 1..100, cfg 0..20, checked at load and
per request) and reports them on `/internal_api/info`; the speech page shows steps and guidance under Advanced for
engines with a flow stage (placeholder: the model's own). A request's `steps` / `cfg` still win. Study (B70, GPU 0,
build copy, silo kernels of aad70a4, through the audio server, seed 1, clone from the recording and its transcript):
LibriSpeech 4 speakers x 2 sentences (8 clips, ~8 s) and the user's 22 saved voices (one sentence, "I am the very model of
a modern Major-General.", ~2 s; the 23rd, `greek`, whose transcript is Greek, makes 0.3 s of sound at every setting but
cfg 2.5 and is left out). Likeness: WavLM x-vector cosine to the held-out clip / the voice's own sample; WER: Whisper small.
Differences are paired against steps 10, with their standard error.

| setting | speed, 8 LibriSpeech clips (whole call, 3 passes) | LibriSpeech likeness (d vs 10) | WER | saved voices likeness (d vs 10) | WER |
|---|---|---|---|---|---|
| steps 10, cfg 2 (default) | 6.83x real time, 85.4 frames/s | 0.9526 | 0 | 0.9234 | 0.018 |
| steps 16 | 4.88x, 61.0 | 0.9485 (-0.004 +- 0.002) | 0 | 0.9223 (-0.001 +- 0.003) | 0.018 |
| steps 24 | 3.52x, 44.0 | 0.9495 (-0.003 +- 0.003) | 0 | 0.9207 (-0.003 +- 0.004) | 0.023 |
| steps 32 | 2.77x, 34.6 | 0.9474 (-0.005 +- 0.003) | 0 | 0.9184 (-0.005 +- 0.004) | 0.023 |
| steps 10, cfg 1.5 | 6.81x, 85.1 | 0.9499 (-0.003 +- 0.003) | 0 | 0.9208 (-0.003 +- 0.004) | 0.018 |
| steps 10, cfg 2.5 | 6.79x, 84.9 | 0.9433 (-0.009 +- 0.003) | 0 | 0.9237 (+0.000 +- 0.003) | 0.027 |

(frames/s = latent frames of sound a second of the whole call, the prompt included; 12.5 frames are one second.) More steps
cost time in proportion (32 steps: 2.5x slower) and buy nothing: likeness is flat to slightly lower and the word errors do
not improve; by voice, steps 10 is the best of 10/16/24/32 for 8 of 22 voices (16: 4, 24: 6, 32: 4: noise). Guidance 1.5
and 2.5 do not help either (2.5 lowers the LibriSpeech likeness by 0.009 +- 0.003 and raised the word errors of one saved
voice). Steps 10, guidance 2 stay the card's defaults; no `ming3-tts-hq` card (nothing for it to improve). Listening clips of
five saved voices at every setting: hardac1 `/var/mnt/4TBSSD/steps-work/listen/<voice>-<setting>.mp3` (sNN = steps NN at cfg 2,
c15 / c25 = steps 10 at cfg 1.5 / 2.5, `-0-sample` = the voice's own recording).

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
