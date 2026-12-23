# Libra-TTS: port record

Libra-TTS (Ekam, 2026; Apache-2.0) is Qwen3-TTS-12Hz-1.7B-CustomVoice distilled to 0.3B: eight voices, sixteen
languages, twelve speaking styles, inline vocal tags, on Qwen3-TTS's own 12 Hz codec. nextsycl runs it as the arch
`libra-tts` in the Qwen3-TTS engine's crate (`audio/qwen3tts/src/libra/`), card `model-cards/audio/libra-tts.yml`.

## Sources

- **Weights**: https://huggingface.co/Ekam/Libra-TTS (revision a29b9e64): `model.safetensors` (bf16, 307M parameters),
  `config.json` (ids, voices, languages, styles, sampling), `tokenizer.json` (Qwen's BPE), `frontend/` (the English
  lexicon and abbreviation list, the Chinese rare-token list), `codec.safetensors`, `onnx/` (float32 graphs),
  `samples/` (13 clips, seed 0).
- **Code**: https://github.com/ekambrar100/Libra-TTS (`libra_tts/`: prompt.py, frontend.py, sampling.py, api.py and
  the MLX / PyTorch / ONNX backends). The PyTorch backend in float32 on the CPU is the reference.
- **The codec**: Libra's `codec.safetensors` is Qwen3-TTS's 12 Hz decoder relaid (head float32, body float16):
  `head.tr.layers.0.wqkv` and `head.cb_first` equal the speech tokenizer's `decoder.pre_transformer...` and
  `rvq_first` codebook exactly (max difference 0). The engine reads the speech tokenizer's own file
  (`nextsycl-codec12hz`; the card's `q3t-codec`, the file the Qwen3-TTS cards already pull).

## The model

| part | shape |
|---|---|
| talker | 14 layers of 2,048, 16 / 8 heads of 128 (q / k RMS norms), SwiGLU 6,144, RoPE 1e6; every projection U [out, 384] . V [384, in] |
| predictor | 5 layers of 1,024, 16 / 8 heads, SwiGLU 3,072; rank 192; its 15 heads U [2,048, 128] . V [128, 1,024] |
| embeddings | codec_emb.W [3,072, 2,048] (the voices: ids 3062-3071); pred_emb.N = A [2,048, 128] . B [128, 2,048]; text_emb = A [151,936, 256] . B [256, 2,048], then fc1 / SiLU / fc2 |
| heads | codec_head.W [3,072, 2,048]; pred_proj [1,024, 2,048] + bias |

The prompt (prompt.py): `[style] <|im_start|>assistant\n` (text only), six control positions (text tts_pad x5,
tts_bos; codec think, think_bos, the language's id, think_eos, the voice's id, pad), the text and tts_eos (codec pad),
tts_pad + codec bos. A frame: the first code from codec_head on the last hidden state (repetition penalty 1.05 over
the first codes used, the end held back two frames, ids 2048-3071 but the end suppressed, temperature 0.5, top-k 50),
the predictor over [proj(h), proj(codec_emb(c0))] then one code a position; the frame fed back as its 16 embeddings
summed plus tts_pad's text row. The draws are libra_tts' seeded Gumbel draws: argmax(logits + noise), the noise a
hash of (seed, frame, group, token) - the same speech for a seed on every backend, here too.

## The port

- **Low-rank kept**: each projection is two products, x . V^T then . U^T. A layer's q / k / v share one V product
  (their V factors stacked, 1,152 rows), gate / up another; each U reads its slice of it. The music engine's decode
  product takes K a multiple of 256, so the U factors are padded with zero columns (384 -> 512, 192 -> 256, 128 -> 256)
  and read past their slice (multiplied by zero: exact); a prompt's wide pass copies each slice out first. 702 MiB of
  weights on the card (half).
- **Embeddings**: the 15 residual codebooks' tables are made at load from their factors (A . B on the card in float32,
  kept half: 126 MiB) beside codec_emb in one table; text_emb's A rows are read from the file a token at a time.
- **Front end** (`front.rs`): the English lexicon's IPA hints and letter-by-letter abbreviations, the Chinese rare
  tokens split, sentence and 20 s utterance splitting, language runs by script, the run-on-silence cut (end_run_on),
  0.3 s between utterances. Japanese is read as written (the reference's kana pass is OpenJTalk, C++; it is optional
  there too).

## Parity

`reference/libratts/ref.py` (libra_tts' PyTorch backend, float32, CPU) dumps an utterance's front end, prompt, the
last prompt row's hidden state and logits, its codes and their decode (its ONNX decoder); `nextsycl audio check DIR
--model libra-tts` compares (B70, 2026-12-03):

| dump | draws | prompt rows (rel) | last hidden (rel) | first logits (rel) | free run: frames identical | forced: first codes / other codes differing | speech (rel) |
|---|---|---|---|---|---|---|---|
| en, nina | greedy | 1.7e-4 | 7.4e-4 | 5.5e-4 | 44 of 56 | 0 / 2 of 840 | 1.8e-4 |
| en, bob (18 words) | greedy | 1.9e-4 | 6.1e-4 | 4.3e-4 | 10 of 106 | 0 / 6 of 1,590 | 2.6e-4 |
| de, omar | greedy | 1.9e-4 | 6.5e-4 | 4.4e-4 | 12 of 48 | 0 / 3 of 720 | 2.5e-4 |
| zh, aliya | greedy | 1.8e-4 | 6.8e-4 | 4.9e-4 | **48 of 48** | 0 / 0 of 720 | 1.9e-4 |
| es, jon | greedy | 1.9e-4 | 5.5e-4 | 3.8e-4 | 2 of 56 | 0 / 0 of 840 | 1.8e-4 |
| en, nina | seed 0 | 1.7e-4 | 6.9e-4 | 6.5e-4 | 9 of 53 | 0 / 1 of 795 | 2.2e-4 |
| en, sofia, warm + slow | seed 3 | 1.9e-4 | 1.1e-3 | 7.8e-4 | 21 of 59 | 0 / 1 of 885 | 1.5e-4 |
| fr, nina | seed 1 | 1.9e-4 | 9.2e-4 | 7.6e-4 | 25 of 60 | 0 / 1 of 900 | 1.4e-4 |
| zh, maya | seed 2 | 1.8e-4 | 5.9e-4 | 4.3e-4 | 38 of 49 | 0 / 1 of 735 | 1.6e-4 |
| en, sam: NIH, NASA, Porsche, 3:45 pm | seed 0 | 2.1e-4 | 5.8e-4 | 4.4e-4 | 34 of 68 | 0 / 2 of 1,020 | 2.1e-4 |

Cosines 0.999-1.000 throughout.

- The front end's utterances and token ids, and the prompt's layout, are identical in all ten.
- **Forced** (the reference's frames fed, each draw compared with the model's own draw from the same noise): the
  first code agrees in every frame of all ten; the residual codes in all but 0-6 of 720-1,590.
- **Free runs** follow the reference's codes exactly until the first near tie (zh greedy: all 48 frames identical);
  after one, the read goes its own (equally valid) way - half-precision weights, KV cache and table rows against the
  reference's float32 (as Qwen3-TTS's own port, docs/audio.md).
- The codec: 1.4-2.6e-4 against the reference's ONNX decoder (its float16 body).

## Speed

`audio check --stages speed` (the frames from the prompt, sampled or greedy, then the decode) and `audio gen` (seed 7,
nina, English; the time after the load, the run-on cut and the 0.3 s gaps included), 2026-12-03/04:

| card | what | speech | time | frames / s | real-time factor |
|---|---|---|---|---|---|
| B70 | one utterance's frames (ten dumps, 3.8-8.5 s each) | - | - | 79-95 | 0.13-0.16 (frames alone; 6.3-7.6x) |
| B70 | a sentence, "Good morning. The bread is still warm." | 3.0 s | 0.6 s | - | 0.20 (5x) |
| B70 | a 66-word paragraph | 25.0 s | 6.5 s | - | 0.26 (3.8x) |
| B70 | 336 words | 122.3 s | 22.1 s | - | 0.18 (5.6x) |
| B65 | one utterance's frames (en2-greedy, en-acr-s0) | - | - | 71-73 | 0.17-0.18 (5.7-5.8x) |
| B70 | through the audio server: a cheerful 6 s line with a tag | 5.4 s | 0.85 s | - | 0.16 |

The card holds 2.1 GiB in a run (702 MiB of weights, the codec in float32, its encoder). A frame is ~1,500 small
kernels on the shared products (14 + 5 x 15 layer passes) and 16 read-backs for the host's draws: ~11 ms, where its
~0.5 GB of weights would read in ~1 ms - the launches and the read-backs are the time, not the bandwidth. A
paragraph pays the codec's first use of new chunk lengths (1.2-1.7 s once). The reference's own numbers (README): an
RTX 3090 8.7x a sentence at a time, 72x on long text by decoding 64 utterances at once.

## Cloning

The model has no speaker encoder: a voice is one row of codec_emb.W in the prompt's voice slot, and only eight rows
were trained. Three ways to put another voice there were tried, against Qwen3-TTS Base's own clones of the same
recordings.

**Method 1 - the x-vector (no training).** Qwen3-TTS Base's speaker encoder (ECAPA-TDNN, `speaker.rs`, on the card through the shared `crates/speakerenc`; `NS_Q3T_SPK=host` for the host path) on Libra's
own 13 sample clips (`reference/libratts/xvec.py`): every clip's x-vector is nearest the row of its own voice (13 of
13), at cosine 0.92-0.95 - but every row is 0.90-0.95 from every clip (the rows are 0.98-0.99 like each other, norm
14.4 against the x-vectors' 16-18), and the own row wins by 0.001-0.011. So the rows live in the x-vector space (the
CustomVoice teacher's speakers were x-vector rows), but a voice's identity is a small part of them. A ridge map from
x-vector to row, fitted leave-one-voice-out on the eight voices, predicts the rows' mean (cosine 0.986-0.997 to every
row; the nearest is never the held-out voice): too few voices to learn a map. Put in the voice slot as it is (`--ref-audio`
with the card's optional `speaker` file), the x-vector does move the voice toward the speaker by the ECAPA (0.949,
above any built-in voice's 0.933), but not by an independent judge (WavLM, below).

**Method 2 - enrolment** (`reference/libratts/enroll.py`; on the GPU in nextsycl since 2026-12-04, below: `nextsycl audio voice enroll NAME --arch libra-tts`): the
model frozen (libra_tts' PyTorch, float32, CPU), the voice row alone trained by Adam so the speaker's recordings'
12 Hz codes (Qwen3-TTS's speech tokenizer: the codec Libra speaks) are likely after their transcripts' prompts -
teacher-forced cross-entropy of every frame's first code and the end, plus 0.5 x the fifteen residual codes'
under the predictor (64 frames a clip). ~2 minutes of LibriSpeech a speaker (11-14 utterances of 4-20 s), the last
held out; 200-300 steps of up to 800 frames, lr 0.01 cosine; 10-20 minutes on 16 CPU threads. The held-out clip's
first-code cross-entropy falls from 1.26-1.67 nats (the nearest built-in voice) to 0.71-1.30 from the x-vector start,
0.82-1.42 from the nearest built-in voice's row.

**Method 3 - in context**: the recording's transcript ahead of the text, its codec frames (the codec's encoder,
`nextsycl-codec12hz`) after the prompt, as if the model had said them; the new frames continue them, decoded with
them and cut off (as Qwen3-TTS Base does it). `--opt-in-context 1` with `--ref-audio` and `--ref-text`; the default for
an enrolled saved voice (the audio server hands its recording and transcript along).

**The evaluation** (`reference/libratts/score.py`): four LibriSpeech test-clean speakers (121 and 4970 female, 1089
and 2300 male; LibriVox recordings, public domain), each cloned from one 8.5-14.6 s utterance (enrolment: ~2 minutes
of others), two new sentences each, seed 1, English. Likeness: cosine of microsoft/wavlm-base-plus-sv x-vectors
against a **held-out** utterance of the speaker (not the one cloned from; its same-speaker threshold is ~0.86; the
speaker's own two clips: 0.969); ECAPA: the cosine by Qwen3-TTS Base's speaker encoder (method 1's own: biased toward
it); words: Whisper small's WER. "Best built-in" picks the likeliest of the eight voices per speaker by the WavLM score
itself (an oracle); "nearest built-in" the voice method 2 starts from (the lowest cross-entropy on the speaker's
recordings: aliya, sofia, bob, omar).

| system | likeness (WavLM) | 121 / 4970 / 1089 / 2300 | ECAPA | WER |
|---|---|---|---|---|
| the speaker's own other clip (the ceiling) | 0.969 | 0.960 / 0.975 / 0.947 / 0.995 | 0.995 | - |
| best built-in voice (oracle: picked by this score) | 0.878 | 0.881 / 0.882 / 0.842 / 0.909 | 0.933 | 0 |
| nearest built-in voice (by cross-entropy: method 2's start) | 0.871 | 0.881 / 0.875 / 0.842 / 0.886 | 0.937 | 0 |
| the voice whose row is nearest the x-vector | 0.750 | 0.649 / 0.621 / 0.842 / 0.886 | 0.935 | 0 |
| **1** x-vector in the voice slot | 0.751 | 0.693 / 0.889 / 0.780 / 0.642 | 0.949 | 0 |
| 1, x-vector x 0.85 (the rows' norm) | 0.747 | 0.704 / 0.898 / 0.785 / 0.602 | 0.947 | 0 |
| **2** enrolled, from the x-vector (200 steps) | 0.836 | 0.871 / 0.875 / 0.861 / 0.738 | 0.945 | 0 |
| 2, enrolled from the nearest voice (300 steps) | 0.815 | 0.882 / 0.876 / 0.806 / 0.698 | 0.943 | 0.006 |
| **3** in context, the x-vector as the voice | 0.846 | 0.884 / 0.893 / 0.852 / 0.755 | 0.962 | 0 |
| 3, in context, the x-vector's nearest voice | 0.800 | 0.785 / 0.665 / 0.877 / 0.873 | 0.957 | 0 |
| **2 + 3**: in context, the row enrolled from the nearest voice | **0.922** | 0.962 / 0.896 / 0.912 / 0.917 | 0.968 | 0 |
| Qwen3-TTS Base (1.7B), x-vector clone | 0.953 | 0.959 / 0.939 / 0.936 / 0.979 | 0.988 | 0 |
| Qwen3-TTS Base, in context | 0.961 | 0.942 / 0.961 / 0.960 / 0.982 | 0.985 | 0.008 |

- **Method 1 aligns but does not clone**: the x-vector is nearest its own voice's row, and the ECAPA (its own
  encoder) hears the speech move toward the speaker - but WavLM rates it 0.75, below the built-in voices (0.87-0.88)
  and 0.20 below Qwen3-TTS Base's x-vector clone: off the eight trained rows, the model's voice is not the x-vector's.
- **Method 2 alone** gains on method 1 (0.836) and fits the speaker's codes better (held-out cross-entropy 12-22%
  down) but stays at or below the nearest built-in voice: the row learns what makes the recordings' codes likely (the
  room, the reading) more than who is speaking.
- **In context with an enrolled row** is the clone: 0.922 (0.962 for speaker 121, above Qwen3-TTS Base's own 0.942
  and 0.959), word-for-word speech, 0.03-0.04 below Qwen3-TTS Base on average (a 0.3B model, eight voices of
  training). The voice slot matters: the same prefix behind the x-vector's nearest voice gives 0.80.
- **Through the audio server** (a saved voice, `"voice": "lib121"`): enrolled by `nextsycl audio voice enroll lib121
  --arch libra-tts --steps 40` from its one 8.5 s clip in 20 s on the CPU, then spoken with its recording in context
  (the default for an enrolled voice): 0.932, Whisper word for word; with `"options": {"in-context": "0"}` 0.859.

## Enrolment on the GPU

Method 2 runs in nextsycl itself (2026-12-04): `nextsycl audio voice enroll NAME --arch libra-tts [--gpu N]` (a saved
voice), `nextsycl audio libra-fit --clips CLIPS.json --out ROW.npy` (enroll.py's command line, several recordings).
No Python: enroll.py stays in reference/ as the check the GPU fit was measured against (the CLI's `--python` path that
ran it was removed 2026-12-23 - no PyTorch in any runtime path).

- **What runs** (`audio/qwen3tts/src/libra/enrol.rs`): each recording's 12 Hz codes from the codec's encoder (on the
  card), its transcript's prompt (enroll.py's: words joined, the English lexicon's hints, the voice slot empty), the
  model in float32 on the card (1.2 GiB: talker, predictor, heads, the text projection; codec_emb and the residual
  codebooks' A factors on the host, where the clips' rows are gathered). A step: the talker forward over prompt +
  frames with every layer's activations kept (normed inputs' 1/rms, q / k before and after their norm and rotation,
  v, the softmax, the gate and up products), codec_head and the cross-entropy of every first code and the end; 64
  frames' [proj(h), the frame's own codes 0..14] through the predictor and its 15 heads; then backward through both
  - activations only, the weights frozen - to the voice slot's row. Adam (torch's) on the host; enroll.py's cosine
  learning rate, clip order and frame draws (SplitMix64 here; `--plan` replays numpy's).
- **Kernels** (`kernels/audio/qwen3tts/silo/lts.h`, in the qwen3tts silo): oneMKL's float32 products (row-major, its
  standard compute mode; `NS_LIBRA_ENROL_MODE` names a faster one), and plain kernels written for this fit - RMS norm
  and its backward, per-head q / k norm with rotary positions and its backward, causal attention (GQA, a work-group a
  query row, the scores in local memory) and its backward (dq from a query row's ds, dk / dv summed over a key row's
  later rows and its query heads), SwiGLU, cross-entropy with its gradient in place, gather / scatter. The math is
  written once over a `Dev` trait: the GPU's, and a plain-Rust one on the host that the unit tests check by finite
  differences on a tiny random Libra (the gradient against central differences on coordinates and a random
  direction).
- **Parity**: enroll.py's draws written out by `reference/libratts/plan.py` and replayed (`--plan`), the reference's
  codes (`--codes`) - the same steps as the CPU fit:

| fit | clips, steps | loss curve (max diff) | held-out ce0 CPU / GPU | row: cosine, rel diff | fit: CPU / B70 / B65 |
|---|---|---|---|---|---|
| artist (a saved voice, 15 s) | 1, 150 | 1e-4 | 1.80902 / 1.80902 | 1.000000, 6.5e-6 | 68.7 / 5.5 / 9.0 s |
| bob (16.6 s) | 1, 150 | 1e-4 | 0.88970 / 0.88970 | 1.000000, 2.5e-5 | 73.2 / 5.6 s / - |
| ambassador-delenn (15 s) | 1, 150 | 1e-4 | 1.15741 / 1.15741 | 1.000000, 2.4e-5 | 72.3 / 5.6 s / - |
| astronomers (15 s) | 1, 150 | 0 | 0.86255 / 0.86255 | 1.000000, 1.3e-5 | 69.3 / 5.5 s / - |
| LibriSpeech 121 (14 clips, x-vector start) | 14, 200 of 800 frames | 1e-4 | 1.30435 / 1.30434 | 1.000000, 1.7e-4 | 590.9 / 41.0 s / - |

  The built-in voices' losses and the nearest voice agree too (sam, bob, bob, bob, aliya). The codec's encoder on the
  card against the reference tokenizer's cached codes: 2,375 of 2,377 frames identical (one frame of astronomers, one
  of 121's 14 clips); with the encoder's codes the fitted rows stay at cosine 0.9999 / 0.9997.
- **Speech** (seed 1-3, one sentence, the CPU-fitted row against the GPU's own fit - its own draws, cosine
  0.985-0.999 to the CPU's; WavLM likeness against the voice's recording, gate.py): enrolled alone 0.690 (CPU) /
  0.712 (GPU), 4 voices; enrolled + in context 0.818 / 0.799 over 12 runs each - that gap is one run (bob, seed 1:
  the GPU row's run went on to 17 s of babble, WER 1.0; the CPU rows' runs fail likewise elsewhere: ambassador-delenn
  seeds 1-3 WER 0.77-0.91, artist seed 3 WER 1.0); seeds 2-3 alone 0.802 / 0.842. In context the reads are fragile
  with either row; the fit itself is the reference's.
- **Speed**: a 15 s saved voice, 150 steps: 5.5 s on the B70, 9.0-9.3 s on the B65; the whole command from the host
  (the container started, the model read, the codes, the built-in voices' losses, the fit) 7.2 s on the B70, 10.5-12.6 s
  on the B65. enroll.py: 64-78 s on 16 CPU threads. 14 LibriSpeech clips x 200 steps: 41 s against 591 s.
- **Memory**: the weights 1.2 GiB and ~(24K + 16 n) floats a position a layer of activations (n: the longest clip's
  prompt + frames): ~2.5 GiB for a 15 s clip.

## Cloning off (2026-12-04)
The user's 23 platform voices (one 5-17 s recording each, enrolled on the GPU) were spoken by every method on two new
lines and scored with WavLM likeness against the recording (gate.py; the recording is also the clone's source, which
favours the in-context methods and Qwen3-TTS Base) and Whisper words:

| method | likeness, line 1 / line 2 | wrong words (WER > 0.2), of 23 |
|---|---|---|
| nearest built-in voice | 0.700 / 0.698 | 0 / 0 |
| 1 x-vector in the voice's place | 0.646 / 0.719 | 0 / 0 |
| 2 enrolled row | 0.681 / 0.681 | 0 / 0 |
| 3 in context (x-vector row) | 0.762 / 0.786 | 3 / 5 |
| 4 enrolled row + in context | 0.800 / 0.804 | 9 / 7 |
| Qwen3-TTS Base, in context | 0.958 / 0.933 | 0 / 0 |

In context, Libra often reads the recording's own transcript aloud before (or instead of) the new text. The user turned
cloning off: the card has neither `clone` nor `enrolled` (the front door routes no saved voice or recording to it, and
its enrolment job refuses it), and the engine refuses a reference or an enrolled row unless NS_LIBRA_CLONING=1. The
code (x-vector, enrolment on the GPU, in context) stays for experiments.

## Left

- **Speed**: the frame on the device as one graph with the draws there (Qwen3-TTS's silo does it for its dense layers:
  a low-rank layer and libra_tts' hash-Gumbel draw need their own silo ops), and a decode product for K a multiple of
  128 (the U padding costs ~17% of a frame's weight reads); several utterances of a long text decoded together (the
  reference's 64-utterance batches).
- **Precision**: the KV cache, the weights and the residual tables are half; free runs part from the reference at near
  ties (the forced runs agree). A float KV cache would move the first difference later.
- **Japanese**: kanji are read as written (the reference's OpenJTalk kana pass is C++, not brought in).
- **Cloning**: in context with an enrolled row is the one that reaches Qwen3-TTS Base's likeness; the x-vector alone
  does not. The front door's enrolment page button is Voxtral's only: Libra's enrolment is the command
  (`nextsycl audio voice enroll NAME --arch libra-tts`, on the GPU since 2026-12-04, above); the door's job runs it
  too (wired; not tried on the live door). A saved voice with no transcript cannot
  be enrolled (Whisper's transcript is not taken automatically yet). Four speakers and two sentences each: listen
  before relying on it.
- **The card**: not registered or pulled on hardac1; `clone` is left out of its speech list (the x-vector alone is
  below the built-in voices), so the front door sends a saved voice to Libra only when it is enrolled for it (and, as for Voxtral, models that clone come first) or the request names the model.
