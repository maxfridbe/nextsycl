# Audio

[← nextsycl](../README.md)

MiniMax Music 3 (`audio/minimaxmusic3`): a song from its lyrics and a description of it - genre, tempo and key, mood,
the voice, the instruments, the arrangement.

```sh
nextsycl models pull minimax-music3 [--dir DIR] [--from DIR]   # --from: the checkpoint's directory, if downloaded
nextsycl audio gen "Genre: indie folk. BPM: 84. Vocals: male lead, gentle. Arrangement: acoustic guitar, banjo." \
                   --lyrics-file song.txt [--seconds 60] [--seed N] [--steps 30] [--cfg 1.7] [--out FILE|DIR] [--opt-int8 1]
nextsycl audio serve [minimax-music3] [--wfe] [--port 8087] [--host H] [--out DIR] [--gpu N]
nextsycl audio check <reference dump dir> [--stages ar,dit,voc,chunks] [--gpu N]
nextsycl audio engines | selftest [--gpu N]
```

Lyrics take structure tags on lines of their own (`[intro]`, `[verse]`, `[pre-chorus]`, `[chorus]`, `[bridge]`,
`[instrumental]`, `[solo]`, `[outro]`; text after a tag on its line is dropped, as the model was trained); no lyrics
makes an instrumental. `--seconds` is a limit: the model ends a song when it is done. The WAV carries the description,
the lyrics and the settings (its INFO chunk).

- **The pipeline**, one card: the prompt in the checkpoint's template and its classifier-free twin; the language
  model draws a semantic code a frame (25 a second, guidance 1.5, the best 50) and the depth decoder the seven residual
  codes after it, two rows a frame on the engine's own small-batch products and cached attention, the draws on the
  host; each frame's eight hidden states mixed into one conditioning row; the flow transformer makes the Flow-VAE
  latents in 200-frame windows 100 apart (30 Euler steps, guidance 1.7), each blended into the previous over their
  overlap; the decoder (DAC's, its convolutions on oneDNN) a window at a time, the overlaps cropped.
- **Checked** against MiniMax's own diffusers code (`reference/minimaxmusic3/ref.py`, float32 on the CPU, the same
  files), each stage from the reference's input: the prompt's tokens equal; the language model and the depth decoder
  over 51 frames forced to the reference's codes rel 4e-4 (half; int8 2-3e-2, cosine 0.9997); the condition 2e-6; the
  flow transformer's first velocity 1.4e-3 and the latents after 30 steps 1.2e-3; the decoder 8e-7; three windows
  with their overlaps, stitched, 3.6e-3.
- **The server** (`nextsycl audio serve`, the container `nextsycl-audio`): the reference server's endpoint - `POST
  /v1/audio/speech` with `input` (the lyrics), `instructions` (the description), `seed`, `max_new_tokens` (frames,
  25 a second) or `seconds`, and ours: `steps`, `cfg`, `options` - answering the WAV, or with `"response_format":
  "url"` JSON with its link; `/internal_api/progress` (the phase: prompt, tokens, flow, decode), `/internal_api/cancel`,
  `/internal_api/history`, `/v1/audio/files/<f>` (byte ranges, for the player).

```sh
curl localhost:8087/v1/audio/speech -H 'content-type: application/json' -o song.wav -d '{"input": "[verse]\nCity
  lights are calling out my name\n[chorus]\nTonight we run", "instructions": "Genre: funk pop. BPM: 112. Slap bass,
  brass stabs. Vocals: confident male lead.", "seed": 11, "max_new_tokens": 1500}'
```

With `--wfe` the page at `/`: the description, the lyrics with the structure tags a click away, the length, the
seed, the steps and guidance; the phase and its progress while a song is made, a cancel; each song with its player,
settings, lyrics and the card's energy (`docs/screenshots/shoot.py audio http://localhost:8087 docs/screenshots`
retakes these):

| Idle | Composing | Done |
|---|---|---|
| ![idle](screenshots/audio-wfe-idle.webp) | ![composing](screenshots/audio-wfe-running.webp) | ![done](screenshots/audio-wfe-done.webp) |

<img src="screenshots/audio-wfe-phone.webp" width="260" alt="the page at phone width">

A minute of song (`nextsycl audio gen --seconds 60`, a pop-rock description and lyrics long enough not to end
sooner, 30 steps; 2026-10-09), each card alone; its phases as `gen` reports them. VRAM: the card's use with the
model loaded, and its peak over a 20 s song (the cache and the flow stage's buffers), through the server:

| card, language model | 60 s of song | tokens (1,500 frames) | flow (14 windows x 30 steps) | decode | VRAM, loaded / peak |
|---|---|---|---|---|---|
| B70, half | 117.8 s | 71.8 s · 20.9 frames/s | 42.0 s · 0.10 s/step | 3.8 s | 19.4 / 22.7 GiB |
| B70, int8 (`--opt-int8 1`) | 88.8 s | 42.7 s · 35.2 frames/s | 42.2 s | 3.8 s | 12.3 / 15.4 GiB |
| B70, int8 + flow int8 (`--opt-dit-int8 1`) | 80.0 s | 42.5 s · 35.3 frames/s | 33.5 s · 0.08 s/step | 3.7 s | |
| B65, half | 154.8 s | 89.1 s · 16.8 frames/s | 60.7 s · 0.14 s/step | 4.8 s | the same |
| B65, int8 | 136.2 s | 70.5 s · 21.3 frames/s | 60.7 s | 4.8 s | the same |

Real time is 25 frames a second: the B70 composes faster than real time in int8. `--opt-dit-int8 1` keeps the flow
transformer's block matrices as int8 ConvRot (rotated by the 256 x 256 Hadamard matrix along their inputs, quantized
per row; activations quantized on the fly): the latents after 30 steps 8.6e-3 off the reference (half 1.2e-3), cosine
0.99996. The language model's frame reads
all of its weights and, seven times, the depth decoder's (14 GB and 8 GB a frame in half) - ~78% of the B70's
memory bandwidth. A load takes 6 s with the files in the page cache (20 s from the disk). Running the flow stage
beside the frames on a second queue of the same card was tried: the card takes the two in turns (114.5 s, not less).

## YuE2

`audio.generate` with `model: yue2-3b-q8`: M-A-P's YuE2 (non-commercial, CC BY-NC 4.0) in Rust and SYCL (`audio/yue2`,
`kernels/audio/yue2`; its record: [ports/yue2.md](ports/yue2.md)). One AR-NAR backbone writes a score (ABC: melody and
chords for `cot: full`, the default; a melody for `melody`; none for `off`) and the semantic codes, then the acoustic
latents by flow matching; YuE2-Vae decodes 48 kHz stereo. A song's score comes back with it (`nextsycl.score`, and an `.abc`
beside the CLI's WAV); give it as `abc` with the same seed and style and new lyrics and the melody stays. A recording
(`audio`) is transcribed by SheetSage2 and sung anew: a cover. The guide: `model-cards/guides/yue2.md`.

**Checked against upstream on the B65** ([ports/yue2.md](ports/yue2.md)): prompts identical; AR logits rel at most 5.1e-4, argmax all rows; first velocity 6.6e-4; 8 flow steps 3.9e-4 (cot off 1.9e-3); VAE 1.5e-6; SheetSage2 end to end identical with float32 angles (its bf16 rotary table has no reference here). Songs are sung as written (Whisper's reading) in English and Mandarin.
Speed on 142 s of Mandarin: B70 39 s (tg 207 codes/s), B65 54 s (tg 152 codes/s). One card holds it: 8.3 GiB at the 360 s cap.

## MOSS-SoundEffect

`audio.generate` with `model: moss-soundeffect-v2`: OpenMOSS's MOSS-SoundEffect v2.0 (Apache-2.0) in Rust and SYCL
(`audio/mosssfx`; its record: [ports/moss-soundeffect.md](ports/moss-soundeffect.md)) - sound effects from a description
(`instructions`; English or Chinese), 48 kHz mono, `seconds` 0.1 to 30. Qwen3-1.7B reads the prompt (with the
" duration: X.Xs" the model was trained with), a 1.3B Wan DiT shapes a 30 s DAC latent in 100 flow-match steps (guidance 4
against an empty prompt), the DAC decoder makes the frames asked for. Options: `negative`, `shift`, `duration-suffix`,
`decode-margin`. The guide: `model-cards/guides/moss-soundeffect.md`; the page: `wfe/mosssfx`.

```sh
nextsycl audio gen "Heavy rain on a tin roof, distant thunder rolling." --dir <MOSS-SoundEffect-v2.0 dir> --seconds 8 --seed 3
```

**Checked against upstream on the B70**: with a seed the engine draws torch's own noise, so the whole 10 s clip is the
reference's (100 steps: latents rel 6.9e-4, the waveform 2.2e-3); text encoder 8.2e-4, velocities 3.5e-4, VAE 5.5e-7.
Any clip takes ~13.3 s on a B65 since the speed round of 2026-12-24 (it was ~21 s; the B70's ~14 s was measured before
it; the model always shapes 30 s); ~6 GB on the card, 8.4 GB at the peak.

## Speech

Qwen3-TTS (`audio/qwen3tts`, the 12 Hz 1.7B checkpoints): text to speech in Chinese, English, Japanese, Korean, German,
French, Russian, Portuguese, Spanish and Italian, 24 kHz mono. One engine, three checkpoints: **CustomVoice** (nine
built-in voices - `vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `ryan`, `aiden`, `ono_anna`, `sohee` - and an
instruction for the read), **VoiceDesign** (the voice made up from a description), **Base** (the voice of a
recording: its x-vector alone, or with its transcript the recording itself as the example the model continues).

```sh
nextsycl models pull qwen3-tts-custom qwen3-tts-design qwen3-tts-base
nextsycl audio gen "Good morning. The bread is still warm." --model qwen3-tts-custom --voice ryan --language english \
                   [--instructions "cheerful, a little hurried"] [--seed N] [--out FILE|DIR] [--opt-int8 1]
nextsycl audio gen "The lighthouse keeper counted the ships." --model qwen3-tts-design \
                   --instructions "A calm elderly woman with a soft, slightly raspy voice, speaking slowly."
nextsycl audio gen "I never thought the garden would grow this fast." --model qwen3-tts-base --ref-audio voice.wav \
                   [--ref-text "what the recording says"]
nextsycl audio check <reference dump dir> --model qwen3-tts-custom [--stages prompt,frames,codec]

# saved voices: kept by name, spoken by any model that clones (--voice NAME, "voice": "NAME")
nextsycl audio voice add grandpa --sample grandpa.mp3 --text "Well, back in my day we walked to school."
nextsycl audio voice design narrator --instructions "A deep, warm male narrator in his fifties, unhurried." [--seed N]
nextsycl audio voice list | rm NAME
nextsycl audio gen "Chapter one." --model qwen3-tts-base --voice narrator
```

A **saved voice** is a recording and what it says, in `<audio output>/voices/<name>/`: cloned from a sample (WAV,
MP3, FLAC, Ogg Vorbis or M4A, decoded by symphonia), or designed - the front door has the voice-design model read a
ten-second line in the voice described and keeps that. A request naming it (`audio.speak`, `/v1/audio/speech`) with
no model goes to an enabled model that clones, as an in-context clone; `audio.voices.add | design | list | remove`
on the API, chips and "save voice" buttons on the page.

- **The pipeline**, one card: the prompt as qwen-tts builds it (projected text tokens plus codec control tokens: the
  language, the speaker's row - a built-in voice's embedding or the recording's x-vector - and the instruction ahead);
  the talker (a 28-layer Qwen3 of 2,048) draws a frame's first code, 12.5 frames a second, its code predictor (5 layers
  of 1,024) the other fifteen, each frame fed back with the next text token - the whole frame on the GPU as one
  recorded SYCL graph, fused kernels and the draws on the device (the engine's silo; without it the MiniMax Music
  engine's kernels with the draws on the host); the codec's decoder (an 8-layer windowed transformer,
  ConvNeXt upsampling, SnakeBeta convolution blocks on oneDNN) turns 16 codes a frame into 1,920 samples. The speaker
  encoder (ECAPA-TDNN on a 128-band log mel) runs on the card (shared `crates/speakerenc`; `NS_Q3T_SPK=host` for the host path; 5.2 s of speech 12 ms vs 49 ms, 15.7 s 31 ms vs 137 ms). The in-context clone encodes the recording with the
  codec's encoder (Mimi's: SEANet convolutions, an 8-layer causal transformer, split-RVQ nearest codes) and puts its
  frames under the reference transcript's tokens; the recording's frames are decoded ahead of the new ones and cut
  off, as qwen-tts does.
- **Checked** against qwen-tts' own code (`reference/qwen3tts/ref.py`, float32 on the CPU, the same files): the prompt
  rows rel 9e-5 to 2e-4, the first frame's logits 3e-4 to 8e-4; greedy frames identical to the reference's (VoiceDesign
  46 of 46, a clone 59 of 59; CustomVoice all 16 codes through frame 143 and 2,046 of 2,047 first codes, half-precision
  drift after); with the reference's frames forced, the first code differs in 0 of 2,047 frames and the others in 1 of
  30,705 (a near tie - the greedy runs part there); the codec 1e-6 to 1.7e-3; the clone's speaker embedding 8e-7; the
  recording's codes from the encoder 1,152 of 1,152. Every mode's speech transcribes word for word (Whisper); a clone
  is 0.990 (x-vector) / 0.992 (in context) like its recording by the speaker encoder's cosine, another voice 0.943.
- **Speed** (2026-10-18; a 70-word paragraph, sampled, seed 7; the frames on the device as one graph): the B70 makes
  82 frames/s in half (6.6x real time), 125 with `--opt-int8 1` (10x); the B65 72 / 94 (before the graph, 2026-10-09
  path: B70 70 / 93, B65 66 / 71). Through the audio server (B70, half): "Good morning. The bread is still warm."
  answers in 0.64 s (3.6 s of speech), a minute of speech takes 0.18x its length (0.14x int8); B65 0.65 s, 0.22x
  (0.18x). A frame reads 5.3 GB of weights in half (2.8 GB int8); at the 530 GB/s a product reaches on the B70 that
  is 10 ms (5.3 ms) a frame - the frame takes 12.3 ms (8.3 ms), the rest the ~550 small kernels' ramps, the
  attention and the draws. The codec decodes a minute in ~0.9 s after its chunk lengths' first use (two are made at
  load: +1.4 s). A model loads in 2-3 s from the page cache.
  Streamed answers (2026-12-04; `nextsycl audio check DIR --stages bench` times every mode, a short sentence and a
  446-character text, streamed and whole): the hand-outs fall at 8 frames, 32, 128 and each 300-frame chunk end (a
  listener about to run dry is handed what there is), not at every codec bucket length, which decoded each chunk's
  start again; the same samples (`decode_from` is exact for any cut). The ~36 s CustomVoice text, warm: B70 6.7 s
  before, 6.2 s now (whole, not streamed: 6.0 s; first sound 0.18 s), generation 70 -> 76 tg frames/s (81 whole);
  B65 8.1 -> 7.3 s (7.0 s whole), 58 -> 65 tg frames/s (71 whole). The prompt's prefill is padded to a few row counts
  (32, 48, 64, 96, 128 ... with zero rows after the prompt; causal, so the last row is the same) and each of them run
  once at load (`NS_Q3T_WARM_ROWS`, +0.3 s of load), so a new prompt length no longer costs oneDNN a primitive: a
  first request of a length on the B65 took 0.25 s of prefill, now 0.02 s. Left as it was: the frame is 5.3 GB of
  weights read in ~12.3 ms (B70, half) against ~11 ms at the 480 GB/s of a product, so a fused or software-pipelined
  gemv gains nothing (tried: the next step's weights loaded before the norm's barrier, no faster on either card); an
  in-context clone (its recording's frames are decoded again at each hand-out, so it keeps the codec's own early steps, 8 and 25 frames, and then hands out at 128 frames and chunk ends) streams a 3 s answer in 0.94 s on the B70 (0.95 before), 1.14 s on the B65 (1.16), 446 characters in 4.33 s / 5.35 s (4.65 / 5.55) - 70 / 57 tg frames/s against 80 / 72 whole; its Mimi encoder takes 0.15 s a new recording length. int8 stays opt-in: B70 CustomVoice 124 tg
  frames/s whole (115 streamed), the first logits 1.9e-2 rel against half's 6.6e-4 and 138 of 30,705 forced codes
  off; `NS_Q3T_INT8_KEEP=down` (the talker's and predictor's down projections stay half) 109 frames/s, 8.7e-3 and 101
  (`o,down`: 8.4e-3, 89). Half's forced codes: 6 of 30,705 on both cards, as before this round (the 1 above was
  the older driver's).
- **Served** by the same audio server (`nextsycl audio serve qwen3-tts-custom --wfe`) and `:8000`'s `audio.speak`:
  `/v1/audio/speech` with `input` (the text), `voice`, `language`, `instructions`, `ref_audio` (a WAV, base64 or a
  data: URL), `ref_text`, `seconds` (the most), `seed`, `options` (`greedy`, `temperature`, `top-k`, `streaming`).
  The page takes the text, the voice (chips), the description or instruction, a recording to clone and its
  transcript, the language.
- **OpenAI's shape** (`/v1/audio/speech`): `response_format` `wav`, `pcm` (16-bit mono at 24 kHz, `X-Sample-Rate`
  says), `mp3`, `opus` (Ogg), `aac` (ADTS), `flac` or `url`; `speed` 0.25 - 4 (pitch kept); `sample_rate` (8000 -
  96000). `pcm` and the encoded formats are sent as the sound is made, chunked, the first sentence in under a second:
  `curl localhost:8000/v1/audio/speech -d '{"model": "qwen3-tts-custom", "input": "Hello.", "voice": "ryan",
  "response_format": "pcm"}' --output - | ffplay -f s16le -ar 24k -ac 1 -nodisp -`. wav is whole unless `stream:
  true`. Anything but native wav/pcm goes through the server's `ffmpeg` (a 400 says when it is missing).
- **Merging**: `input` as a list (`["One.", "Two."]`) is said in turn as one stream - the same voice and seed, `gap`
  seconds (0.3) of silence between - and arrives as one file or one chunked stream. Parts that fail end the stream
  uncleanly (the chunks are not terminated), so a client sees a cut, not a short file. `response_format: url` takes
  one text at normal speed (a list or speed asks for a stream).

## Libra-TTS

Libra-TTS (`libra-tts`; Ekam's, Apache-2.0; arch `libra-tts` in `audio/qwen3tts`'s crate, `src/libra/`): Qwen3-TTS
12 Hz 1.7B CustomVoice distilled to 0.3B - a 14-layer talker and the 5-layer residual-code predictor whose every
projection is low-rank (W = U V; rank 384 in the talker, 192 in the predictor), on the same 12 Hz codec. Sixteen
languages (`en zh ja ko de fr es it pt ru ar hi pa bn ur id`; with none given each sentence by its script), eight voices
(`nina` - the default -, `sofia`, `aliya`, `maya`, `omar`, `jon`, `bob`, `sam`), twelve styles as `instructions`
(`warm`, `cheerful`, `excited`, `sad`, `frightened`, `calm`, `serious`, `wry`, `tender`, `whispering`, `dramatic`,
`documentary`; `--opt-pace slow|fast`), inline vocal tags (`<laugh>`, `<sigh>`, `<short pause>` ...). Raw text: numbers,
dates and times read as written; long text in utterances of up to 20 s, joined by 0.3 s. Record: [ports/libra-tts.md](ports/libra-tts.md).

```sh
nextsycl models pull libra-tts [--optional]          # --optional: Qwen3-TTS Base's checkpoint too (cloning from a recording)
nextsycl audio gen "Some days, the smallest moments are the ones we remember." --model libra-tts --voice nina \
                   [--language en] [--instructions warm --opt-pace slow] [--seed N] [--opt-greedy 1]
nextsycl audio gen "..." --model libra-tts --ref-audio voice.wav           # method 1: the recording's x-vector as the voice
nextsycl audio voice enroll NAME --arch libra-tts [--gpu N]   # method 2 (cloning off: NS_LIBRA_CLONING=1 to speak it): the row fitted on the GPU (~10 s)
nextsycl audio libra-fit --clips CLIPS.json --out ROW.npy     # the same over several recordings (enroll.py's command line)
nextsycl audio check <reference dump dir> --model libra-tts [--stages prompt,frames,codec,speed]
```

- **Ported**: the factors kept on the card in half and run as two products, V then U (q / k / v and gate / up share
  one V product, their V factors stacked; each U zero-padded to the music engine's decode product's multiple of 256 and
  reading its slice of it); the residual codebooks' tables made from their A . B factors at load, beside codec_emb in
  one table; the text embedding's A read from the file a row a token, B, fc1, fc2 on the card; libra_tts' prompt (the
  voice a row of codec_emb, ids 3062-3071), front end (the English lexicon's IPA hints and letter-by-letter
  abbreviations, Chinese rare tokens split, sentence and utterance splitting, language runs; Japanese read as written:
  OpenJTalk is not brought in) and its seeded Gumbel draws - a seed gives the reference's own codes.
- **Checked** against libra_tts' own code (`reference/libratts/ref.py`, PyTorch float32 on the CPU, the same files):
  ten utterances in five languages (greedy and seeded, a style, abbreviations and times): the front end's
  utterances, token ids and the prompt's layout identical; the prompt rows rel 1.7-2.1e-4, the last hidden state
  5.5e-4 to 1.1e-3, the first logits 3.8-7.8e-4; with the reference's frames forced, the model's own draw from the
  same noise takes the same first code in every frame and the same residual codes in all but 0-6 of 720-1,590; run
  free, the codes are the reference's until the first near tie (Chinese greedy: all 48 frames); the codec 1.4-2.6e-4
  against the reference's ONNX decoder.
- **Speed** (B70, 2026-12-03, sampled, nina): the frames at 80-95 a second (6.3-7.6x real time; the shared kernels,
  the draws on the host - a read-back a code); a 3 s sentence in 0.6 s, a 66-word paragraph (25 s) in 6.5 s, 336
  words (122 s) in 22 s - 5.6x real time. 702 MiB of weights on the card.
- **Cloning is off** (2026-12-04, the user's decision): on the user's 23 saved voices the best clone (enrolled row + in
  context) scored 0.80 likeness against Qwen3-TTS Base's 0.93-0.96 and often read the recording's transcript aloud; the card
  offers neither `clone` nor `enrolled` and the engine refuses a recording or enrolled row unless `NS_LIBRA_CLONING=1`
  (the methods below stay for experiments).
- **Cloning** (experimental, off; [ports/libra-tts.md](ports/libra-tts.md) has the tables): the model has no speaker
  encoder - a voice is one row of codec_emb in the prompt's voice slot. Qwen3-TTS Base's x-vector of a recording lies
  nearest its own voice's row (13 of 13 of Libra's samples) but, in the slot, does not clone (WavLM likeness 0.75 on
  four LibriSpeech speakers against 0.87 for the nearest built-in voice). A row **enrolled** on the speaker's speech
  (`nextsycl audio voice enroll NAME --arch libra-tts`: the model frozen, the row trained on teacher-forced codes)
  together with the recording's frames **in context** (`--opt-in-context 1`, the default for an enrolled saved voice)
  reaches 0.92 (Qwen3-TTS Base's own clones 0.95-0.96), word for word.
- **Enrolment on the GPU** (`audio/qwen3tts/src/libra/enrol.rs`, the qwen3tts silo's `lts.h` kernels): the frozen
  model's forward pass with its activations kept and the backward pass to the voice row written out in float32 (the
  products oneMKL's, plain kernels for the norms, rotary positions, attention, SwiGLU and cross-entropy), Adam on the
  host - enroll.py's loss exactly (the first codes and the end, plus 0.5 x the residual codes over 64 frames). With
  enroll.py's draws replayed (`reference/libratts/plan.py`) the fitted row is enroll.py's to rel 6e-6 to 1.7e-4
  (cosine 1.000000; the loss curve within 1e-4) on five fits; a 15 s saved voice's 150 steps take 5.5 s on the B70
  and 9 s on the B65 (enroll.py: 64-78 s on 16 CPU threads), ~7 s from the command on the host with the container's
  start. The recording's codes are the codec's encoder's (identical to the reference tokenizer's in 2,375 of 2,377
  frames checked). The CPU fit is reference/libratts/enroll.py, a check script (no `--python` path: no PyTorch in a
  runtime path since 2026-12-23). The front door's job takes it too (`audio.voices.enroll`
  with a libra-tts model: wired, not tried on the live door).

## Breeze TTS 2

Breeze TTS 2 (`audio/breezetts2`, BreezeBlue's CSM fork, ~3B; CrispASR's GGUF of it): English and Chinese speech at
24 kHz. A T5Gemma2 text encoder (26 layers, bidirectional, a symmetric sliding window) reads each text segment of the
prompt; a Qwen3 backbone (28 layers) draws a frame's first code, a 12-layer depth decoder the other fifteen of the
Qwen3-TTS 12 Hz codec (the same codec file, shared through `crates/codec12hz`). Four ways: **design** (`--instructions`:
the voice described, in the language of the text), **clone** (`--ref-audio` + `--ref-text`, the exact transcript),
**direction** (a clone + `--instructions`: tone, emotion, pace), plain; guidance `--cfg` 4 with an instruction. Vocal
events inline: `(laugh)`, `(sigh)`, `(cough)`, `(clears throat)`; `[笑]`, `[叹气]`, `[咳嗽]`, `[清嗓子]`. **License:
the weights and their outputs are research and non-commercial only** (BreezeBlue Research and Non-Commercial License
1.1); the upstream code is Apache-2.0.

```sh
nextsycl models pull breeze-tts-2
nextsycl audio gen "(sigh) Welcome aboard. Your journey begins now." --model breeze-tts-2 \
                   --instructions "A warm, thoughtful young woman with a clear voice and a calm, reflective delivery."
nextsycl audio gen "[叹气] 没想到过了这么久，你还记得我的声音。" --model breeze-tts-2 --ref-audio r.wav --ref-text "..." \
                   [--instructions "用激动的语气，语速稍快。"] [--cfg 4] [--seed N] [--opt-temperature 0.9]
nextsycl audio check <reference dump dir> --model breeze-tts-2 [--stages prompt,frames,codec]
```

- **Ported**: the GGUF's matrices expanded to half at load (F16 / Q8_0 / Q4_0 / Q4_K on the host; the text embedding
  read from the file a row a token); the backbone and depth decoder on the music engine's cached decode (the depth
  decoder's guided pair as one batch of two); this engine's kernels (`kernels/audio/breezetts2`) for the text encoder's
  windowed bidirectional attention, its GELU-tanh gate and the table-driven RoPE; the prompt of upstream's four
  templates; Gemma's tokenizer (`nextsycl_tok`, SentencePiece-style).
- **Checked** against upstream's own code (`reference/breezetts2/ref.py`, float32 on the CPU, greedy; prompts of all
  four templates, English and Chinese): token ids identical; the recording's codes 1,152 of 1,152; with the f16 GGUF
  the text encoder 4-5e-4, the prompt rows 7-9e-4, each frame's backbone logits 4e-4 and depth logits 8-9e-4 (teacher
  forced: no first code differs); with the served Q8_0 file 6e-3, 7-1e-2, 3-5e-3 and 8e-3 (its quantization); the
  codec 1.4-5e-6. Real clips in every mode, English and Chinese, transcribe word for word (Whisper small).
- **Speed** (B70, 2026-10-16): 22 frames a second with guidance (design, direction: 1.8x real time), 28 without
  (clone: 2.2x); 5.4 s of designed speech in 3.9 s with the decode. 5.4 GiB of weights, 6.1 GiB in a run.
- **One server a card**: two Breeze servers on one card make less than half the audio one does (B70 1.54x real time
  alone, 0.65x for the pair: the driver time-slices them). Several clips in one engine instead (batched decode, ~3-4x
  estimated) is a proposal for review: `docs/proposals/speech-batching.md`.

## VibeVoice

VibeVoice-1.5B (`audio/vibevoice`, Microsoft; gguf-org's GGUF of it): long-form, multi-speaker speech in English and
Chinese at 24 kHz. A script of up to four speakers (`Speaker 1: ...`, a turn a line) is read by a Qwen2.5-1.5B
language model; for each 7.5 Hz frame a diffusion head draws a 64-value acoustic latent (10 DPM-Solver++ steps, guided
by a second, negative run of the language model: `--cfg`, 1.3), the σ-VAE acoustic decoder turns it into 3,200
samples, and the semantic encoder reads them back for the next step. Each speaker's voice is cloned from a recording
(no transcript needed: `--ref-audio` once a speaker in order, or saved voices `--voices NAME,NAME`); a speaker without
one gets a voice of the model's own. The model ends the speech itself (up to 90 minutes). **License: MIT; Microsoft's
model card restricts its use - no imitation of a real person's voice without their consent, no passing its speech off
as real, disclose that the audio is AI-generated.**

```sh
nextsycl models pull vibevoice-1.5b
nextsycl audio gen "Speaker 1: Welcome back to the show.\nSpeaker 2: Thanks for having me." --model vibevoice-1.5b \
                   --ref-audio host.wav --ref-audio guest.wav [--cfg 1.3] [--steps 10] [--seed N]
nextsycl audio gen "Good morning. The bread is still warm." --model vibevoice-1.5b [--voice SAVED]
nextsycl audio check <reference dump dir> --model vibevoice-1.5b [--stages prompt,lm,head,codec,run]
```

The audio server and the front door take a script's voices as `voices` (saved voices) or `ref_audios` (recordings), a
speaker each in order; `audio.speak` picks a model of several speakers (card `speech: speakers`) for them.

- **Ported**: the language model's matrices kept Q8_0 on the card (codes and block scales), the tokenizers' the file's
  bfloat16, the head and connectors half; the token embedding read from the file a row a token, the tied head's four
  tokens on the card; the tokenizer and config.json from the -hf checkpoint. All on the engine's own kernels
  (`kernels/audio/vibevoice`): the language model's decode step (8 launches a layer, its two guidance branches in one
  paired pass, the attention split over the keys), the diffusion head's ten steps without a read-back (every step's
  modulations in one product a frame, DPM-Solver++ on the device), the tokenizers streaming a frame at a time (each
  convolution a product over windows of its carried rows and input, the high stages on the matrix engines with x split
  into two bfloat16 halves: float32-accurate).
- **Checked** against transformers' implementation (`reference/vibevoice/ref.py`, float32 on the CPU; its loop
  bit-identical to `generate`'s frames): token ids identical; with the f16 GGUF the language model's logits 2-5e-4 and
  hidden states 0.7-2.2e-3 / 5-6e-4 teacher forced (every token agrees), with the served Q8_0 2e-3 and 1.4-2e-2 (its
  quantization); the diffusion head 4e-7, the acoustic decoder 2-3e-6, the semantic encoder 4e-6 to 8e-5, the voice
  encoder 2-9e-6; Chinese token ids identical, and a run that splits into two audio segments (the negative branch's
  restart, the streams' reset) as close. Clips plain, cloned, two-speaker and a 46 s show transcribe word for word
  (Whisper small; twelve seeds of the show: 1.2% word error); the speakers alternate as cast (pitch).
  `docs/ports/vibevoice.md` has the details.
- **Speed** (2026-10-18): 79.3 frames a second on the B70 (10.6x real time: 46.5 s of a two-speaker show in 4.9 s with
  the prompt; 5.9 s through the server), 64.0 on the B65 (8.5x; 7.1 s through the server). A short sentence through
  the server 0.31 s (B70) / 0.38 s (B65). A frame on the B70 is 12.6 ms against a floor of 6.4 ms of weights read
  (`docs/ports/vibevoice.md`: what is left). 3.6 GiB of weights, 4.0 GiB in a run.

## Drama 3

[Fish Audio Drama 3](../model-cards/guides/drama-3.md) supports multilingual speech, inline acting cues and speaker turns.
See [reference checks](../reference/drama3/README.md) for the exact GGUF and first-frame comparison.

```sh
nextsycl models pull drama-3
nextsycl audio gen 'The last lantern is still glowing.' --model drama-3 --seconds 8 --seed 42
```

## S2 Pro

Fish Audio S2 Pro (`audio/s2pro`, ~4.6B; s2.cpp's GGUF of it, the codec in the same file): speech in about 80
languages at 44.1 kHz (best in English, Chinese and Japanese). A Dual-AR model: a 36-layer Qwen3 slow model draws each
frame's semantic code, a 4-layer fast model the other nine of Fish's RVQ codec (21.5 frames a second). What it really
does:

- **clone** (`--ref-audio` + `--ref-text`, the exact transcript; or a saved voice with one): yes. Without the
  transcript it does not clone (upstream drops the recording).
- **direction**: yes, by S2 Pro's own mechanism - free-form tags in square brackets anywhere in the text (`[whisper]`,
  `[laughing]`, `[excited tone]`, `[pause]`, `[pitch up]` ...; 15,000+ in training). `--instructions` becomes such a
  tag at the start of the text (and of each speaker turn).
- **vocal events**: yes, as tags (`[laughing]`, `[sigh]`, `[inhale]`, `[clearing throat]`, `[chuckle]`, `[panting]` ...).
- **several speakers**: yes, `<|speaker:0|>`, `<|speaker:1|>` turns in one text, read in batches that carry the
  conversation on.
- **design**: no (no description input, no built-in voices). Without a recording the voice is the model's pick for
  the text, and it changes with the seed.

**License: the weights and their outputs are research and non-commercial only** (Fish Audio Research License;
commercial use needs Fish Audio's written license).

```sh
nextsycl models pull s2-pro
nextsycl audio gen "Hello! [laughing] Isn't that something?" --model s2-pro [--seed N]
nextsycl audio gen "I have a secret to tell you." --model s2-pro --ref-audio r.wav --ref-text "..." [--instructions "whisper"]
nextsycl audio gen "<|speaker:0|>Did you hear that? <|speaker:1|>[whisper] Hear what?" --model s2-pro
                   [--opt-temperature 0.7] [--opt-top-p 0.7] [--opt-top-k 30] [--opt-greedy 1]
nextsycl audio check <reference dump dir> --model s2-pro [--stages prompt,frames,codec]
```

- **Ported**: the GGUF's matrices kept as Q8_0 on the card (int8 codes and half scales), read by this engine's own
  decode product (`kernels/audio/s2pro`). A prompt's wide products expand them to float32 for oneDNN's GEMM - half
  overflows on some prompts' activations.
  - The embeddings stay in the file (a row a token; a frame's 11 rows summed).
  - fish-speech's RoPE on interleaved pairs with its bfloat16 table.
  - The attention, cache and embeddings on the music engine's kernels.
  - Fish's codec (decoder, encoder, quantizers) in float32 on the Qwen3-TTS codec's and the shared kernels.
  - fish-speech's conversation prompt, speaker batches, inline-tag instructions, and its draws (top-p before the
    temperature, repetition-aware resampling).
- **Checked** against fish-speech's own code (`reference/s2pro/ref.py`, float32 on the CPU, greedy; plain, clone,
  Chinese, a 170-token paragraph):
  - prompts identical; the recording's codes 2,137 of 2,140 (every semantic code)
  - with the F16 file, the slow logits 1.1-1.3e-4 and the fast logits 0.4-1.3e-4, teacher forced; greedy frames
    identical (40 / 40, 30 / 30) up to a near tie
  - with the served Q8_0 file, 6e-3 and 1-5e-3 (its quantization)
  - the codec 7e-7 .. 2e-6 against the reference with the GGUF's half weights (5-8e-4 against codec.pth's float32)
  - real clips in every mode, English, Chinese, Japanese, a dialogue, transcribe word for word (Whisper small)
  - details: [docs/ports/s2pro.md](ports/s2pro.md)
- **Speed** (B70, 2026-10-17): 42 frames a second (2.0x real time for the frames); a 42.8 s paragraph in 24.4 s with
  the decode (1.75x). 5.6 GiB on the card loaded, 6.5 GiB at a long clip's peak.
- **Served** like the other speech models: `nextsycl audio serve s2-pro` (`/v1/audio/speech`: `input`, `ref_audio` +
  `ref_text` or a saved `voice` with its transcript, `instructions` as a tag, `seconds`, `seed`, `options`) and
  `:8000`'s `audio.speak`.

## OmniVoice

OmniVoice (`audio/omnivoice`, k2-fsa / Xiaomi; omnivoice.cpp's GGUFs of it): zero-shot speech in 646 languages at
24 kHz, a diffusion language model - a bidirectional Qwen3-0.6B unmasks the 8 codebooks of the Higgs Audio v2 codec
(25 frames a second) in 32 guided steps, the length set before it starts. What it really does:

- **clone** (`--ref-audio` + `--ref-text`, or a saved voice with its transcript): yes; the transcript is required.
- **design** (`--instructions` alone): yes, from a fixed set of attributes - male / female; child, teenager, young
  adult, middle-aged, elderly; five pitches; whisper; ten English accents; twelve Chinese dialects (or their Chinese
  names). Free-form descriptions are refused with the list (the model knows only these).
- **direction**: a clone plus attributes (consistent ones steady it: a dialect recording and the dialect).
- **non-verbal tags** in the text: `[laughter]`, `[sigh]`, `[question-en]`, `[surprise-ah]` ... (13).
- **auto**: neither - the model's own voice for the text (it changes with the seed).
- **no built-in voices**; 646 languages by name or id (`--language`), auto otherwise.

**License: the weights are CC BY-NC 4.0 - non-commercial** (upstream's code Apache 2.0, the codec Apache 2.0).

```sh
nextsycl models pull omnivoice
nextsycl audio gen "The lighthouse keeper counted the ships." --model omnivoice --instructions "male, elderly, low pitch" [--language en]
nextsycl audio gen "Every morning I walk to the bakery." --model omnivoice --ref-audio r.wav --ref-text "what it says"
nextsycl audio gen "That is the funniest thing [laughter] tell me again." --model omnivoice [--seed N] [--steps 16]
                   [--opt-speed 1.2 | --opt-duration 6] [--opt-position-temperature 0] [--opt-postprocess 0]
nextsycl audio check <reference dump dir> --model omnivoice [--stages prompt,encode,pass,run,codec,post]
```

- **Ported**: the backbone's matrices expanded to half at load (any of the release's F32 / BF16 / Q8_0 / Q4_K_M), a
  step one pass over the conditional and unconditional sequences side by side; the codec's decoder and its whole
  encoder (HuBERT, the semantic and DAC encoders, the quantizer) in float32; upstream's prompt, length estimate,
  attribute rules, unmasking schedule, long-text chunks and pydub post-processing.
- **Checked** against upstream's code (`reference/omnivoice/ref.py`, CPU float32, five cases incl. a Chinese design
  and a clone): prompts identical; logits 2.3-2.5e-4 (F32 files, teacher forced); a recording's 1,912 codes all
  identical; the decoder 1-2e-6; the post-processing exact. Real clips transcribe word for word. Details and the
  served Q8_0 file's numbers: [docs/ports/omnivoice.md](ports/omnivoice.md).
- **Speed** (Q8_0, warm, 2026-11-16): B70 a 9 s design clip in 0.45 s (real-time factor 0.05, 20x real time), a
  clone 0.08 (12x), a 36 s paragraph in 2.2 s (0.06); B65 0.075 / 0.12 / 0.09. A one-shot `audio gen` pays first-use
  costs (about 1 s more). 1.6 GiB on the card loaded, 2.2 GiB at a run's peak.
- **Served** through the same AudioEngine path as the other speech models (`nextsycl audio serve omnivoice`,
  `/v1/audio/speech`; `:8000`'s `audio.speak` once registered); checked so far with `audio gen` and `audio check`
  only, not yet through a server.
## ZONOS3-Mini

Zyphra's ZONOS3-Mini (`audio/zonos3`, card `zonos3-mini`; Zyphra's own GGUFs, Apache-2.0): speech in 43 languages at
44.1 kHz from an 11-layer gated-DeltaNet / attention backbone with a Q4_0 latent MoE, ten 4096-code books at 15 Hz and
the ZAC MR-iSTFT decoder. What it does:

- **voices**: 27 presets (savannah - the default -, wyatt, rupert, imogen, cillian ... `none`); a preset comes in as
  its shipped codes (the reference prefix) or with `options.speaker-mode: embedding` as its speaker embedding.
- **clone** (`ref_audio`, or a saved voice): by the recording's MECT-B2 speaker embedding, or with `speaker-mode:
  reference` by its own codes (raw-reference cloning: the reference encoder and its SSL teacher, about 6.3 GiB more
  for the encode, then freed; the codes of the last 64 recordings kept). No transcript needed.
- **steering** (`options.controls`: `delivery.tempo=2`, `emotions.happy=4`, `delivery.whisper=3`, `identity.*` ...),
  the condition rows (`speaking-rate`, `loudness`, `fmax`), `decoder` keep2|full, `normalize` (Zyphra's normalizer),
  `level` (-19 dBFS of speech held through the take), `laci` (reading checked, a skip or stall said again),
  `short-text` (a word or two said with a filler and cut).
- **markup** in the text: `[pause]`, `[pause 0.25|0.5|1|2]`, `[start]`, `[ipa ...]`, `[steer ID=DOSE,...]words[/steer]`
  (the card's annotations keep them through the server's speech text pass).
- **streaming**: `/v1/audio/speech` with `stream: true` sends the sound as it is decoded, the same samples as the whole
  take.
- **speech editing**: `audio.edit` (`/v1/audio/edit` on the audio server): a recording of up to 30 s, its transcript
  and the target text; the words that differ (up to three places) are said anew in its voice, the rest kept
  (FuseAlign's word timings, the edit LoRA on the backbone).

```sh
nextsycl audio gen "Hello there. [pause 1] How are you?" --model zonos3-mini [--voice rupert] [--opt-speaker-mode embedding]
nextsycl audio gen "Cloned." --model zonos3-mini --ref-audio r.wav [--opt-speaker-mode reference] [--opt-controls delivery.tempo=2]
nextsycl audio check <reference dump dir> --model zonos3-mini --stages prompt,lm,forced,decoder,speaker,encoder,stream,align,edit
```

Checked against Zyphra's ggml runtime and FuseAlign's CLI on the CPU; numbers, speed and VRAM in
[docs/ports/zonos3.md](ports/zonos3.md).

## AuK

AuK (`auk`; Tencent Hunyuan's, MIT; its text encoder Qwen2.5-Omni-3B is under the Qwen Research License, so the pair is non-commercial): a 1.5B
flow-matching transformer that makes the whole utterance at once over 50 latents a second (24 kHz, English and Chinese). It clones a voice from a
recording alone (the Omni audio tower hears it); `--ref-text` only sets the length. `--instructions` designs a voice instead. No built-in voices.
Speed (B70 / B65, warm): a 7.9 s sentence in 2.1 s / 3.0 s (3.8 / 2.6 x real time), a 45.6 s text in 7.4 s / 11.0 s (6.2 / 4.1 x real time) - the `auk-int8` card (the flow's matrices in int8, a small quality trade) 1.9 s / 2.8 s and 6.9 s / 10.5 s; a repeated
reference voice skips its ~1.4 s prompt. Record: [ports/auk.md](ports/auk.md).

```
nextsycl models pull auk
nextsycl audio gen "Please remember to bring your notebook tomorrow." --model auk --ref-audio voice.wav [--ref-text "what it says"] [--seconds 6]
nextsycl audio gen "Hello there." --model auk --instructions "A calm middle-aged man, deep voice"
```

Options: `--steps` (32), `--cfg` (2.0), `--seconds` (else guessed from the text, ~14 characters a second), `--opt-sway`, `--opt-speed`
(`NS_AUK_SWAY`, `NS_AUK_SPEED`). The audio server's `/v1/audio/speech` takes `ref_audio` (and `ref_text`) or a saved `voice`, as for the other cloning models.

## Voice conversion (audio.styletransfer)

Fun-CosyVoice3-0.5B's conversion path (`audio/cosyvoice`, card `cosyvoice3-vc`; Apache-2.0): a source recording's words,
timing and delivery re-spoken in another voice - a recording of that voice (`target`) or a saved voice (`voice`) - with no
text and no transcript. `audio.styletransfer` on the front door (`/internal_api/audio/styletransfer` on the audio
server), `nextsycl audio convert`. The source is up to 30 s (the speech tokenizer's window); a longer target is cut to its
first 30 s; any rate and channel count in (resampled, mixed); the answer is a 24 kHz float WAV (`rate` resamples it).
`seed` makes a request repeatable. 400 when the source or the voice is missing (or a saved voice is not there, or the
source is longer than 30 s).

```sh
curl -s localhost:8000/rpc/audio.styletransfer -H "Authorization: Bearer $TOKEN" -d '{"source": "upload:up_1_take1.wav", "voice": "narrator"}'
nextsycl audio convert take1.wav --target narrator.wav [--seed 7] [--out DIR]     # take1-converted.wav
nextsycl audio convert take1.wav --voice narrator
nextsycl audio check <reference dump dir> --model cosyvoice3-vc --stages mel,tok,spk,feat,flow,hift
```

The pipeline, the parity per stage, the quality against the reference and Seed-VC's table, speed and memory are in
[docs/ports/cosyvoice3-vc.md](ports/cosyvoice3-vc.md).

### Singing: Seed-VC (card `seed-vc-sing`)

Plachta's Seed-VC singing model (`audio/seedvc`, GPL-3.0; opt-in: `cosyvoice3-vc` stays the default converter) keeps the source's
melody: Whisper-small content, RMVPE pitch, an F0-conditioned diffusion transformer, BigVGAN, 44.1 kHz out. `model: "seed-vc-sing"` on
`audio.styletransfer`; the source is up to 120 s (windows of about 30 s, crossfaded), a target is cut to its first 25 s. Options
(`options` in the call, `--opt-NAME` on the command line): `steps` (30), `cfg_rate` (0.7), `pitch_shift` (semitones, -24 to 24, 0) and
`auto_f0_adjust` (true: the source's voiced pitch is moved to the target's median first; false keeps its register).

```sh
curl -s localhost:8000/rpc/audio.styletransfer -H "Authorization: Bearer $TOKEN" -d '{"model": "seed-vc-sing", "source": "upload:up_1_vocals.wav", "voice": "narrator", "options": {"pitch_shift": -2}}'
nextsycl audio convert vocals.wav --target singer.wav --model seed-vc-sing --opt-pitch_shift -2
nextsycl audio check <reference dump dir> --model seed-vc-sing --stages feat,whisper,mel,spk,rmvpe,shift,reg,dit,voc
```

The pipeline, the parity per stage, the singing quality (melody kept, likeness to the target), speed and memory are in
[docs/ports/seedvc.md](ports/seedvc.md).

## Voice Isolator

Inworld's Voice Isolator (`audio/voiceisolator`, cards `voice-isolator` and `voice-isolator-realtime`; Apache-2.0): a
recording in, its voice and its background out, at 48 kHz inside, at the recording's rate and length outside, float
WAVs at its own level. `audio.isolate` on the front door (`/internal_api/audio/isolate` on the audio server; the
audio page's Isolate panel). The offline model sees each whole 8 s chunk (2 s crossfades); the realtime one renders
the clip exactly as its live stream would, with 0, 20 or 40 ms of look-ahead (`lookahead_ms`).

```sh
nextsycl audio isolate interview.wav --model voice-isolator [--out DIR]            # interview-voice.wav, interview-background.wav
nextsycl audio isolate interview.wav --model voice-isolator-realtime --lookahead-ms 40
nextsycl audio check <reference dump dir> --model voice-isolator --stages prep,stft,blocks,raw,chunk,voice
```

Checked against Inworld's own package on the CPU; numbers, speed and memory in
[docs/ports/voice-isolator.md](ports/voice-isolator.md).

## Voxtral TTS

Voxtral 4B TTS 2603 (`audio/voxtraltts`, Mistral; CrispASR's GGUF of it): speech at 24 kHz in English, French,
German, Spanish, Italian, Portuguese, Dutch, Arabic and Hindi, in 20 **preset voices** - `neutral_female` (the
default), `neutral_male`, `casual_female`, `casual_male`, `cheerful_female`, and a female and a male voice for each
other language (`fr_female`, `de_male`, ... ; Arabic `ar_male` only). A Ministral 3B backbone (26 layers) makes a hidden
state per 12.5 Hz frame; a 3-layer flow-matching transformer turns it into the frame's semantic code and 36 acoustic
levels (7 guided Euler steps, `--cfg` 1.2); the Voxtral codec's decoder makes 240 samples a frame. `--language` alone
picks that language's voice. **What it does not do**: the open checkpoint ships the codec's decoder but not its encoder
(no `audio_tokenizer.encoder_blocks` / `input_proj` tensors; vllm-omni refuses `ref_audio` for it), and its prompt has
no instruction - so **no cloning from a recording, no voice design or direction, no vocal events**. **Experimental:**
a saved voice can be **enrolled** (`nextsycl audio voice enroll NAME`: its codes fitted through the released decoder
on the GPU in Rust + SYCL, 31-66 s a voice on a B70) and is then spoken as `--voice NAME`; it measured closer to the
speaker than the nearest preset for all four voices tried, a little below Breeze's and VoxCPM2's clones
(`docs/ports/voxtraltts.md`). **License: CC BY-NC 4.0** - the weights, the preset voices and the speech they make are
non-commercial.

```sh
nextsycl models pull voxtral-4b-tts
nextsycl audio gen "The quick brown fox jumps over the lazy dog." --model voxtral-4b-tts --voice casual_male
nextsycl audio gen "Le soleil se couchait lentement sur la mer." --model voxtral-4b-tts --language french \
                   [--cfg 1.2] [--steps 7] [--seed N]
nextsycl audio check <reference dump dir> --dir <f16 GGUF dir> [--stages prompt,frames,flow,codec]
nextsycl audio voice enroll NAME [--gpu N]          # experimental; the codes fitted on the GPU (the model's GGUF)
nextsycl audio gen "..." --model voxtral-4b-tts --voice NAME
```

- **Ported**: the GGUF's matrices expanded to half at load (q and k rows reordered so the rotate-half RoPE kernel
  turns the checkpoint's adjacent pairs); the backbone on the music engine's cached decode and Breeze's RoPE; the
  acoustic transformer's two guidance passes as one batch of six rows with the whole ODE on the GPU; this engine's
  kernels (`kernels/audio/voxtraltts`) for the codec's causal ALiBi attention, its whole-row q / k norms and causal
  padding; Tekken (tiktoken BPE) in `nextsycl_tok`; vllm-omni's loop and codec where CrispASR's runtime differs (ALiBi
  slopes, the window's W + 1 keys, replicate padding, 375-frame decode chunks, frame 0 from the prompt's last position:
  `docs/ports/voxtraltts.md`).
- **Checked** against upstream's own code (`reference/voxtraltts/ref.py`: vllm-omni's acoustic transformer and codec
  run as they are, float32 on the CPU from the safetensors; English and French): token ids identical; with the f16
  GGUF the prompt rows 3e-9, each frame's hidden state 3-6e-4 and semantic logits 1-2e-4 teacher forced (no semantic
  code differs, 2-3 of thousands of acoustic levels), the flow alone 5e-7..2e-6 (no level differs), the codec 5.5e-4.
  Clips in all nine languages transcribe word for word (Whisper small).
- **Speed** (B70, Q8_0, 2026-10-17): 30 frames a second, 2.4x real time; 34.6 s of speech in 15.2 s with the prompt
  and decode. 6.8 GiB of weights, 7.2 GiB in a run. B65: 22 frames a second.

## VoxCPM2

VoxCPM2 (`audio/voxcpm2`, OpenBMB's 2B checkpoint): tokenizer-free speech in 30 languages at 48 kHz. No audio tokens:
each step makes a patch of four AudioVAE latents by flow matching (a 12-layer local DiT, 10 Euler steps, guidance 2.0
with CFG-zero*), conditioned on a MiniCPM4 base language model (28 layers; its outputs at audio positions through a
scalar quantizer) and a residual one (8 layers), the patch fed back through a 12-layer local encoder; a stop head ends
it. A description in `instructions` designs the voice (put in parentheses ahead of the text, as the model was
trained); a recording is the reference (isolated by its own tokens); with its transcript also the prompt it continues
(the "ultimate" clone).

```sh
nextsycl models pull voxcpm2
nextsycl audio gen "Bonjour à tous." --model voxcpm2 [--instructions "A cheerful young French woman"] [--ref-audio r.mp3 [--ref-text "..."]]
                   [--voice SAVED] [--steps 10] [--cfg 2] [--seed N] [--opt-int8 1]
nextsycl audio check <reference dump dir> --model voxcpm2 [--stages prompt,prefill,patches,vae]
```

- **Ported**: the two language models and the local transformers on the music engine's kernels (attention now also 8
  query heads a key head) and this engine's (`kernels/audio/voxcpm2`: the long-RoPE table, attention within short
  groups of rows, Snake, the dilated causal depthwise convolution); AudioVAE V2 (weight-normalized causal convolutions,
  the 48 kHz sample-rate conditioning) on oneDNN; its weights from `audiovae.pth` read by a small ZIP + pickle reader
  (`pth.rs`: no Python); the tokenizer's SentencePiece-style BPE (byte fallback, Chinese words split into characters as
  the reference does).
- **Checked** against voxcpm's own code (`reference/voxcpm2/ref.py`, float32 on the CPU, its noise recorded): prompt
  tokens identical (plain, design, clone); the recording's latents rel 1.6e-6; both language models' prefill 4e-4 to
  1e-3; each patch from the reference's history and noise 1e-3 to 4e-2 (cos 0.99996+); the VAE 1.3e-6 to 2.8e-6.
  Run free, the half-precision differences grow through the quantizer and the guidance until a run takes another
  (equally valid) path - as two runs of the reference in two precisions do. Every mode's speech transcribes word for
  word (Whisper; Chinese and French too); a clone is 0.98 like its recording, another voice 0.92.
- **Speed** (B70, 2026-10-10): 22 patches a second (6.25 is real time): 9.9 s of speech in 3.2 s, the decoder 0.4 s.

## FireRedTTS3 Base

FireRedTTS3 Base (`audio/fireredtts3`, FireRedTeam, Apache-2.0): voice cloning in 24 languages and 21 Chinese dialects at
24 kHz from a recording and its transcript - a Qwen3-1.7B backbone, a flow-matching head that makes a patch (0.16 s) at a
time, RedAE (the codec) and a CAM++ speaker embedding (on the card). No built-in voices, no instructions: it clones.

```bash
nextsycl models pull fireredtts3
nextsycl audio gen "Please remember to bring your notebook." --model fireredtts3 --ref-audio r.wav --ref-text "what it says" [--language English] [--seed N]
nextsycl audio check <reference dump dir> --model fireredtts3 [--stages tokens,speaker,redae,prefill,dit,patches,codec]
```

- **Checked** against the package's own code (`reference/fireredtts3/ref.py`, float32 on the CPU, its noise recorded):
  prompt token ids identical; the speaker embedding 3e-6; RedAE's latents 9e-3 and decoder 3e-3; the backbone 4e-4; the
  flow head 5e-4; each patch (teacher-forced) 3e-4 to 2e-2, the stop logits 5e-5, the speech 4e-3.
- **Speed** (2026-12-04, half, the silo): tg B70 53 patches a second (6.25 is real time; 8.5x), B65 47 (7.6x); a sentence in about 1 s, 24 s of speech in 2.8 s, prompt (pp) 0.4 s; was 21 / 19. 4.7 GiB on the card.
- **Clone** (4 LibriSpeech speakers, 8 clips): likeness 0.953 (WavLM x-vector), WER 0.008; Qwen3-TTS Base 0.961 / 0.008.
- Text normalization (numbers, dates) is not ported; write them as words. Details: [ports/fireredtts3.md](ports/fireredtts3.md).

## Gepard

Gepard 1.1 (`audio/gepard`, nineninesix.ai, Apache-2.0; its NanoCodec under the NVIDIA Open Model License): quick speech in
English (US, UK), Spanish (Mexico), Portuguese (Brazil) and Dutch at 22.05 kHz - a 0.5B Qwen3.5 backbone that draws a whole
NanoCodec frame (32 FSQ codes, 21.5 a second) a step, 8 speaker rows from a Q-Former over the voice's codes. 42 preset
voices, or a voice cloned from a recording (no transcript; its first 15 s).

```bash
nextsycl models pull gepard
nextsycl audio gen "Please remember to bring your notebook." --model gepard [--voice tara_bay_area_f | --ref-audio r.wav] [--seed N] [--opt-temperature 0.3]
nextsycl audio check <reference dump dir> --model gepard [--stages ids,codes,prefix,prefill,frames,codec | speed]
```

- **Checked** against gepard_inference and NeMo's codec modules (`reference/gepard/ref.py`, float32 on the CPU): prompt ids
  identical; the codec encoder 4e-6 and its codes identical; the speaker rows 3e-4; the backbone and the heads' logits
  4e-4 to 5e-4 (teacher-forced; 99.9% of the heads' likeliest codes agree); the codec decoder 3e-6.
- **Speed** (2026-12-06, half, the silo: a frame's step as one recorded graph): tg B70 550 frames a second (21.5 is real
  time; 25.6x), B65 495 (23x); 5.4 s of speech in 0.25 s / 0.29 s warm (21.8x / 18.5x); the first request costs the same
  (its oneDNN primitives - the decoder in three fixed windows, prompts in buckets - are made at load, 2.2 s on a B65).
  A stream (`stream: true`) gives its first sound 0.05 s after the request (B65; it was the whole first group of
  sentences, 0.9 s), then a piece every 32 frames. NS_SILO=0: 236 / 214. 1.45 GiB on the card.
- **Quality** (4 LibriSpeech speakers, 8 clips, cloned without transcripts): likeness 0.943 (WavLM x-vector), WER 0.000;
  4 presets WER 0.008. FireRedTTS3 Base 0.953 / 0.008, Qwen3-TTS Base 0.961 / 0.008.
- A long text is said a group of sentences (about 30 words) at a time; no text normalization (write numbers as words).
  Details: [ports/gepard.md](ports/gepard.md).

## dots.tts

dots.tts SOAR (`audio/dotstts`, studio-dots-ai, Apache-2.0): voice cloning at 48 kHz - a Qwen2.5-1.5B LLM over the text
and the recording's patches, a patch encoder feeding each made patch (4 AudioVAE latents, 0.16 s) back, an 18-block
flow-matching head with a KV cache a step and guidance branch (10 Euler steps, guidance 1.2), CAM++ (on the card), the
AudioVAE (a BigVGAN-style decoder). With the recording's transcript it continues the recording; without it the
recording's speaker vector alone carries the voice. No built-in voices, no instructions.

```bash
nextsycl models pull dots-tts
nextsycl audio gen "Please remember to bring your notebook." --model dots-tts --ref-audio r.wav [--ref-text "what it says"] [--language English] [--seed N]
nextsycl audio check <reference dump dir> --model dots-tts [--stages tokens,speaker,frontend,vae,prefill,patches,free,codec,speed]
```

- **Checked** against the package's own code (`reference/dotstts/ref.py`, float32 on the CPU, its noise recorded):
  schedule ids identical; the front end (trim, resamplers, fbank) 1e-7 to 2e-6; the x-vector 3e-6; the AudioVAE encoder
  3e-5 and decoder 1e-6; patch encoder 4e-4, LLM 5e-4; each patch (teacher-forced) 3e-4 to 3e-2; stop probabilities 3e-6.
- **Speed** (2026-12-07, half, the silo: a patch as two recorded graphs): tg B70 32 patches a second on a 27 s paragraph
  (6.25 is real time; 5.1x), B65 28 (4.5x) - before the silo 27 / 22.6; a 3.2 s sentence warm (a server, the prompt
  cached) 0.85 s / 1.09 s; prompt (pp) 0.8 s the first time, kept for the last 4 recordings. 4.6 GiB loaded, 8.2 GiB at
  a 60 s request's peak.
- **Faster checkpoints** (cards `dots-tts-mf` - MeanFlow, 4 steps -, `dots-tts-mf-1step`, `dots-tts-mf-2steps` - sCM):
  likeness 0.959 / 0.957 / 0.952, WER 0.000 each (SOAR 0.959 / 0.000 on the same clips); tg B70 61 / 93 / 79 on the
  paragraph, the paragraph whole in 4.1 / 3.1 / 3.3 s (SOAR 6.7 s), a sentence in 0.55 / 0.43 / 0.45 s.
- **Clone** (4 LibriSpeech speakers, 8 clips): likeness 0.960 (WavLM x-vector), WER 0.000; the recording alone 0.950 /
  0.000; Qwen3-TTS Base 0.961 / 0.008, FireRedTTS3 0.953 / 0.008.
- Text normalization (numbers, dates) is not ported; write them as words. Not the streaming checkpoint (decode at the
  end). Details: [ports/dots-tts.md](ports/dots-tts.md).

## Ming-3.0-tts

Ming-3.0-tts (`audio/ming3`, inclusionAI's 0.5B checkpoint, MIT): speech in Chinese, English, Japanese, Korean, German,
French and Spanish at 44.1 kHz. A Qwen2 language model writes a hidden state a step, a flow-matching DiT (10 Euler
steps, guidance 2) makes the next 64-d AudioVAE latent from it (12.5 a second), a stop head ends it. A recording and its
transcript clone a voice (the recording's CAM++ embedding and latents go into the prompt); a description in
`instructions` designs one; 36 voices are built in.

```sh
nextsycl models pull ming3-tts
nextsycl audio gen "Hello there." --model ming3-tts --ref-audio r.wav --ref-text "what r.wav says"
nextsycl audio gen "你好。" --model ming3-tts --voice 灵小柔      # or --instructions "A calm, warm woman in her thirties"
nextsycl audio check <reference dump dir> --model ming3-tts [--stages text,prompt,spk,venc,prefill,steps,decode]
```

Options: `task` (tts, design, freeform, ip, basic, emotion, dialect), `emotion`, `speed` / `pitch` / `volume`, `dialect`,
`split`, `trim` (env `NS_MING3_*`, docs/environment.md). Inline sounds `[Laughter] [Sigh] [Breathing] ...`. A clone
without the transcript is refused. Flow steps (10) and guidance (2.0) are the card's settings (`defaults.steps` / `defaults.cfg`; the speech page's Advanced section shows them for engines with a flow stage; a request's `steps` / `cfg` win): more steps are slower and no better ([study](ports/ming3-tts.md#flow-steps-and-guidance-study-2026-12-04)). Opt-in speed: `NS_MG3_XMX=1` (matrix engines, half activations) B70 110 / B65 87 frames/s, and the `ming3-tts-int8` card (flow weights in int8) 132 / 103 (32 s text, tg; default 88 / 58), clone likeness within 0.005 of the default.
Details, parity and clone scores: [ports/ming3-tts.md](ports/ming3-tts.md).

- **Speed** (B70, 2026-12-04, with the model's silo): 88 latent frames/s (tg; 12.5 is real time, 7.0x), B65 57.7 frames/s (4.6x); a 32 s text in 4.9 s on the B70 (was 8.6 s), pp 0.2 s. NS_SILO=0: 51.7 / 41.

## Speaker encoders on the card (`crates/speakerenc`)

One shared component runs the TTS engines' speaker encoders: CAM++ (FireRedTTS3, Ming-3.0-tts, dots.tts) and ECAPA-TDNN (Qwen3-TTS
Base and Libra's x-vector path, Sophon). `crates/speakerenc` holds the plan (batch norms folded into the weights), the
fbank / mel front ends stay on the host, and `kernels/audio/speakerenc/spk.cpp` the float32 kernels; each engine's
`campplus.rs` / `speaker.rs` loads its own format into the plan. Each has a host switch (`NS_FRT_CAMPP`, `NS_MG3_CAMPP`,
`NS_Q3T_SPK`, `NS_SOPHON_SPK` = `host`). B65, warm: CAM++ 5 s 13 ms (host 0.16 s), 15 s 31 ms (0.40 s); ECAPA 5.2 s 12 ms
(49 ms), 15.7 s 31 ms (137 ms); card vs host rel <= 3e-6, cos 1.000000. Zonos3's encoder was already on the card; VoxCPM2,
S2 Pro, VibeVoice, Breeze TTS 2, Voxtral TTS, auk and OmniVoice have none.
