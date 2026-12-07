# Seed-VC singing voice conversion: audio.styletransfer

A recording in, the same words, timing and melody in another voice out: `POST /rpc/audio.styletransfer` with `model: "seed-vc-sing"`,
`source` (the recording to re-sing: WAV, MP3, FLAC, Ogg or M4A as base64, a data URL, or `upload:<name>` from audio.upload) and the
voice to sing it in, either `target` (a recording of that voice, same forms) or `voice` (a saved voice). The answer links a 44.1 kHz WAV.
Without `model` the call goes to the speech converter (cosyvoice3-vc) when it is enabled; this one is for singing.

- **Words, timing and melody are the source's**; the timbre follows the target. No text, no lyrics and no transcript are needed.
- **Target**: 5 to 25 s of clean singing or speech of one person (a longer one is cut to its first 25 s). A noisy or music-backed
  target gives a noisy voice. A voice sung in the register you want the result in works best.
- **Source**: up to 120 s in one call (longer sources are done in windows of about 30 s with a short crossfade between them).
  Any rate and channel count (resampled, channels mixed). Take the voice alone: a recording with music behind it converts the
  music too. `audio.isolate` first when you have a mix.
- **Register**: by default the source's voiced pitch is moved to the target's median (`auto_f0_adjust`), so a female lead sung
  by a male voice comes out in his range. `options: {"auto_f0_adjust": false}` keeps the source's register (a voice outside its
  range sounds strained); `options: {"pitch_shift": 12}` moves the melody up that many semitones (-24 to 24) on top.
- `options: {"steps": 30}` is the diffusion's step count (more is slower and a little cleaner; 10 is Seed-VC's command-line
  default) and `cfg_rate` (0.7) its guidance.
- `seed` makes a request repeatable (the same request, the same sound).
- **License**: the model's code and weights are GPL-3.0 (Plachta's Seed-VC); see the card's license note.
