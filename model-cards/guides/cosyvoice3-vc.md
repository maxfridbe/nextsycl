# CosyVoice3 voice conversion: audio.styletransfer

A recording in, the same words and timing in another voice out: `POST /rpc/audio.styletransfer` with `source` (the recording to
re-speak: WAV, MP3, FLAC, Ogg or M4A as base64, a data URL, or `upload:<name>` from audio.upload) and the voice to speak it in,
either `target` (a recording of that voice, same forms) or `voice` (a saved voice). The answer links a 24 kHz WAV.

- **Words, timing and delivery are the source's**; the timbre follows the target. No text and no transcript are needed.
- **Target**: 5 to 15 s of clean speech of one person is plenty; a longer one is cut to its first 30 s. A noisy or music-backed
  target gives a noisy voice.
- **Source**: up to 30 s in one call (the speech tokenizer's window); cut longer recordings first. Any rate and channel count
  (resampled, channels mixed). Speech in the languages CosyVoice3 knows (Chinese, English, Japanese, Korean, German, Spanish,
  French, Italian, Russian and some dialects) converts best; singing and sound effects do not.
- `seed` makes a request repeatable (the same request, the same sound).
