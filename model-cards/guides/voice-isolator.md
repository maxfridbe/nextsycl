# Voice Isolator (Inworld): audio.isolate

A recording in, its voice and its background out: `POST /rpc/audio.isolate` with `audio` (WAV, MP3, FLAC, Ogg or M4A as
base64, a data URL, or `upload:<name>` from audio.upload). The answer links two float WAVs at the recording's rate and
length, sample-aligned with it: `data[0]` the voice, `data[1]` the background (the recording less the voice). Read them
with `system.files.get {kind: "audio", name}`.

- **What counts as voice**: speech, singing, laughter and other vocal sounds; music, noise, room tone and other sounds
  go to the background. Several voices stay together (it does not separate speakers).
- **Levels**: nothing is normalized. The voice can peak above full scale where the voice and the background added up
  past it; the files are float32, so nothing is clipped. Turn the voice down yourself if you write it as 16-bit PCM.
- **Rates and channels**: any rate (resampled to 48 kHz with kaiser_best and back); stereo is mixed to mono.
- **voice-isolator** (offline, the best quality): every frame sees its whole 8 s chunk; long recordings go in 8 s chunks
  overlapping by 2 s. `chunk_seconds` / `overlap_seconds` change that (the checkpoint's own are best).
- **voice-isolator-realtime** (causal): the recording rendered exactly as a live stream of it would be, with
  `lookahead_ms` 0, 20 (default) or 40 - more look-ahead, a little cleaner, more latency. Use it to hear what a live
  session would give; for files, the offline model is cleaner.
- `background: false` leaves the background file out.
