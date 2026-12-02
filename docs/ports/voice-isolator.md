## Voice isolation (audio.isolate): Inworld's Voice Isolator, offline and realtime

`audio.isolate` takes a recording (any rate, channels mixed to mono) and answers its voice and its background (the
recording less the voice), each a 32-bit float mono WAV at the recording's rate and length, sample-aligned with it, at
its own level - what Inworld's package (`VoiceIsolator.isolate`, `voice-isolate`) gives. Request: `audio` (base64, a
data URL or `upload:<name>`), `model` (`voice-isolator` | `voice-isolator-realtime`; none: the loaded isolator, else
`voice-isolator`, else the first enabled), `lookahead_ms` (realtime: 0, 20 - the default -, 40), `chunk_seconds` /
`overlap_seconds` (offline: default the checkpoint's 8 / 2), `background` (false: the voice alone), `options`
(`precision`, `chunks`, `threads`), and the job fields every model method takes (`wait`, `label`, `rsvp_s`,
`max_willing_to_wait_s` ...). Answer: `{created, data: [{url, role: "voice", rate, seconds, format}, {..., role:
"background"}], nextsycl: {took, seconds, rate, lookahead_ms, realtime_factor}}`; the files come back through
`system.files.get {kind: "audio", name}`. A model that is not an isolator is `invalid_params` at submit. OpenAI has no
isolation endpoint, so there is no /v1 route (docs/api-standard.md); the audio server's own route is
`POST /internal_api/audio/isolate`, and the audio page shows an Isolate panel for an isolator (pick a file, the
look-ahead for the realtime model, players and downloads for both answers).

The model (inworld/voice-isolator at 9b0285b, Apache-2.0; the package inworld-voice-isolation 1.0.0, code at
github.com/inworld-ai/voice-isolator c73b3fa): 48 kHz mono, STFT n_fft 2048 / hop 480 (centred, periodic Hann), 46
bands (100 Hz wide to 1 kHz, 250 to 4 kHz, 500 to 8 kHz, 1 kHz to 16 kHz, 2 kHz to 24 kHz), one token a band and frame
(a per-band layer norm and linear to width 512, plus a band embedding), seven blocks - four of time attention (rotary
positions, 8 heads of 64, "exclusive" self-attention: each output minus its projection on its own value) then attention
across the 46 bands, three of bidirectional Mamba (state 16, conv 4, expand 2) along time then across the bands - and
per-band heads giving each bin `spec * 2 tanh(m) + tanh(r) / max(|tanh(r)|, 1) * 0.5 |spec|`, inverse STFT, added to the
input. Offline: 8 s chunks overlapping by 2 s, linear crossfades, the last chunk ending at the clip's end. The realtime
checkpoint is causal (attention window 1,200 frames, time Mamba forward only, a look-ahead embedding for 0 / 2 / 4
frames), and the package renders a file through its stream: zero-padded analysis frames, 6 s attention windows with
2 s crossfades (a second lane starts each crossfade with the Mamba state cloned and an empty attention past; the
decoder's raw outputs blend linearly; the new lane carries on), each frame's output read the look-ahead later, overlap-
added with the window's squared envelope.

### The engine (audio/voiceisolator, kernels/audio/voiceisolator)

- `model.rs`: the checkpoint's architecture from its safetensors metadata (anything the released files do not use -
  dual mode, mode FiLM, several passes - refused), every tensor checked by name and shape at load; float32 on the card
  (278 MiB offline, 256 MiB realtime). The 46 encoders and the 46 decoder heads are packed into strided batches padded
  to the widest band (85 bins), as the package's own stream packs them. The forward pass runs over chunks (several
  together offline) in a band-major token layout: a band's frames are a run of rows (time sequences), a frame's bands
  rows F apart (band sequences), so neither attention nor Mamba needs a transpose.
- `vi.cpp` (the engine's own kernels, float32): oneMKL products, layer norm (a band's own weights for the heads, the
  decoder's modulation folded in), the band encoders' gather and norm, rotary positions, row softmax (causal or not),
  the exclusive projection, a frame's 46-band attention in local memory, GELU (erf), Mamba's depthwise convolution with
  SiLU (forward, reversed for the backward direction, a carried tail in), its tail for the next lane, the selective scan
  (16 states in registers a channel; forward or reversed; the carried state in and out at a frame), the decoder's
  outputs gathered into bins.
- `dsp.rs` (host): band edges, the STFT and its inverse (float64 radix-2 FFT, threads), the bounded correction, the
  render's windows and crossfade (torch.linspace's two halves), torchaudio's kaiser_best resampling (its float32
  filter, float64 sums).
- `lib.rs`: offline (chunks batched on the card) and the stream (lanes of up to 800 frames, each a causal forward from
  the previous lane's Mamba states, captured at the frame before the next crossfade; blend, read-ahead, overlap-add).
- The silo (`silo/vis.cpp`, `libnextsycl-voiceisolator.so`): the products in oneMKL's XMX compute modes, for the
  `precision` option (below). Without the silo the engine runs float32 only.

### Parity (the B70, `nextsycl audio check DUMPS --model ID`)

The reference: `reference/voiceisolator/ref.py`, the package itself on the CPU in float32 (torch 2.x CPU, torchaudio,
`VoiceIsolator(..., device="cpu", precision="fp32")`), every stage of the first chunk dumped. Clips: the package's own
demo recordings (`demo/examples`: sample_1, 14 s; sample_2, 24.7 s, three offline chunks and five stream lanes;
sample_14, 10.8 s, LibriSpeech with hiss), two LibriSpeech utterances (the demo's sources) over a public-domain big-band
recording (US Air Force Band of the West, "Dimensions in Blue", Wikimedia Commons) at 0 dB and -5 dB voice-to-music,
and the 0 dB mixture at 44.1 kHz (the resampling path both ways).

Offline (`voice-isolator`), each stage fed the reference's own input:

| clip | prep (kaiser) | STFT | encoders .. block 6 | decoder raw | chunk's voice | whole voice: max error, SI-SDR | background SI-SDR |
|---|---|---|---|---|---|---|---|
| real14 (10.8 s) | exact | rel 1.6e-7 | rel 1.1e-7 .. 1.1e-6 | rel 3.8e-7 | max 1.2e-7, 135.2 dB | 2.1e-7, 134.4 dB | 128.2 dB |
| real2 (24.7 s, 3 chunks) | exact | - | - | rel 1.3e-6 | max 6.7e-8, 137.0 dB | 1.2e-7, 136.7 dB | 119.7 dB |
| real1 (14 s) | exact | | | | | 9.2e-7, 115.6 dB | 114.8 dB |
| music 0 dB (20 s) | exact | rel 1.6e-7 | rel 1.0e-7 .. 1.3e-6 | rel 4.2e-7 | max 1.6e-7, 129.4 dB | 2.8e-5, 92.8 dB | 92.5 dB |
| music -5 dB (20 s) | exact | | | | | 9.3e-5, 85.5 dB | 90.6 dB |
| music 0 dB at 44.1 kHz | rel 8.8e-7 | | | | | 1.6e-4, 79.9 dB | 79.5 dB |

Realtime (`voice-isolator-realtime`, the stream's blended raw outputs and the whole voice):

| clip | look-ahead | raw (rel) | voice: max error, SI-SDR |
|---|---|---|---|
| real14 | 0 / 20 / 40 ms | 4.4e-7 (20 ms) | 2.4e-7 / 2.4e-7 / 3.3e-7; 133.3 / 133.6 / 133.3 dB |
| real2 (5 lanes) | 0 / 20 / 40 ms | 1.7e-6 (20 ms) | 1.3e-7 / 2.1e-7 / 1.5e-7; 134.1 / 134.5 / 134.5 dB |
| music 0 dB | 0 / 20 / 40 ms | 3.0e-5 (20 ms) | 1.4e-4 / 7.5e-5 / 4.4e-5; 85.8 / 87.7 / 91.6 dB |
| music 0 dB at 44.1 kHz | 0 / 20 / 40 ms | 4.9e-5 (20 ms) | 6.3e-4 / 2.5e-4 / 2.1e-4; 74.2 / 78.6 / 78.6 dB |

The speech recordings match PyTorch's float32 to its rounding (130+ dB). The music mixtures land lower (75-93 dB) though
their first chunk fed the reference's own STFT is again 129 dB: the network is more sensitive on them, and the
difference is the STFT's float32 rounding (ours a float64 FFT, PyTorch's pocketfft in float32, rel 1.6e-7) carried
through - an error of ~1e-5 in a voice peaking at 0.85, spread evenly over the clip, not a seam or a drift. The 44.1 kHz
clip adds the resampler's (its float32 filter built in a different order: 8.8e-7). Every voice + background equals
the recording to float32 rounding.

Through the audio server (the build copy's `nextsycl audio serve ID --here --port 1818x --host 127.0.0.1 --gpu 0`,
`tests/api/test-isolate.py --api server --voice` LibriSpeech 2277-149896-0032 at 48 kHz, mixed with the script's drawn
music at 0 dB): every answer two mono float WAVs at the recording's rate and length, voice + background = the
recording to 3e-8, the voice's level within 0.06 dB of the clean voice's; SI-SDR from 0.05 dB (the mixture) to 19.08 dB
offline and 17.43 / 18.06 / 17.93 dB realtime at 0 / 20 / 40 ms (the background the same against the music); 10.8 s
in 0.93 s offline, 0.57-0.84 s realtime (the first request after a load pays the kernels' first use). The audio
server's /internal_api/info lists the isolator (`lookahead_ms [0, 20, 40]`, default 20) for the page.

### Speed and memory (the B70)

`nextsycl audio isolate long180.wav --model ID --repeat 2 --gpu 0`: a 180 s, 48 kHz mixture (the LibriSpeech
utterances looped over the big-band recording at 0 dB), the whole `isolate` timed (the STFT, the passes, the inverse,
the crossfade; no resampling at 48 kHz), the second run quoted (the first is within 1.5% of it). Seconds a minute of
audio = the run's seconds / 3; real-time factor = 180 / the run's seconds.

| model, precision | chunks a pass | 180 s took | seconds a minute of audio | x real time |
|---|---|---|---|---|
| voice-isolator, fp32 | 1 (default) | 12.04 s | 4.01 | 14.9 |
| voice-isolator, fp32 | 2 | 11.69 s | 3.90 | 15.4 |
| voice-isolator, fp32 | 8 | 11.68 s | 3.89 | 15.4 |
| voice-isolator, bf16x2 (default since 2026-12-01) | 8 | 9.58 s | 3.19 | 18.8 |
| voice-isolator, bf16 | 8 | 8.40 s | 2.80 | 21.4 |
| voice-isolator-realtime, fp32, look-ahead 20 ms | lanes of 800 frames | 10.44 s | 3.48 | 17.2 |

Where an 8 s chunk's 0.37 s goes (`NS_VI_PROFILE=1`, the queue drained between stages, fp32): time attention 105 ms
(4 blocks), band attention 86 ms, time Mamba 85 ms (3 blocks, both directions), band Mamba 88 ms, encoders and
decoder 4 ms; on the host, for the 180 s clip, the STFT 50 ms and the correction, inverse and crossfade 0.38 s. The
time scales with the chunks (one chunk keeps the card busy: 8 together are no faster), and it is the float32 products
(oneMKL on the vector units, ~11 TFLOPS sustained) that take most of it; the silo's XMX modes are the speed lever:

| precision | voice SI-SDR against the reference (real1, real14, real2 / music 0 dB, -5 dB, 44.1 kHz) | speed |
|---|---|---|
| fp32 | 115.6, 134.4, 136.7 / 92.8, 85.5, 79.9 dB | 1.0x |
| bf16x2 (two bfloat16 parts a value) | 108.9, 114.2, 116.0 / 92.6, 85.3, 79.9 dB | 1.23x |
| bf16 | 58.7, 63.3, 66.3 / 58.8, 56.1, 58.8 dB (max error 2e-4 - 1e-3) | 1.41x |

bf16x2 is the default since 2026-12-01 (the user's choice: 1.23x for a voice within 1e-5 of float32's); `precision: fp32` gives the reference's numbers, and without the silo the engine runs fp32. (oneMKL's bf16x3 measured no faster than float32 here and its tf32 mode changed no bit on the B70: not offered.) The
package itself runs bfloat16 autocast by default on CUDA, so `bf16` is what its GPU users get; the default here stays
fp32, the reference's numbers.

Memory: the weights are 278 MiB (offline) and 256 MiB (realtime) in float32; the card held 2.18 GiB in all during an
offline pass of one chunk (the default) and during a realtime lane, 3.93 GiB with 2 chunks a pass, 14.45 GiB with 6-8
(each chunk's work is ~1.7 GiB: 46 x 801 tokens through 2,048-wide Mamba projections, the time attention's scores a head
at a time). Host: the clip at 48 kHz, its spectrum and the outputs in float32 (about 20 MB a minute). Both cards ask
2.5 GiB (vram_gib) over the 2.18 measured.

A live session's algorithmic latency (not served yet, below) would be the 2048-sample window plus the look-ahead:
42.7 + 0 / 20 / 40 ms; the realtime model renders a minute in 3.5 s on the B70, 17x faster than it arrives.

### Gaps

- **No live streaming.** `audio.isolate` renders a whole recording; the realtime model answers what a live stream
  would have given, all at once. A WebSocket stream needs: (1) a per-session state on the card - each attention block's
  key / value cache for the current lane and the next (800 frames x 46 bands x 512 x 2, ~150 MB a lane in float32), the
  three time-Mamba blocks' tails and states (already `Carry`); (2) a forward over a block of new frames that attends to
  the cached keys (a scores product against past + new keys with the causal mask, rotary positions at the lane's slot
  index) - today's `forward` takes a whole lane; (3) the host's incremental analysis (frames as their 2048 samples
  arrive), the lane switch every 600 frames, and overlap-add release - `Stream`'s logic, ported; (4) a route: OpenAI's
  Realtime has no isolation session, so it would be a WebSocket under `/internal_api/` reached through the door (the
  user's call: a new public WebSocket would be a route outside the standard). Estimate: (2) ~1 day with its parity check
  against the package's `Stream` (pushes of 0.5 s and of 10 ms), (1) + (3) ~1 day, (4) and a page mode ~1 day: about
  3 days. Throughput is not the obstacle (17x real time whole; a 4-frame block is small work, its latency dominated by
  ~60 kernel launches - a SYCL graph per block size would be the tuning).
- **The B65 is untested** (the instructions kept testing to the B70); the kernels are plain SYCL and oneMKL and the
  memory is a fraction of either card, but its parity and speed are not measured. The cards say `gpus: '0,1'`.
- **The front door path is checked through the audio server** (`tests/api/test-isolate.py --api server` against the
  build copy's `nextsycl audio serve` on 127.0.0.1); production's door was not used for tests. `audio.isolate`'s
  front-door code (model choice, submit checks, the job, `system.files.get`) is covered by the unit tests only until it
  is deployed.
- **Speed**: the float32 products dominate (above); the band attention and Mamba kernels are plain (a work-item a
  channel's scan, a work-group a frame's 46 bands). The silo holds only the XMX product modes. The host's inverse STFT
  and crossfade (0.38 s for 3 minutes) run after each pass rather than beside the next.
- **Not ported**: the package's `offline_passes` > 1 (the released files use 1), dual-mode checkpoints and mode FiLM
  (no released file uses them; the engine refuses such a file at load), `isolate_many`'s batching of several clips,
  the stream's `cache_frames` / `window_frames` / `crossfade_frames` overrides (its defaults are what is rendered).
- **Long recordings** are held whole on the host and answered as two float WAVs (a minute is 11.5 MB each at 48 kHz);
  the request body carries the recording as base64 (or `upload:` it first with audio.upload).
