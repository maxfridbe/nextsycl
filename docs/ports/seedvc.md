# Seed-VC singing voice conversion (audio.styletransfer)

`audio/seedvc` (arch `seedvc`, card `seed-vc-sing`; GPL-3.0, Plachta/Seed-VC, opt-in): a vocal recording re-sung in another voice
(a recording of it or a saved voice), the melody kept, 44.1 kHz out. It is Seed-VC's `inference.py` for the f0-conditioned DiT
(`DiT_f0_44k`), reimplemented in Rust and SYCL. `cosyvoice3-vc` stays the default converter; this one is picked by `model` or by the
CLI's `--model`. The API is `audio.styletransfer`, the CLI `nextsycl audio convert`.

## Pipeline

```text
source -> 16 kHz -> Whisper-small encoder (50 Hz content, 768) ; RMVPE (100 Hz F0) -> shifted by pitch_shift (+ auto-f0-adjust to the target's median)
target -> 44.1 kHz mel [m1, 128] (prompt) ; CAM++ 192-d style
regulator: content_in_proj + F0 embedding (256 bins) -> 4 x (conv k3, GroupNorm, Mish) -> 1x1 conv, nearest-interpolated to the mel frame count
DiT   : U-ViT, 17 layers, 768 wide, 12 heads, interleaved rotary, SwiGLU, skips 0-7 -> 9-16; 30 Euler CFM steps, guidance 0.7 (batch of 2)
BigVGAN v2 44 kHz (weight norm folded, anti-aliased SnakeBeta) -> speech
```

Long sources run in windows of the DiT's 2,580-frame context (window = 2,580 minus the prompt's rows), crossfaded over 16 frames
(cos squared); Whisper reads its first 30 s then 25 s steps with 5 s of context; the target is cut to 25 s. Sources up to 120 s.

Own kernels (kernels/audio/seedvc/sv.cpp, `ns_audio_sv_*`): rms+adaLN, SwiGLU, the concatenations, the step input, GroupNorm+Mish,
average pool, transposed conv, anti-aliased Snake. The rest is shared (oneDNN products and attention, mm3 conv1d, the speaker
encoder crate). The DiT and Whisper run in half, RMVPE and BigVGAN in float32; RMVPE's two GRU recurrences run on the host.

Facts that cost time: `f0_to_coarse` marks unvoiced as bin 1 and wraps values over 255 to 0; torch's nearest interpolate indexes with
float32 `floor(i * in / out)`; `torch.median` returns the lower middle value; the RMVPE GRU runs over the rows padded to a multiple of
32 frames (truncating before it changed the last frames: rel 2.9e-2 on F0; running it over the padding gives 1e-7).

## Parity (reference/seedvc/ref.py: the model's own code, float32 on the CPU, a 10.2 s source and a 10.4 s target; B70, B65 the same)

`nextsycl audio check DUMP --model seed-vc-sing`:

| stage | rel error | max abs error | cosine |
|---|---|---|---|
| Whisper features (source / target) | 2.9e-7 / 2.5e-7 | 1.1e-5 / 1.3e-5 | 1.000000 |
| Whisper encoder (half; two reference outputs) | 2.0e-3 / 5.5e-4 | 4.7e-1 / 9.0e-2 | 0.999998 / 1.000000 |
| 44.1 kHz mel (source / target) | 3.4e-7 / 3.4e-6 | 3.0e-4 / 1.2e-3 | 1.000000 |
| fbank / CAM++ style | 1.6e-6 / 4.1e-6 | 2.2e-4 / 1.4e-5 | 1.000000 |
| RMVPE mel / salience (source) | 3.2e-7 / 3.1e-7 | 1.3e-4 / 1.0e-6 | 1.000000 |
| F0 Hz (source / target), voicing flips | 2.2e-7 / 1.6e-7, 0 of 2,045 | 3.7e-4 / 6.1e-5 Hz | 1.000000 |
| shifted F0 | 4.3e-8 | 7.6e-6 | 1.000000 |
| regulated content (source / target) | 5.3e-7 | 4.8e-7 / 5.4e-7 | 1.000000 |
| DiT input projection | 7.5e-7 | 2.9e-5 | 1.000000 |
| DiT transformer output / first velocity | 7.3e-4 / 3.7e-4 | 5.1e-1 / 1.9e-1 | 1.000000 |
| made mel (30 steps, forced noise) | 1.5e-4 | 1.8e-2 (mel values are log, about -11..2) | 1.000000 |
| BigVGAN on the reference's mel | 3.4e-5 | 7.8e-5 | 1.000000 |
| whole path: its cond rows | 1.2e-3 | 1.8e-3 | 0.999999 |
| whole path: waveform | 1.3e-1 | 2.9e-1 | 0.9917 |
| whole path: mel of the waveform | 2.8e-3 | 1.05 (one frame) | 0.999996 |

The whole-path waveform differs from the reference's by phase, not content: BigVGAN turns a mel off by 1e-4 into a sample-level
difference of a tenth while the mel of the output agrees to cosine 0.999996. Each stage alone is at its precision (the half-precision
Whisper encoder and DiT are the largest).

## Quality (the isolated vocal of an ACE-Step song, 24 s, into four LibriSpeech voices; reference/seedvc/score.py)

Targets are each speaker's ref clip; `to_target` is WavLM-SV likeness to the speaker's held-out clip (the ceiling is the target's own
ref against it, `prompt_to_held`). `f0_corr` and `contour_st` compare RMVPE F0 of the source (shifted by pitch_shift) with the output after
removing the median offset (`offset_st`); `auto_f0_adjust` moves the song to the target's register on purpose, so the offset is large
by design (the source is a high voice, the targets lower ones).

| run | f0 corr | contour (semitones, mean abs) | offset (st) | to target | ceiling | to source |
|---|---|---|---|---|---|---|
| seed-vc -> 1089 (auto f0) | 0.975 | 0.37 | -26.5 | 0.909 | 0.947 | 0.538 |
| seed-vc -> 121 | 0.889 | 0.47 | -16.0 | 0.895 | 0.960 | 0.825 |
| seed-vc -> 2300 | 0.997 | 0.23 | -21.2 | 0.885 | 0.995 | 0.570 |
| seed-vc -> 4970 | 0.998 | 0.18 | -13.6 | 0.753 | 0.975 | 0.824 |
| seed-vc -> 121, +5 st | 0.998 | 0.17 | -11.1 | 0.926 | 0.960 | 0.853 |
| seed-vc -> 1089, auto f0 off | 0.475 | 3.53 | -0.06 | 0.683 | 0.947 | 0.684 |
| seed-vc -> 1089, auto f0 off, -7 st | 0.957 | 0.23 | -7.005 (asked -7) | 0.746 | 0.947 | 0.645 |
| CosyVoice3 -> 1089 | 0.981 | 3.81 | -11.7 | 0.845 | 0.947 | 0.613 |
| CosyVoice3 -> 121 | 0.913 | 2.94 | -9.5 | 0.895 | 0.960 | 0.751 |
| seed-vc, 72 s source (chunked) -> 1089 | 0.978 | 0.30 | -26.5 | 0.885 | 0.947 | 0.593 |

Seed-VC keeps the melody to 0.2-0.5 semitones against CosyVoice3's 3-4 (CosyVoice3 re-speaks the line: it follows the contour but
not the notes), and with `auto_f0_adjust` off the requested shift is honored to 0.005 st. Likeness is on par (1089: 0.909 vs 0.845;
121: 0.895 vs 0.895); the 4970 voice is the weakest (0.753) and, with the song's register far from the target's, auto f0 is a large move.
Two caveats: the 1089 run with auto f0 off and no shift has f0 corr 0.475, because a high female melody put into a male prompt's
voice lands in an octave RMVPE reads as octave errors (the -7 st run, 0.957, is fine); and the likeness numbers use one source clip.

Samples (/var/mnt/4TBSSD/seedvc-samples/): source-vocals.wav, `sing-to-<speaker>-seedvc.wav` (1089, 121, 2300, 4970), `-up5`, `-keep`,
`-keep-down7`, `sing-to-<speaker>-cosyvoice.wav` (1089, 121), `long-72s-chunked-to-1089.wav`.

## Speed and memory (24 s source, 30 steps, 12 s target; sing time includes everything but weight loading, 1 s)

| card | cold (first call) | warm | 72 s source, 4 windows, warm |
|---|---|---|---|
| B70 | 5.7 s, RTF 0.238 | 3.4 s, RTF 0.141 | 9.5 s, RTF 0.132 |
| B65 | 7.7 s, RTF 0.321 | 5.6 s, RTF 0.232 | 15.7 s, RTF 0.218 |

CosyVoice3 on the same 24 s clip: RTF 0.12-0.13 on the B70. VRAM: 3.3-3.4 GiB in use at the peak (1.31 GiB of weights; the rest are
the windows' buffers, the same for 24 s and 72 s: a window is bounded by the 2,580-frame context); host RAM: the container's peak
was 0.5 GiB. (`NS_SVC_TIMES=1` prints the stage times and the card's peak.)

## API

```json
POST /rpc/audio.styletransfer
{"model": "seed-vc-sing", "source": "upload:vocals.wav", "voice": "narrator", "pitch_shift": 0, "auto_f0_adjust": true, "steps": 30, "cfg_rate": 0.7}
```
Options per request: `steps` (NS_SVC_STEPS), `cfg_rate` (NS_SVC_CFG), `pitch_shift` in semitones (NS_SVC_PITCH_SHIFT), `auto_f0_adjust`
(NS_SVC_AUTO_F0).

## GPL-3.0

The card's `license_note` states the obligations: Seed-VC is GPL-3.0 and `audio/seedvc` is a port of it (GPL-3.0-only). Running it on
your own machine asks nothing; distributing a build that includes it (dist/nextsycl, the container image) means offering the whole
corresponding source under the GPL, and the converted audio is yours. BigVGAN v2 and RMVPE are MIT, CAM++ and Whisper-small Apache-2.0.
The card is opt-in.

## Gaps

Not deployed or registered. No streaming form. The DiT is untuned (the first window pays oneDNN's first use: 5.7 s cold against
3.4 s warm). The speech (non-singing) 22 kHz and the 44k base model without f0 are not ported. Voice isolation of a full song is
the caller's step (`audio.isolate`). Auto f0 can move a melody many octaves; for a large register gap prefer an explicit
`pitch_shift` with auto f0 off.
