# FireRedTTS3 Base: port brief

FireRedTTS3 (FireRedTeam, 2026; arXiv 2608.17492) is a speech model with zero-shot voice cloning in 24 languages and 21
Chinese dialects at 24 kHz. nextsycl runs its Base checkpoint as the `audio/fireredtts3` engine (arch `fireredtts3`, card
`model-cards/audio/fireredtts3.yml`, kernels `kernels/audio/fireredtts3`).

## Sources

- **Weights**: https://huggingface.co/FireRedTeam/FireRedTTS3 (revision dcf1bdcd): `fireredtts3_base/model.safetensors`
  (8.5 GB, float32), `redae/model.safetensors` (3.8 GB, float32), `campp/campplus_voxceleb.bin` (29 MB),
  `text_tokenizer/tokenizer.json`. Half on the card (the embedding tables stay on the disk: a row a token).
- **Upstream code**: https://github.com/FireRedTeam/FireRedTTS3 (`fireredtts3/llm/fireredtts3_base.py`,
  `fireredtts3/redae/redae.py`, `fireredtts3/campp`, `fireredtts3/utils/text_normalize.py`).

## License

Apache-2.0 (weights, code, the CAM++ speaker encoder inside). Commercial use allowed; it clones voices, so clone only your
own or ones you have permission to use.

## The model

```text
recording (24 kHz, padded ahead to 3,840 samples) -> RedAE encoder -> latents [4n, 64] (25 a second)   -> prompt patches
                                                  -> CAM++ (16 kHz fbank)  -> speaker [512]
prompt = [spk_proj_llm(speaker)] [text tokens] [patch_encoder(4 latents) a row each]       Qwen3-1.7B backbone, cached
every patch: the flow head (11 DiT blocks of 1,024, adaLN, conv + attention + MLP) over 12 rows (8 history + 4 noisy)
             conditioned on the backbone's last 3 rows (dit_head) and the speaker; 10 Euler steps, guidance 2 against
             a zeroed condition; the made patch re-enters the backbone through the patch encoder (8 blocks of 1,024)
stop head on the backbone's last row (sigmoid >= 0.5, after 6 patches); at most 400 patches
RedAE decoder over the recording's latents + the made ones, the recording's samples cut; sentences cross-faded 50 ms
```

What the port does differently from the reference, on purpose:

- Matrices are half on the card, activations float32 (the reference is float32 on the CPU for the check).
- The patch encoder's interleaved-pair rotary is folded into the weights (q / k rows permuted at load) so the engine's
  rotate-half kernel serves it. RedAE's Qwen3 layers use rotary base 10,000 (transformers' default: the reference config
  sets none); the backbone's is 1,000,000.
- Each step's adaLN modulation (time embedding through its MLP and the nine chunks) is precomputed once a request.
- Text front end: the reference's text cleaning, space cleaning and sentence splitting are ported (`text.rs`); its text
  normalization (wetext / an LLM for numbers and dates) and fastText language identification are not (the script of the
  text decides the language; a request's `language` overrides it). This is the one place behaviour differs.
- CAM++ runs on the card (the silo, float32: 13 ms for 5 s of speech, 23 ms for 14.6 s; the host path is `NS_FRT_CAMPP=host`, 0.16 s and 0.39 s); only its fbank stays on the host (float64, threaded, 3 ms).
- No int8.

## Check

`nextsycl audio check <dump dir> --model fireredtts3` against `reference/fireredtts3/ref.py` (the package's own code,
float32 on the CPU, patched to eager attention; the noise it drew is recorded). Input: LibriSpeech 121's 8.46 s clip
and transcript, text "Please remember to bring your notebook tomorrow, because we will review every chapter before the
exam.", English, seed 0, 44 patches. Run on a B70, half weights.

| stage | result |
|---|---|
| prompt token ids (40) | identical |
| fbank | rel 2.2e-6 |
| CAM++ speaker (512) | rel 3.2e-6 (own fbank 4.9e-6) on the host; on the card rel 3.0e-6 (own fbank 4.6e-6), card vs host 2.6e-6, cos 1.000000 |
| RedAE encoder, after its Qwen3 | rel 1.0e-2 (cos 0.99995) |
| RedAE encoder, after the downsample | rel 9.0e-3 |
| latents | rel 8.8e-3 (cos 0.99996) |
| RedAE decode of the latents | rel 2.8e-3 |
| backbone prefill (94 rows) | rel 4.0e-4 (last row 2.9e-4) |
| flow head, first evaluation, guided / unguided | rel 5.1e-4 / 6.0e-4 |
| patches, teacher-forced (the reference's patches fed back, its noise) | 44 of 44; rel 3.4e-3 all, 3e-4 to 2e-2 each |
| backbone row each step | rel 2.3e-4 |
| stop logits | rel 5.1e-5; same patch count |
| decoder on the reference's patches (7.04 s) | rel 4.3e-3 (cos 0.99999) |

The encoder's 1e-2 is half-precision round-off through 18 layers (the rows with the largest error are the loudest); it
does not grow into the later stages (the prefill from the reference's latents is 4e-4).
Run free, a clone differs from the reference's as two precisions do; the speech below is the test of it.

A first run used rotary base 1,000,000 in RedAE and was 0.27 off (the per-row error was zero at position 0 and grew:
a position error); transformers' default 10,000 fixed it.

## Speed and memory (2026-12-04; B70 = GPU 0, B65 = GPU 1; half; 10 flow steps, guidance 2)

Before the silo (the shared kernels, eager) and after (NS_SILO default). Generation = patches a second (6.25 is real
time; tg: one patch is 4 latents, 0.16 s of sound); prompt = RedAE encode, CAM++, resample, prefill (pp).

| | B70 before | B70 after | B65 before | B65 after |
|---|---|---|---|---|
| patches a second, generation (tg) | 21.3 | 52.5-53.1 | 19.1 | 47.4 |
| x real time, generation alone | 3.4 | 8.4-8.5 | 3.1 | 7.6 |
| one sentence (45-54 patches), generation | 2.3-2.6 s | 0.9-1.0 s | 2.6 s | 1.1 s |
| ~24 s of speech (145-153 patches), generation | 7.0-7.2 s | 2.7-2.8 s | 7.7-8.0 s | 3.1-3.2 s |
| prompt (pp), a clip of 6-10 s | 0.5-0.6 s | 0.4 s | 0.5 s | 0.4 s |
| prompt (pp), a clip of 5 s, speaker encoder on the host / on the card | | 0.21 / 0.053 s | | 0.22 / 0.065 s |
| prompt (pp), a clip of 14.6 s, speaker encoder on the host / on the card | | 0.45 / 0.077 s | | 0.46 / 0.10 s |
| speaker encoder alone (fbank + network), 5 s / 14.6 s, host | | 0.157 / 0.389 s | | 0.159 / 0.383 s |
| speaker encoder alone (fbank + network), 5 s / 14.6 s, card | | 0.010 / 0.020 s | | 0.013 / 0.029 s |
| launches a patch | about 3,000 | 2 (recorded graphs of about 1,400 + 300 nodes) | | |
| on the card after load | 4.8 GiB | 4.7 GiB | 4.8 GiB | 4.7 GiB |

Where a patch goes on the B70 now (graph timings): the flow head 11.4 ms (10 evaluations, 1.1 ms each; their floor, the
weights read once at the card's measured 460 GB/s, is about 0.8 ms), the patch encoder and the backbone step 7.3 ms (the
patch encoder about 1.3 ms of it). A patch is about 7.1 GB of weights read (flow head 3.7, backbone 3.4); at 53 patches a
second the card moves about 380 GB/s of it.

### Tuning (the silo, `kernels/audio/fireredtts3/silo/`)

- `frs.cpp`: the backbone's decode step as five launches a layer (fused gemv with the RMS norm, the residual add and
  SwiGLU as flags; whole attention with the position read from device memory, so a recorded graph is valid for every
  step). Copied from the Qwen3-TTS silo's kernels, then changed.
- `frd.cpp`: the flow head's block fused: the gated residual add, the next norm and the modulation in one kernel that
  writes the product's half input (and, for the width-3 convolutions, the three taps unfolded); Mish with the unfold;
  rotary and the 12-row group attention in one kernel. A block is 11 launches instead of about 36.
- `frm.cpp`: the flow head's products on oneDNN with a half result, bias and GELU as post-ops (the shared linear
  multiplies in one type and converts the result in a second launch). The width-3 convolutions are products over
  K = 3 x 1,024 with the weights permuted to [co][tap][ci] and kept half.
- The patch is two recorded SYCL graphs (flow head; patch encoder + backbone), replayed; the state they use is
  persistent (sized once, so the pointers stay valid across sentences and requests) and they are re-recorded when
  the modulation table or the guidance changes. The first patch of a process runs eager (oneDNN primitives made).
- The flow modulation table is cached per engine by step count; the last 4 prompts (recording hash) are cached; the
  resampler is a phase-table windowed sinc (prompt 0.6 s to 0.4 s).
- CAM++ on the card (round 2; since the speaker-encoder work its kernels and plan live in the shared `crates/speakerenc` and `kernels/audio/speakerenc/spk.cpp`, `frc.cpp` is gone; numbers unchanged): float32, no shared kernel touched. Direct convolutions
  (1-D with stride / dilation / padding, 2-D 3x3 and 1x1 with a stride over the frequency) whose batch norms are folded
  into the weights (stored [ci][tap][co], so a work-item's output channels are one vector read) and a bias; a norm
  *before* a convolution (the dense layers' and the transitions') is read with the input as scale / shift / ReLU; the
  residual add, ReLU and the masking's sigmoid gate are epilogues. A work-item makes 4-16 output channels of one
  position; the 1-D convolutions split their input channels over 8 lanes of a work-group and merge through local memory
  (the dense layers' sums are hundreds long over only ~425 positions: 17 ms to 6 ms for that alone). The pooled
  context (mean + 100-frame segment means) is a work-group a channel, the statistics pooling one launch. The whole
  network is about 330 launches, no host step between; the buffers are made per recording (nothing stays on the card
  but the 27 MiB of weights, 24 ms to fold and upload at load). The fbank stays on the host in float64 (what keeps its
  rel 2.2e-6), threaded over frames (20 ms to 3 ms for 8.5 s). `NS_FRT_CAMPP=host` runs the old host network (the
  reference path, also the path without a silo or with `NS_SILO=0`).
- `NS_FRT_FAST=0` runs the shared-kernel path; `NS_FRT_GRAPH=0` the silo without recorded graphs; `NS_SILO=0` no silo.
- Steps 1 / 5 measured 8.6 / 13.5 ms a patch (10 steps: 19 ms).

What did not pay off: four rows a sub-group in the gemv (no change, G2 7.27 ms both); a sub-group-a-row rewrite of the
fused norm (53 to 45 patches/s: slower than the work-group version); an XMX gemm for the 24-row products (estimated 5%).
Each graph node costs about 4 us, so launches are no longer the limit: the kernels' reads are.

## Clone quality

Four LibriSpeech speakers (121, 4970, 1089, 2300), each cloned from one clip (`ref`) and its transcript, two sentences
each, seed 1, B70. Likeness: WavLM-base-plus-sv x-vector cosine against a held-out clip of the speaker (`reference/libratts/score.py`,
same-speaker threshold about 0.86); words: Whisper small's WER.

| system | likeness (mean of 8) | WER (mean of 8) |
|---|---|---|
| FireRedTTS3 Base | 0.953 (0.923-0.984) | 0.008 (one word of 16 in one clip) |
| FireRedTTS3 Base, after the silo (B70) | 0.952 (0.928-0.982) | 0.008 (one word of 16 in one clip) |
| FireRedTTS3 Base, CAM++ on the card (B70) | 0.952 (0.924-0.985) | 0.008 (one word of 16 in one clip) |
| Qwen3-TTS Base, in-context (libra-tts.md's run on the same clips and sentences) | 0.961 | 0.008 |

Per speaker (sentence 1 / 2): 121 0.960 / 0.935, 4970 0.941 / 0.951, 1089 0.947 / 0.923, 2300 0.981 / 0.984.

## Not verified / left

- No long-text test beyond two sentences a request; the sentence splitter is unit-tested only.
- No non-English, dialect or Chinese check against the reference (the reference dump is English); the language tags'
  ids are unit-tested against the reference's token order (sot = 151,676), and the English prompt ids are identical.
- Text normalization (see above).
- Speed work left: what remains of the prompt is RedAE's encoder (about 0.1 s for 8.5 s; the card CAM++ is 0.01-0.03 s of it now,
  its dense-layer products at about 0.2 TFLOP/s could go to a split-precision XMX product, worth about 5 ms), the patch encoder's fusions (about 0.25 ms of 1.3),
  oneDNN post-ops for Mish (about 0.9 ms a patch), int8 flow-head weights (about 25% estimated, needs its own
  quality check). The silo's flow-head products are half-weight oneDNN: guided flow error 4.4e-4 vs 5.1e-4 shared,
  unguided 5.5e-4 vs 6.0e-4, all patches 2.8e-3 vs 3.4e-3, speech 4.3e-3 (unchanged).
