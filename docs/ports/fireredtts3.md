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
- CAM++ runs on the host (0.17 s for a 8.5 s recording).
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
| CAM++ speaker (512) | rel 3.2e-6 (own fbank 4.9e-6) |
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

| | B70 | B65 |
|---|---|---|
| patches a second, generation (6.25 is real time) | 20.5-21.3 | 18.9-19.0 |
| x real time, generation alone | 3.3 | 3.0 |
| 6-8 s of speech, wall (prompt 0.6-2.6 s included, load 3 s excluded) | 2.4-4.8 s | 2.8-4.5 s |
| on the card after load | 4.8 GiB (B65, measured) | |

The wall time is dominated by the generation; the prompt (RedAE encode, CAM++, prefill) is 0.6-1 s a request (the
longer ones were the first request after another run took the card). About 3,000 launches a patch: a command graph
(as voxcpm2's silo has) is the next step.

## Clone quality

Four LibriSpeech speakers (121, 4970, 1089, 2300), each cloned from one clip (`ref`) and its transcript, two sentences
each, seed 1, B70. Likeness: WavLM-base-plus-sv x-vector cosine against a held-out clip of the speaker (`reference/libratts/score.py`,
same-speaker threshold about 0.86); words: Whisper small's WER.

| system | likeness (mean of 8) | WER (mean of 8) |
|---|---|---|
| FireRedTTS3 Base | 0.953 (0.923-0.984) | 0.008 (one word of 16 in one clip) |
| Qwen3-TTS Base, in-context (libra-tts.md's run on the same clips and sentences) | 0.961 | 0.008 |

Per speaker (sentence 1 / 2): 121 0.960 / 0.935, 4970 0.941 / 0.951, 1089 0.947 / 0.923, 2300 0.981 / 0.984.

## Not verified / left

- No long-text test beyond two sentences a request; the sentence splitter is unit-tested only.
- No non-English, dialect or Chinese check against the reference (the reference dump is English); the language tags'
  ids are unit-tested against the reference's token order (sot = 151,676), and the English prompt ids are identical.
- Text normalization (see above).
- Speed work: launch count, a command graph, CAM++ on the card, int8.
