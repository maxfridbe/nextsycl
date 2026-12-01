# H3's stand-in text encoders: smaller Qwens through a Plato's Key

[← video](../video.md)

MiniMax H3 conditions its denoiser on the hidden state after layer 50 of Qwen3-VL-32B (`crates/h3/src/te.rs`, the
Q4_K_M GGUF): [tokens, 5120] rows. **Plato's Key** (Hazy Research) is a closed-form ridge map from another model's
hidden states into those rows; **ComfyUI-H3-Text-Encoders** (Alisson Anjos, github.com/alisson-anjos/ComfyUI-H3-Text-Encoders
at f779805, Apache-2.0) calibrated keys for H3 (huggingface.co/Alissonerdx/TE-PK-Minimax-H3 at 973b0fb). The denoiser
is untouched: it reads the mapped rows as it reads the 32B's. Ported from nextcuda (19ca0eb), widened here to every
Qwen donor and every quantization the qwen35 engine reads.

```text
  rows  = the donor's hidden states at the key's layers, side by side per token        [T, layers x d_donor]
  cond  = ((rows - donor_mean) R) scale + target_mean   (folded: rows W^T + b, on the card)   [T, 5120]
  cond[0] = the 32B's token-0 row (its attention sink, h3_qwen32b_token0_sink) when the mapped one is weak (rms < 50)
```

- **ridge** keys: one layer (`tap_layer -1`: the final norm's output) over the donor's own tokens (Qwen3.5's tokenizer,
  no template, at most 512).
- **lora** keys: six taps (`donor_layers`, transformers' `hidden_states` indices) and `alignment: forced_qwen_seg` - the
  prompt cut into Qwen2's tokens (the 32B's, without MiniMax's added ones), each piece through the donor's tokenizer
  alone, the row of its last donor token kept: one row a 32B token - with a rank-32 LoRA on the donor's attention
  (full-attention layers' q/k/v/o) and MLP (gate/up/down) projections while it encodes (`te_lora.*`, scale alpha/rank).
- **legacy**: Qwen3.8-27B's first key (`minimax_h3_32b_pk_qwen3.8_27b`: one layer, fit to the 9B stand-in's output - its
  file's val R² is 0.03). Kept because it is in the repository; it is the worst match here.

Not ported: the Gemma 4 and Inkling-2-Mini keys (other architectures and tokenizers: char-overlap alignment, other
engines), and every `pk_lora_vision` key (pictures through the donor's vision tower - experimental upstream). A prompt
that shows the encoder pictures keeps the 32B.

## In nextsycl

| Part | Where |
|---|---|
| the donor as a text encoder | `llm/qwen35` (the engine Qwen3.8-27B runs on): `Qwen35::load_encoder` (no head, no vision tower, no drafts), `hidden_rows` (every row through the layers and the output norm; taps `inp_embd`, `l_out-N`, `result_norm`), `set_lora` (an adapter's LoRAs, uploaded float32, B scaled) - engine API, no fork; `LayerLoras` gained the FFN gate |
| the stand-in | `crates/h3/src/standin.rs`: keys read and folded, the two alignments, the map as one product on the card (`ops::Linear`), the sink; the request's choice (`choice_of`), the files by role (`standin_files`), `auto`'s order and memory estimate |
| rule 4 | the foundation may not name an engine: `standin::install` takes an opener; the program installs `cli/nextsycl/src/video/standin.rs` (a `Donor` over `Qwen35`) before a video engine loads. The video kernel library links the qwen35 engine's kernels and the generic ones it binds (`kernels/build.sh`) |
| jobs | `crates/h3/src/jobs.rs`: `TeFiles.standin`, `standin_of`, `standin_pick` (text-only check, `auto`), `standin_pieces` (the prompt cache), `encode_pieces_as` (the answer's `text_encoder`); job `te-check` (below) |
| the fit helper | `nextsycl_diffusion::encoder_fit::pick` (pure: the own encoder when it fits its room, else the first stand-in that fits the card's free memory) - any engine with a big text encoder can use it; H3 is the only one wired |
| API | `video.generate`: `te_key` (native, ridge, lora, legacy, auto), `te_donor` (0.8b, 2b, 4b, 9b, 27b), `te_quant` (bf16, q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m). The studio queue checks them (`queue.rs te_choice`: a stand-in is H3's - HV15, MovieRoll and Regenerate-2K refuse it; `te_donor` / `te_quant` need ridge, lora or legacy; legacy needs 27b) and passes them to the job. `--opt-te_key` etc. for `nextsycl video` |
| cards | every H3 card's `optional_files` (new: `pull --optional` fetches them, else they register when already in place - model-cards/README.md): `te-donor-<donor>-<quant>` (Qwen3.5 0.8B / 2B / 4B / 9B from unsloth's GGUFs in bf16 (0.8B, 2B), Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M; Qwen3.8-27B Q8_0 / UD-Q4_K_M, the chat cards' files), `te-key-<donor>-<kind>` (the 11 qwen keys), `te-sink`. 9B Q8_0 is MOSS-Image's file |
| prompt cache | a stand-in's conditioning is kept per prompt, keyed on the donor, key and sink files (path, size, time) and the text (`H3_PROMPT_CACHE`, default ~/.cache/nextsycl/h3-prompts) |

Text only: a presentation with pictures or clips (`first_frame` with `te_pictures`, references) or an `embedding:NAME`
takes the 32B whatever was asked, and the log and `text_encoder.why` say so.

## Parity with the reference

`reference/h3-platos-key/ref.py` runs ComfyUI-H3-Text-Encoders' own code - `nodes.py` `_HFPlatosKeyCLIP` as
`PlatosKeyHFTextEncoderLoader` builds it, `platos_key_core.apply_platos_key`, `_load_te_lora_pairs`,
`_forced_qwen_encode`, the token-0 sink - over transformers 5.21's Qwen3.5 on the CPU (a podman container, 8 CPUs, a
memory cap, read-only mounts), on the four prompts of `reference/h3-platos-key/prompts.json` (an H3 prompt with a
spoken line; a one-sentence scene; three shots; Portuguese, Chinese, digits and a clock time), against the rows the
engine dumped (`te-check --out`). Per token, ours against theirs:

| our donor | key | theirs in | cos mean (4 prompts) | cos min | rel err |
|---|---|---|---|---|---|
| 0.8B bf16 | lora | float32 | 0.999999999 | 0.999999996 | 3e-6 - 8e-6 |
| 0.8B Q8_0 | lora | float32 | 0.99997-0.99998 | 0.99975 | 5e-4 - 1.2e-3 |
| 0.8B Q4_K_M | lora | float32 | 0.9980-0.9985 | 0.9936 | 5e-3 - 9e-3 |
| 0.8B Q8_0 | ridge | float32 | 0.99965-0.99980 | 0.9981 | 2e-3 - 6e-3 |
| 9B Q8_0 | lora | bfloat16 | 0.99997-0.99998 | 0.99992 | 6e-4 - 1.1e-3 |
| 9B Q8_0 | ridge | bfloat16 | 0.9991-0.9998 | 0.948 | 4e-3 - 1.4e-2 |

The bf16 donor (the reference's own weights) matches to float32 rounding: the port is exact; the rest is the GGUF's
quantization. Same row counts everywhere (forced segmentation: the 32B's; ridge: the donor's own tokens), token 0
(the sink) 1.0. Their mapped rows against our 32B give the same per-token cosine as ours (0.9583 / 0.8627 / 0.9447 /
0.9152 for 0.8B lora - ours 0.9583 / 0.8629 / 0.9445 / 0.9151).

## How close to the 32B: donor x quantization x key

`nextsycl video job te-check` (B65, the int8 model with no blocks resident): each stand-in's rows against our 32B's
rows, per token, on the four prompts; token 0 apart (the sink: 0.9999+ everywhere). A ridge key's rows are on the
donor's tokens: each 32B token is compared with the donor row over its last byte. Mean (p10) per prompt, then the mean
of the four:

**lora** keys:

| donor : quant | p0 (p10) | p1 (p10) | p2 (p10) | p3 (p10) | mean | card peak |
|---|---|---|---|---|---|---|
| 27b q8_0 | 0.977 (0.954) | 0.901 (0.770) | 0.968 (0.943)* | 0.950 (0.917)* | **0.949** | 25.85 GiB |
| 27b q4_k_m | 0.976 (0.954) | 0.902 (0.768) | 0.967 (0.942) | 0.950 (0.917) | **0.949** | 15.63 GiB |
| 9b q8_0 | 0.976 (0.953) | 0.900 (0.757) | 0.965 (0.943) | 0.946 (0.917) | **0.947** | 8.07 GiB |
| 9b q6_k | 0.976 (0.953) | 0.900 (0.757) | 0.965 (0.942) | 0.946 (0.917) | **0.947** | 6.59 GiB |
| 9b q5_k_m | 0.976 (0.953) | 0.900 (0.756) | 0.965 (0.942) | 0.946 (0.916) | **0.947** | 5.89 GiB |
| 9b q4_k_m | 0.976 (0.953) | 0.900 (0.756) | 0.965 (0.943) | 0.946 (0.916) | **0.947** | 5.18 GiB |
| 9b q3_k_m | 0.973 (0.951) | 0.897 (0.754) | 0.962 (0.940) | 0.944 (0.915) | **0.944** | 4.38 GiB |
| 4b q8_0 | 0.973 (0.947) | 0.894 (0.742) | 0.963 (0.936) | 0.939 (0.901) | **0.942** | 4.57 GiB |
| 4b q6_k | 0.973 (0.947) | 0.894 (0.743) | 0.963 (0.936) | 0.939 (0.900) | **0.942** | 3.83 GiB |
| 4b q5_k_m | 0.973 (0.947) | 0.894 (0.749) | 0.962 (0.936) | 0.939 (0.900) | **0.942** | 3.46 GiB |
| 4b q4_k_m | 0.972 (0.946) | 0.893 (0.733) | 0.962 (0.936) | 0.938 (0.902) | **0.941** | 3.09 GiB |
| 4b q3_k_m | 0.970 (0.945) | 0.890 (0.729) | 0.960 (0.935) | 0.937 (0.897) | **0.939** | 2.66 GiB |
| 2b bf16 | 0.967 (0.930) | 0.884 (0.721) | 0.956 (0.915) | 0.929 (0.874) | **0.934** | 5.71 GiB |
| 2b q8_0 | 0.967 (0.930) | 0.884 (0.721) | 0.956 (0.915) | 0.929 (0.874) | **0.934** | 1.96 GiB |
| 2b q6_k | 0.967 (0.928) | 0.884 (0.721) | 0.956 (0.914) | 0.929 (0.874) | **0.934** | 1.68 GiB |
| 2b q5_k_m | 0.967 (0.929) | 0.883 (0.720) | 0.955 (0.915) | 0.929 (0.872) | **0.934** | 1.56 GiB |
| 2b q4_k_m | 0.966 (0.931) | 0.885 (0.719) | 0.955 (0.914) | 0.928 (0.874) | **0.933** | 1.41 GiB |
| 2b q3_k_m | 0.963 (0.925) | 0.882 (0.719) | 0.952 (0.909) | 0.925 (0.870) | **0.930** | 1.26 GiB |
| 0.8b bf16 | 0.958 (0.909) | 0.863 (0.689) | 0.945 (0.898) | 0.915 (0.859) | **0.920** | 2.34 GiB |
| 0.8b q8_0 | 0.958 (0.909) | 0.863 (0.688) | 0.945 (0.897) | 0.915 (0.858) | **0.920** | 1.03 GiB |
| 0.8b q6_k | 0.958 (0.909) | 0.862 (0.688) | 0.944 (0.897) | 0.915 (0.859) | **0.920** | 0.91 GiB |
| 0.8b q5_k_m | 0.958 (0.909) | 0.863 (0.691) | 0.944 (0.896) | 0.915 (0.860) | **0.920** | 0.88 GiB |
| 0.8b q4_k_m | 0.957 (0.910) | 0.859 (0.683) | 0.943 (0.896) | 0.914 (0.858) | **0.918** | 0.79 GiB |
| 0.8b q3_k_m | 0.953 (0.908) | 0.857 (0.684) | 0.939 (0.891) | 0.910 (0.858) | **0.915** | 0.76 GiB |

**ridge** keys:

| donor : quant | p0 (p10) | p1 (p10) | p2 (p10) | p3 (p10) | mean | card peak |
|---|---|---|---|---|---|---|
| 27b q8_0 | 0.898 (0.764) | 0.727 (0.494) | no room | no room | **0.812** | 25.06 GiB |
| 27b q4_k_m | 0.901 (0.819) | 0.733 (0.452) | 0.873 (0.720) | 0.734 (0.277) | **0.810** | 15.08 GiB |
| 9b q8_0 | 0.943 (0.862) | 0.815 (0.504) | 0.911 (0.828) | 0.859 (0.707) | **0.882** | 7.83 GiB |
| 9b q6_k | 0.942 (0.867) | 0.818 (0.499) | 0.910 (0.825) | 0.860 (0.727) | **0.883** | 6.37 GiB |
| 9b q5_k_m | 0.939 (0.866) | 0.805 (0.496) | 0.907 (0.834) | 0.856 (0.680) | **0.877** | 5.67 GiB |
| 9b q4_k_m | 0.921 (0.822) | 0.815 (0.478) | 0.902 (0.791) | 0.844 (0.663) | **0.871** | 4.96 GiB |
| 9b q3_k_m | 0.918 (0.804) | 0.740 (0.378) | 0.909 (0.854) | 0.846 (0.737) | **0.853** | 4.14 GiB |
| 4b q8_0 | 0.922 (0.849) | 0.807 (0.550) | 0.915 (0.778) | 0.769 (0.430) | **0.853** | 4.36 GiB |
| 4b q6_k | 0.918 (0.849) | 0.816 (0.551) | 0.914 (0.762) | 0.774 (0.425) | **0.855** | 3.63 GiB |
| 4b q5_k_m | 0.921 (0.835) | 0.821 (0.526) | 0.903 (0.758) | 0.788 (0.492) | **0.858** | 3.26 GiB |
| 4b q4_k_m | 0.887 (0.740) | 0.772 (0.485) | 0.890 (0.720) | 0.742 (0.329) | **0.823** | 2.88 GiB |
| 4b q3_k_m | 0.839 (0.612) | 0.756 (0.492) | 0.773 (0.457) | 0.727 (0.435) | **0.774** | 2.46 GiB |
| 2b bf16 | 0.938 (0.860) | 0.829 (0.488) | 0.925 (0.840) | 0.841 (0.669) | **0.883** | 5.63 GiB |
| 2b q8_0 | 0.938 (0.861) | 0.830 (0.488) | 0.925 (0.840) | 0.840 (0.674) | **0.883** | 1.88 GiB |
| 2b q6_k | 0.937 (0.859) | 0.827 (0.488) | 0.924 (0.845) | 0.841 (0.686) | **0.882** | 1.60 GiB |
| 2b q5_k_m | 0.935 (0.863) | 0.825 (0.477) | 0.919 (0.826) | 0.841 (0.676) | **0.880** | 1.47 GiB |
| 2b q4_k_m | 0.933 (0.859) | 0.826 (0.481) | 0.920 (0.838) | 0.852 (0.732) | **0.883** | 1.33 GiB |
| 2b q3_k_m | 0.902 (0.824) | 0.814 (0.461) | 0.879 (0.755) | 0.836 (0.730) | **0.858** | 1.18 GiB |
| 0.8b bf16 | 0.925 (0.841) | 0.816 (0.509) | 0.916 (0.847) | 0.852 (0.761) | **0.877** | 2.29 GiB |
| 0.8b q8_0 | 0.925 (0.841) | 0.816 (0.510) | 0.915 (0.847) | 0.853 (0.761) | **0.877** | 0.98 GiB |
| 0.8b q6_k | 0.924 (0.844) | 0.818 (0.494) | 0.915 (0.846) | 0.848 (0.758) | **0.876** | 0.86 GiB |
| 0.8b q5_k_m | 0.921 (0.844) | 0.800 (0.550) | 0.911 (0.844) | 0.853 (0.757) | **0.871** | 0.82 GiB |
| 0.8b q4_k_m | 0.916 (0.831) | 0.810 (0.503) | 0.909 (0.847) | 0.849 (0.759) | **0.871** | 0.74 GiB |
| 0.8b q3_k_m | 0.900 (0.823) | 0.778 (0.514) | 0.894 (0.816) | 0.844 (0.733) | **0.854** | 0.71 GiB |

**legacy** (27B):

| donor : quant | p0 (p10) | p1 (p10) | p2 (p10) | p3 (p10) | mean | card peak |
|---|---|---|---|---|---|---|
| 27b q8_0 | 0.862 (0.775) | 0.720 (0.399) | no room | no room | **0.791** | 25.06 GiB |
| 27b q4_k_m | 0.860 (0.767) | 0.724 (0.401) | 0.843 (0.760) | 0.744 (0.630) | **0.793** | 14.84 GiB |

\* the B70's (the B65 had 26.0 GiB free by then; the load refused: "needs about 26.1 GiB"). The B70's te-check (9
stand-ins) gave the same cosines to the third digit.

Where it falls off:
- **The key matters more than the donor or its bits.** Every LoRA key beats every ridge key (0.8B LoRA 0.920 against the
  best ridge, 2B / 9B 0.883). A short prompt (prompt 1, 20 tokens) is the hardest for all (LoRA 0.86-0.90, ridge 0.72-0.83).
- **LoRA keys hold to Q4_K_M**: 9B 0.947 at Q8_0, Q6_K, Q5_K_M and Q4_K_M alike; 4B, 2B, 0.8B lose 0.001-0.002 at
  Q4_K_M; **Q3_K_M** costs 0.003-0.005. bf16 equals Q8_0 (to the fourth digit) in twice the card.
- **Ridge keys fall from Q5_K_M**: 9B 0.882 (Q8_0) -> 0.871 (Q4_K_M) -> 0.853 (Q3_K_M); 4B 0.853 -> 0.823 -> 0.774 (and
  rows as low as -0.37 at Q3_K_M); 2B and 0.8B hold to Q4_K_M, drop at Q3_K_M.
- **Donor size**: LoRA 0.8B 0.920, 2B 0.934, 4B 0.942, 9B 0.947, 27B 0.949 - 27B buys 0.002 over 9B for three times the
  card and four times the time. 27B ridge (0.81) and legacy (0.79) are the worst keys here.
- nextcuda saw lora 0.90-0.95 and ridge 0.84-0.93 for the 9B on its four prompts: the same picture.

## Card memory and time

The encoder's peak is the card's use over its level before the encode (the driver's free memory polled every 10 ms,
every allocation counted: weights, LoRA, map, caches, work), the int8 denoiser loaded with no blocks resident. Time is
the encode from the request to the rows (key read and folded, donor loaded from the page cache, its pass, the map):

| encoder | card peak | encode, B70 | encode, B65 |
|---|---|---|---|
| **the 32B (native)**, Q4_K_M streamed | **1.07-1.11 GiB** | 17.7-27 s cold (file), 1.0-4.2 s warm (pinned copy) | 16-22 s cold, 1.1-5.3 s warm |
| 0.8B Q4_K_M / Q8_0 lora | 0.79 / 1.03 GiB | 1.1-1.4 s | 1.1-1.3 s |
| 2B Q8_0 lora | 1.96 GiB | 3.0-3.5 s | 2.4-3.2 s |
| 4B Q8_0 lora | 4.56 GiB | 2.0-7.0 s | 4.4-6.6 s |
| 9B Q4_K_M / Q8_0 lora | 5.18 / 8.07 GiB | 9.0-9.3 / 9.9-14.4 s | 3.9-9 / 10.9-14.3 s |
| 9B Q8_0 ridge | 7.83 GiB | 2.5-2.8 s (10.2 cold) | 1.2-2.0 s |
| 27B UD-Q4_K_M / Q8_0 lora | 15.6 / 25.9-26.4 GiB | 37-42 / 41-65 s | 36 / 56-74 s (Q8_0: refused when the card had 26.0 GiB free) |

- **On nextsycl the stand-in does not save card memory**: the 32B streams its layers through pinned host memory and
  holds ~1.1 GiB of the card while it encodes (nextcuda keeps it resident, 16.5 GB - there the 9B's 9.5 GB is a saving).
  Only 0.8B (0.8-1.0 GiB) is as small; the 9B holds 5-8 GiB. And the encoder is gone before the denoiser's sequence is
  made, so no stand-in lets a longer clip or a bigger canvas fit (budget.rs's `fit_clip` sees the same room after
  either).
- **What it does save is host memory and the cold read**: the 32B keeps a 14.4 GiB pinned copy of its layers in host
  RAM between clips (or, without the room, reads 16.5 GB from the file every clip: the 17-27 s above); a stand-in reads
  0.5-9 GB. The LoRA keys' time is mostly the key's fold on one host thread (R [6 x d, 5120] transposed and scaled:
  9B's 126 M values); ridge keys are 1-3 s.
- **Faster**: only against a cold 32B (the first clip of a worker, or a host without room to pin): 0.8B / 2B LoRA in
  1-3 s against 17-27 s. Against a warm 32B (1-4 s) a stand-in is as fast (0.8B, 2B) or slower (4B and up).

### te_key auto (opt-in)

`auto` asks `nextsycl_diffusion::encoder_fit::pick`: the 32B when its estimate (`TextEncoder::card_bytes`: two layers'
blocks, the widest matrices in half, the activations, 0.5 GiB - 1.6 GiB for 75 tokens, measured 1.1) fits the kernels'
book and the card's free memory; else the first stand-in in `auto_order` (LoRA 9B, 27B, 4B, 2B, 0.8B, finer
quantizations first; then the ridge keys) whose estimate (`standin::card_bytes`: the donor's matrices without its
embedding and head, half / bfloat16 as float32, twice the key file, 0.75 GiB of work - measured 0.3-0.5 GiB) fits the
card's free memory (a stand-in allocates through its own context, outside H3's book); else the 32B. Only the
stand-ins whose files the model has are tried. The default stays `native`: the numbers above give no reason to leave
the 32B when it fits.

Checked on the B70 (`video job encode --json '{"te_key": "auto", ...}'`, the int8 model resident, prompt 0):

```text
default:                te     : auto: the 32B fits (1.6 GiB of the 12.1 GiB that can be had)
--opt-mem-fraction 0.6: te     : auto: the 32B needs 1.6 GiB, 1.2 GiB can be had: the stand-in 9b-q8_0 lora (8.3 GiB of the card's 11.9 GiB free)
                        encoded: 75 x 5120 by the stand-in in 13.3 s, the card at 26.59 GiB after the donor's pass
```

The answer's `text_encoder` (generate and encode jobs) is `{"ran": "native" | "standin", "standin": "9b-q8_0 lora", "why":
"...", "seconds", "load_seconds", "pass_seconds", "card_used_gib", "cached"}`.

## Same-seed clips

832x480, 5.17 s (124 frames), 10 steps, seed 7, the int8 model fully resident, prompt 0 (a woman in a green raincoat on a
park bench, locked-off medium shot, one spoken line; rain and traffic):

| mode (te_key) | card | encode | sampling | whole clip | card after the donor's pass |
|---|---|---|---|---|---|
| native | B70 | 3.0 s | 69.0 s | 90.6 s | - (the 32B: +1.1 GiB) |
| ridge (9B Q8_0) | B70 | 10.7 s | 58.1 s | 83.0 s | 26.4 GiB |
| lora (9B Q8_0) | B70 | 11.6 s | 58.1 s | 87.8 s | 26.6 GiB |
| native | B65 | 9.9 s | 89.2 s | 123.7 s | - |
| ridge (9B Q8_0) | B65 | 2.4 s | 89.2 s | 113.8 s | 26.1 GiB |
| lora (9B Q8_0) | B65 | 4.6 s | 89.1 s | 114.0 s | 26.3 GiB |

Each clip is its own process (`video job generate --here`), so the 32B pays a first clip's cost every time (the file
read into its pinned copy; 3.0 / 9.9 s here, 1-4 s for a daemon's later clips) and the 9B its load from the page cache
(10-12 s the first time on the B70, 2-5 s once the file is cached). Sampling and decoding are the same denoiser and
decoder (the B70's native run sampled 11 s slower: that run's first-use warm-up, not the encoder). The whole clip moves
with the encode only: within 10 s either way.

Frames (10, 50, 90, 120 of each, looked at): all six keep the prompt - the same woman type in a green
raincoat on a slatted park bench, trees and lawn behind, the camera locked off at medium shot, her mouth moving through
the line in the middle frames. The two cards give the same frames per mode (same seed). The stand-ins change details
the 32B left open: ridge and lora put a road with passing cars behind the lawn (the soundscape's "distant traffic", which
the 32B's clip leaves out) and a white collar under the coat; ridge's face differs most from native's, lora's framing
and face sit closer to it. No visible rain in any of the three (the 32B's neither). The sound is there at the same level
(B70: mean -22.8 / -22.4 / -21.9 dB, peak -3 dB); the words were not checked by ear.

## Open

- **Q3_K in the qwen35 silo**: a prompt pass over Qwen3.5-9B Q3_K_M with the silo (`libnextsycl-qwen35.so`, the b65
  variant) never returned on the B65 (the load finished; 0.8B Q3_K_M ran; `NS_SILO=0` ran 9B). The text encoder now
  loads a file with Q3_K matrices on the shared kernels (`load_as`, logged); the silo's Q3_K path is not found yet
  (dequant.cpp's `DQ3K` looks bounded; the variant only changes the decode norm). The quality rows for Q3_K_M were
  measured on the shared kernels.
- The LoRA keys' host fold (R transposed and scaled on one thread) is most of a 4B / 9B LoRA encode: fold once per key
  and keep it, or fold on the card.
- The donor loads per encode (no residency between clips; the prompt cache covers a repeated prompt).
- Gemma 4 / Inkling-2-Mini keys (char-overlap alignment, their engines) and the `pk_lora_vision` keys are not ported.
- An orphaned gpu_lock waiter from a cancelled card-0 run (`python3 ... wait 0 14400`, pid 874827) may still be
  polling on hardac1; it holds no lock and exits when card 0 is idle or at its 4 h limit.

## Files on hardac1

Donors `/var/mnt/4TBSSD/nextsycl-models/qwen3.5-donors/` (22 GGUFs, sha256 as the cards), keys and sink
`/var/mnt/4TBSSD/nextsycl-models/minimax-h3/te-standin/`, the reference's HF weights `/var/mnt/4TBSSD/pk-ref/`
(Qwen3.5-0.8B, Qwen3.5-9B: reference only), the build copy `~/src/nextsycl-pk` (target and dist on the 4TB), runs and
clips `~/src/pk-out/`.
