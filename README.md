<p align="center"><img src="docs/logo-card.svg" alt="nextsycl - the swiss-army compute engine: video, chat, image, music" width="520"></p>

We stand on the shoulders of giants.

# nextsycl

- **A curated Ollama for everything a local machine needs** - chat, images, video, music and speech
- **Use our kernels for your engine** - every engine is a library, its kernels SYCL you can build on
- **No CUDA, no PyTorch, no Vulkan** - SYCL only, optimized for Intel Arc
- **No Python**
- **No Node**
- **Every useful model, optimized**
- **Silo architecture** - only do what is best for model X; tuning for other hardware goes in a variant ([silos and variants](#silos-and-variants-how-tuning-stays-out-of-each-others-way), [CONTRIBUTING.md](CONTRIBUTING.md) rule 6)
- **Test driven** - nothing is committed until it beats the base, with the same results
- **A single API control plane** - the front door on :8000
- **A Docker-style CLI** - `nextsycl <kind> start | stop | ps | logs | ...`
- **A porting methodology** - [CONTRIBUTING.md](CONTRIBUTING.md) and [the SYCL porting skill](skills/sycl-porting/SKILL.md)
- **A video scene scripting method** - [the video scene scripting skill](skills/video-scene-scripting/SKILL.md): staging, sound at a cut, and the checks for a scene of several clips

## RUN

`nextsycl models pull <id>`, then pick it in the front door (:8000) or the chat front end - or `nextsycl llm start <id>`
for a chat model. Measured speeds: tg (token generation, decode) / pp (prompt processing):

**On two 32 GB cards** (measured on an Arc Pro B70 + B65, 61 GB of host RAM, an NVMe; two B70s at least as fast):

| id | model | speed |
|---|---|---|
| `deepseek-r1-iq1s` | **DeepSeek-R1 671B** (unsloth UD-IQ1_S, 131 GiB) - the experts that do not fit VRAM in pinned RAM (multiplied on the CPU) and on the NVMe | ~8 tok/s / ~135 tok/s, 32K context |
| `glm-5.3-flash-uncensored-256k` | **GLM-5.3-Flash** uncensored IQ2 | ~18 tok/s / 450-1,100 tok/s, to 256K |
| `glm-5.3-flash-reap50-iq3m`, `-256k`, `-512k`, `-1m` | **GLM-5.3-Flash REAP-50** IQ3_M (half the routed experts pruned; silo IQ3_S kernels) | tg 17.5-19.7 (15.6 at 248K; 1M card ~16.5) / pp 470-1,020 tok/s, 871 at 248K, 482 at 1M; [ladder](docs/ladders/glm-5.3-flash-reap50-iq3m_ladder_stats.md) |
| `deepseek-v4-flash-iq2m`, `-256k` | **DeepSeek-V4-Flash 284B** (unsloth UD-IQ2_M, 84.7 GiB) - the experts beyond VRAM in pinned RAM; llama.cpp pages it from the disk (no result in 100 minutes) | ~27 tok/s with its MTP draft block (26 at 3.7K, 17 at 256K) / 635-1,000 tok/s (943 at 256K), 128K or 256K context (1M tested: 287 tok/s prompt, 12 tok/s decode) |
| `deepseek-v4.1-flash-iq2xxs`, `-fast` | **DeepSeek-V4.1-Flash-1017** (Unsloth's UD-IQ2_XXS: 146 GiB of experts in IQ1_S-Q2_K by layer, its 126 GiB Engram table inside the file read a row at a time) - the experts beyond VRAM in pinned RAM and the NVMe. `-fast`: cold low-weight experts left out, attention in q4_K (perplexity +3-5%); a 12,000-token novel without a loop | exact: tg 7-9 tok/s after a prompt (~14 sustained) / pp 125 (2.5K) to 440-470 tok/s (25K-140K). `-fast`: tg 11-13 tok/s after a prompt (25.3 sustained over 12K tokens of prose; 21.4 over 512) / pp 118-187 (2.5K) to ~475 tok/s (140K); 128K context. [Ladder](docs/ladders/deepseek-v4.1-flash-iq2xxs_ladder_stats.md) |
| `deepseek-v4.1-flash-q2kxl`, `deepseek-v4.1-flash-iq1m` (each also `-fast`), `deepseek-v4.1-flash-q3kxl` | other quants of the same model, secondary: UD-Q2_K_XL (178 GiB of experts) keeps a 12,000-token novel clean where UD-IQ2_XXS drifts from ~8,000 words; UD-IQ1_M (experimental) is faster but perplexity +9% and repeats from ~5,000 words (llama.cpp too); UD-Q3_K_XL is near the original. [Port notes](docs/ports/deepseek41-unsloth.md#other-quants) | Q2_K_XL: tg 8.8 exact / 19.2 `-fast` (512 tokens), 22.3 `-fast` sustained. IQ1_M: tg 16.2 / 25.8. Q3_K_XL: tg ~4.4 |
| `deepseek-v4.1-flash-xq`, `-fast` | **DeepSeek-V4.1-Flash-1017 XQ v3, uncensored** (IndrasMirror; experts in Q3_K / Q2_0 / ternary PTQ1_0 each by its own, 142 GiB; DeepSeek's Engram shards beside it). [Port notes](docs/ports/deepseek41-xq.md) | tg 10.7 exact / ~22 `-fast` (512 tokens) / pp 78-410, 128K; thinks by default |
| `ling-3.1-flash-1019-iq1m` | **Ling-3.1-flash-1019** (inclusionAI, 560B / 25B active, bartowski IQ1_M 145 GB; Kimi Delta Attention + gated MLA, 512 experts; the experts beyond the cards' ~45 GiB in pinned RAM and read from SSD; text only) | tg 12.3 / 11.8 / 11.5 tok/s at 2K / 10K / 38K (13.5 code, 15.8 prose) / pp 190 / 278 / 304 tok/s; [port notes](docs/ports/ling3.md) |
| `minimax-m3.1-flash-iq1m` | **MiniMax-M3.1-Flash** UD-IQ1_M (129 GB; 128-expert MoE with sparse attention; the experts beyond the cards' 47 GiB read from SSD / pinned RAM; text only) | tg ~7.4 (6.0 at 31K, still warming; was 0.9) / pp 113-121 tok/s, 2K-8K (89 at 31K); [ladder](docs/ladders/minimax-m3.1-flash-iq1m_ladder_stats.md) |
| `nemotron-3.5-super-q2kxl` | **Nemotron 3.5 Super 120B-A12B** (unsloth UD-Q2_K_XL; hybrid Mamba-2 / latent MoE / attention; text only) | ~40 tok/s with its MTP drafts (30 without) / ~790-1,140 tok/s, 32K (128K tested: 868 / 34) |
| `nemotron-3.5-super-iq1m` | **Nemotron 3.5 Super** UD-IQ1_M (the same; or on the B70 alone, experts in pinned RAM: ~21 tok/s / ~350 tok/s at 2K) | ~46 tok/s with MTP (32 without) / ~880-1,470 tok/s, 32K (128K tested: 1,120 / 38); `-b70`: the B70 alone, ~21 / 450-560; [ladder](docs/ladders/nemotron-3.5-super-iq1m_ladder_stats.md) |

**On one 32 GB card** (measured on an Arc Pro B70):

| id | model | speed |
|---|---|---|
| `qwen3.8-flash-next-iq2_xs` | **Qwen3.8-Flash-Next** 125B MoE IQ2_XS (MTP drafts) | ~80 tok/s / ~1,200 tok/s, 128K |
| `qwen3.8-flash-next-coder-iq1_m` | **Qwen3.8-Flash-Next Coder** IQ1_M | ~77 tok/s / ~1,400 tok/s, 128K |
| `qwen3.8-27b-q4` | **Qwen3.8-27B** dense UD-Q4_K_M (MTP drafts) | 43-49 tok/s, 128K |
| `muse-glimmer-30b-q8` | **Muse Glimmer 30B** abliterated, dense Q8_0 with its DFlash drafter (reasons on its to=self channel) | 30-77 tok/s by text (18.7 without drafts) / ~1,350 tok/s (1,215 at 35K), 128K; [ladder](docs/ladders/muse-glimmer-30b-q8_ladder_stats.md): pp 962 / 795 / 530 at 3K / 35K / 100K |
| `muse-glimmer-30b-q8-b70`, `-b65` | the same on one card alone, without the drafter (it does not fit beside a 128K context) | 18.7 (B70) / 16.9 (B65) tok/s, 128K |
| `muse-glimmer-30b-q8-b70-draft`, `-b65-draft` | the same on one card alone with its drafter | B70: tg 78 prose / 46 code / 42 at 8K, pp 446 / 897 (564 / 8K); B65: tg 63 / 55 / 36, pp 394 / 675; 64K + 16K; [notes](docs/ports/museglimmer.md) |
| `muse-glimmer-30b-q4`, `-q6` | **Muse Glimmer 30B** Q4_K_M / Q6_K on the B70 alone, with its drafter | 43 / 35 tok/s (25.4 / 20 without drafts) / ~1,400 tok/s, 128K |
| `inkling-2-mini-q4kxl` (also `-q8kxl`) | **Inkling-2-Mini** (Thinking Machines' looped 26B-A3.4B MoE, NVFP4 experts; reasoning effort, tools), one card, 256K | B70: tg 71 / pp 1,134 / 2,095 / 1,650 at 512 / 4K / 32K (B65: tg 63, pp 831 / 1,458 / 1,084); DSpark drafts at temperature 1.0: code tg 112, prose 72 (B70); `-q8kxl` tg 54 (96 code drafted); [notes](docs/ports/inkling2.md) |
| `ripple-65b-ad-q4km` | **Ripple-65B-Preview** AD-Q4_K_M (Ricursive's dense 65B, gated attention, value residual), both GPUs, 32K | tg 10.5 / 9.4 tok/s at 2K / 31K; pp 531 / 409 tok/s; [notes](docs/ports/ripple-65b.md) |
| `qwen-image-2.1-q8` | **Qwen-Image 2.1** text to image, edits | 1024x1024, 40 steps: 23.8 s (16.5 s int8) |
| `hunyuanimage-2.1-distilled-q8` | **HunyuanImage 2.1** text to image at 2K (quoted text spelled by its glyph encoder) | 2048x2048, 8 steps: 7.8 s; 1024x1024: 2.5 s |
| `moss-image-sft-q4kxl` (also `-q8`, `-q6kxl`, `-q5kxl`, `-q4km`, `-bf16`) | **MOSS-Image-SFT** text to image (sentences, tags or a JSON layout; quoted text spelled) | 1024x1024, 50 steps with CFG: 46.7 s; 512x512, 12 steps: 3.4 s |
| `z-image-turbo` (also `-int8`) | **Z-Image-Turbo** text to image in 8 steps (photographs; English and Chinese text) | 1024x1024: B70 4.5 s (int8 3.3 s), B65 6.8 s (4.8 s) |
| `p-h3-image` (also `-q8`, `-lora`) | **P-H3-Image** text to image at 8 MP and edits with up to 8 pictures (MiniMax H3's denoiser, 8 steps) | B65: 2912x2912 34 s, 2048x2048 15.6 s, 1024x1024 4.6 s |
| `minimax-h3-image` (also `-q5`, `-q8`, `-q3`, `-int8`) | **MiniMax-H3-Image** text to image and edits up to 16 MP in 6 steps (H3's denoiser) | B70, 6 steps: 2048x2048 11.0 s (int8 7.2 s), 4096x4096 52 s (int8 37.6 s) |
| `unlimited-ocr-q8`, `-q4` | **Unlimited-OCR** pictures and PDFs to Markdown (tables as HTML, boxes), its own page | a page: ~2-3 s to see, ~130 tok/s written |
| `unlimited-svg` (also `-q8`) | **Unlimited-SVG** any picture redrawn as structured, editable SVG (diagrams, charts, logos, photos), `image.svg` and `/v1/chat/completions` (an image_url part), its own page | B70: the picture seen 0.93 s; tg 252 / 222 / 183 / 141 tok/s at 1K / 5K / 10K / 20K written (`-q8` 287 / 249 / 201 / 152); B65 236 / 195 / 156 / 114; [notes](docs/ports/unlimited-svg.md) |
| `paddleocr-vl-1.6` | **PaddleOCR-VL** text, tables (HTML), formulas (LaTeX), charts, seals, spotting; the same OCR page | a page: ~1.2 s to see, ~200-250 tok/s written |
| `olmocr-2-7b-q8` | **olmOCR-2** whole pages to Markdown (tables HTML, equations LaTeX), turned pages righted; the same OCR page | a page: ~3 s to see, ~55 tok/s written |
| `unirig` | **UniRig** a skeleton and skin weights for any mesh (`model3d.rig`) | a 7.6K-vertex humanoid: 3.2 s |
| `skintokens` | **SkinTokens (TokenRig)** a skeleton and its skin weights as one token sequence (`model3d.rig`) | a 3.6K-vertex humanoid: 3.0 s |
| `rignet` | **RigNet** a skeleton and skin weights for a character mesh (`model3d.rig`); its own crate, **GPLv3** as RigNet's code | a 7.6K-vertex humanoid: 0.6 s |
| `animateanymesh` | **AnimateAnyMesh** a mesh set in motion by a sentence, as morph targets (`model3d.rig` with a prompt) | a 7.6K-vertex humanoid, 16 frames: 2.8 s |
| `unimate` | **UniMate** the skeleton of a rigged mesh set in motion by a sentence, as a glTF skeletal animation (`model3d.rig` with a prompt; weights CC BY-NC) | a 28-joint humanoid, 60 frames: 13 s |
| local conversion | [**CorridorKey 2.0**](docs/corridorkey/README.md) automatic SDR green / blue screen keying, 16-bit alpha and foreground | B70, FP32 128×128, 24.3 frames/s for both warm two-frame and six-frame jobs |
| `minimax-h3` | **MiniMax H3** video with sound | 896x672, 4.5 s: ~90 s |
| `minimax-h3-pi-2step` (also `-pi-4step`, `-pi-2step-vae`, `-pi-4step-vae`) | **pi-H3** MiniMax H3 in 2 or 4 steps, the frames from the denoiser (DWD, no VAE decode); text, first and last frame - no reference pictures | B70, 2 steps: 832x480 5 s 32 s, 1344x768 10 s 166 s (H3 at 15 steps: 114 s / 1091 s) |
| `minimax-h3-pi-4step-ref2va` (also `-pi-2step-ref2va`) | **EXPERIMENTAL** pi-H3 over the Ref2VA H3: fast drafts of reference shots - the subject holds, the camera, place pictures and carried guides drift | B65, reference shots: 2 steps 78-107 s, 4 steps 133-173 s (Ref2VA at 15 steps 442-588 s) |
| `hunyuanvideo-1.5-480p-t2v-distilled-q8` (also `-480p-t2v-q8`, `-480p-i2v-step-distilled-q8`) | **HunyuanVideo-1.5** silent 480p video from text, or from a picture (8 steps) | 848x480, 5 s, 50 steps: B70 11.3 min (12.8 s a step), B65 18.0 min; with 30 steps + step caching + int8 attention 3.1 / 4.9 min |
| `cosmos3-nano-int8` | **Cosmos3-Nano** NVIDIA's 16B omni world model: video **with its sound** (48 kHz stereo) from text, its own page; OpenMDW 1.1 | 832x480, 5 s, 35 steps, guidance 6: B70 alone 3.1 min (4.76 s a step), B65 4.7 min; image and video to video too; [notes](docs/ports/cosmos3-nano.md) |
| `movieroll-distilled-t2v-q8` (also `-i2v-q8`, `movieroll-base-t2v-q8`) | **MovieRoll** silent films at 480p by rolling diffusion (a minute from a prompt; video.roll: as long as its events go) - events, steered while it runs (video.roll), watchable as it is made (HLS) | 864x480, 60 s, 4 events: B70 15.7 min, B65 23.6 min (10 s: 2.6 / 3.9 min) |
| `minimax-music3-int8` | **MiniMax Music 3** songs | a minute of song: 89 s |
| `yue2-3b-q8` | **YuE2-3B** songs with vocals, English and Mandarin; non-commercial (CC BY-NC 4.0) | 142 s of song: 39 s (B70), 54 s (B65) |
| `qwen3-tts-custom` | **Qwen3-TTS** speech | a minute of speech: 10.7 s (8.2 s int8); a sentence: 0.64 s |
| `libra-tts` | **Libra-TTS** 0.3B speech: 8 voices, 16 languages, 12 styles | B70: a sentence (3 s) in 0.6 s, 2 minutes of text in 22 s (5.6x real time); [notes](docs/ports/libra-tts.md) |
| `ming3-tts` | **Ming-3.0-tts** 0.5B speech at 44.1 kHz in 7 languages: clones a voice from a recording, designs one from a description, 36 voices | B70: 4.0x real time (tg 50 frames/s), B65 3.1x; clone likeness 0.95; [notes](docs/ports/ming3-tts.md) |
| `sophon-realtime-32b-flash` | **Sophon-Realtime** live voice conversation (`/v1/realtime`, OpenAI Realtime events; the audio page's Conversation): a 32B brain that hears you and a voice that laughs; barge-in, tools, cloned voices | B70 brain (q4) + B65 voice: tg ~21 tok/s, a turn check 0.46 s, first audio ~1.5 s after your last word (0.8-0.95 s after it decides to answer) |
| `haru-4b` | **Haru-4B** full-duplex voice conversation in lockstep (`/v1/realtime` with the lockstep extension; the audio page's Conversation): it listens while it speaks, a frame in and a frame out every 133 ms - back-channels and being cut in on are its own; a character card, a cloned saved voice | a 133 ms frame in 25 ms on the B65 (5.3x real time), 23.4 ms on the B70 (5.7x); 10.9 GiB on one card with an hour's context |

The earlier VQ GGUF of V4.1 (1.6-bit experts, tg ~23 tok/s) repeated itself past ~2K tokens and was dropped for Unsloth's: [docs/ports/deepseek41-unsloth.md](docs/ports/deepseek41-unsloth.md).

## What it is

A Rust runtime for language, image, video, audio and 3D models on Intel Arc GPUs, with SYCL kernels. Each kind of model
has a contract its server and command line drive, and each model architecture its own engine behind it, tuned end to end -
a library another program can use without the server. New models are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) walks
through a port, from each kind's template engine. What each engine is, how it was checked and what it measures:
[docs/engines.md](docs/engines.md). A skill for porting to SYCL on Arc - the safety rules, migration traps, parity method,
profiling and what made things fast: [skills/sycl-porting/SKILL.md](skills/sycl-porting/SKILL.md).

## Highlights

- **Two cards:** the layers split over the GPUs, the experts in an exclusive VRAM / pinned-RAM / NVMe store.
- **Speculative decoding that is exact:** verify passes are bit-identical to one-token decode (`nextsycl spec-check`).
- **Kernels tuned per model, in silos** (`kernels/<kind>/<arch>/silo/`), the shared ones left as they were.
- **Long context** to 256K (1M on DeepSeek V4), a prompt cache that survives restarts, several requests at once.
- **An OpenAI-compatible server** with streaming, tool calls, logprobs and the energy of every request.

All of it, with the commands and the numbers: [docs/llm-server.md](docs/llm-server.md).

## Silos and variants: how tuning stays out of each other's way

Every kernel an engine runs comes from one of three layers. Each GPU picks an op from the most specific layer that has
it when the engine loads: **variant → silo → shared kernel**.

| | shared kernel | silo | variant |
|---|---|---|---|
| **Scope** | every engine of a kind | one model architecture | one model on one class of hardware |
| **Where** | `kernels/<kind>/*.cpp`, `kernels/ns`, `kernels/strata` | `kernels/<kind>/<arch>/silo/` | `kernels/<kind>/<arch>/silo/variants/<name>/` + `variant.yml` |
| **Builds to** | the kind's library | `dist/silo/libnextsycl-<arch>.so` | `dist/silo/libnextsycl-<arch>@<name>.so` |
| **Holds** | the plain, correct op | the model's ops tuned for its shapes | only the ops that differ from the silo (a delta) |
| **Settings** | - | - | optional `settings:` in `variant.yml`: engine options (the names `--opt-NAME` takes) as the engine's defaults on its cards - a path the engine already has (an option with enumerated values), never a memory size |
| **Chosen by** | always there (the fallback) | the engine's arch | its `match` against what the GPU reports: `vram_mb_min/max`, `units_min/max`, `mhz_min/max`, `sub_group`; a `name` substring as a last resort. Two variants of one silo never both match a card |
| **Override** | `NS_SILO=0` (silo off) | `NS_SILO=0` | `NS_SILO_VARIANT=<name>\|none`, or a model card's `silo.variant` |
| **Who may change it** | a bug fix or new type, with every engine that calls it re-checked | that model's porter | whoever tunes that hardware |
| **Must prove** | every caller's check and bench | the same output as the shared kernel; before and after numbers | the same output as the silo (`NS_SILO_VARIANT=none` against it); before and after numbers on its hardware; a gate baseline recorded on a card it matches, and the gate's table from that card |

**What it protects against**
- **Pull requests fighting.** Someone tuning for a 16 GB card, or a card with fewer units, adds a variant. The default
  silo that the 32 GB B70 / B65 run doesn't change, so two tunings for different hardware never edit the same file.
- **One model's speed-up slowing another.** Tuning goes in that model's silo, never in a shared kernel, so another
  engine's speed and output can't move.
- **Silent output changes.** Each layer must give the same output as the layer below it, and the merge gate
  (`tooling/gate.sh`) compares logits and greedy tokens exactly. pp and tg must be within 3% on each card a change
  touches.
- **Hard-coded memory.** A variant never changes a memory plan. Memory is planned from what the device reports
  (`Gpu::free_or_guess`), so a smaller card gets a smaller plan without a fork. A variant's `settings` may not set an
  option that sizes memory (`TOKENS`, `GIB`, `MIB`, `BYTES`).
- **Forking an engine for one card.** A card that wants another host-side path - a chunking, a fusion, an expert
  placement - gets it as an engine option with enumerated values (`value: "spread|pack"`), and its variant picks one
  in `settings`. A new path is an engine change under the gate; the variant only chooses. Precedence, highest first:
  a request's options, `--opt` / the environment, the model card's settings, the variant's, the engine's default.
- **Two tunings claiming one card.** The architecture test fails when two variants of one silo can match the same
  card (their numeric ranges meet; a sub-group size or a name never separates them). The fix is a tighter `match`.
  At run time the first by name is taken, with a warning.
- **Hardware we don't own.** The gate runs on a contributor's own box (`NS_GATE_HOST=local`), and its baselines are
  per card (`arc-pro-b65-160u-32g`: the name, units and memory the card reports). A variant's pull request records
  its card's baseline (`NS_GATE_RECORD=1`), commits it, and pastes the gate's table from that card; the
  architecture test fails on a variant with no baseline on a card it matches.
- **Mixed boxes.** The layer is chosen per GPU (`nextsycl_core::silo_for(arch, gpu)`). A B70 beside a 16 GB card each
  get their own ops. An engine that binds once per process takes a variant only when every GPU matches it, and a
  variant's settings (process-wide) apply only when every GPU the engine loads on matches it.
  `nextsycl silo [ARCH]` shows what each GPU takes and the settings that come with it.

The rules are enforced by tests in `cli/nextsycl/tests/architecture.rs` and by the gate, not only by review
(CONTRIBUTING.md rule 6). The example variant is `kernels/llm/qwen35/silo/variants/b65/`.

## Quick start

New to it, on an Arc Pro B70? [B70_Startup_guide.md](B70_Startup_guide.md) goes from a fresh clone to chat,
pictures, speech, songs and video, with what each step takes.

```sh
./build.sh                          # the kernel libraries and the program, in a container with oneAPI (podman)
echo "NS_MODELS=$HOME/models" > nextsycl.conf
dist/nextsycl models add glm ~/models/GLM-5.3-Flash-IQ2.gguf --gpu all   # register a model (or models pull <id> from the catalog)
dist/nextsycl llm start glm         # load it; the OpenAI API on 127.0.0.1:8085
dist/nextsycl llm status            # live: the GPUs, the request running, the prompt cache
dist/nextsycl llm inspect 4         # one request as JSON (settings, timings, previews; NS_KEEP_REQUESTS are kept)
dist/nextsycl llm chat "Hello"
dist/nextsycl llm stop
```

`dist/nextsycl help` lists every command and setting. What `llm status`, `ps` and `inspect` print: [docs/llm-server.md](docs/llm-server.md).

## Documentation

| Topic | Page |
|---|---|
| Every supported model: id, engine, size, status (what `models search` lists) | [docs/models.md](docs/models.md) |
| The registry, `models pull / add / move`, drives, engine options (`--opt-NAME`) | [docs/registry.md](docs/registry.md) |
| The language-model server: features, status / ps / inspect, the OpenAI API | [docs/llm-server.md](docs/llm-server.md) |
| The front door (:8000), its API, maintenance mode, the switcher, gpustat | [docs/host-services.md](docs/host-services.md) |
| More language-model engines: Qwen3.8-27B, Nemotron 3.5 Super | [docs/llm-engines.md](docs/llm-engines.md) |
| Images: Qwen-Image 2.1, HunyuanImage 2.1, the image server and its page | [docs/images.md](docs/images.md) |
| Video: MiniMax H3 as `nextsycl video`; making films | [docs/video.md](docs/video.md), [docs/video/h3.md](docs/video/h3.md) |
| Audio: songs (Music 3) and speech (Qwen3-TTS, Libra-TTS, Breeze, VibeVoice, S2 Pro, OmniVoice, Voxtral, VoxCPM2, ZONOS3-Mini, FireRedTTS3, AuK, Gepard, dots.tts), voice isolation (Voice Isolator) | [docs/audio.md](docs/audio.md) |
| 3D: meshes from pictures, rigging and animation | [docs/3d.md](docs/3d.md) |
| Speed: every model at each context length, benchy | [docs/speed.md](docs/speed.md), [docs/benchy/](docs/benchy/) |
| Context ladders: pp and tg by prompt length, with the machine and silo each ran on | [docs/ladders/](docs/ladders/) |
| Speed tricks: what each silo does, what was tried, what is open | [docs/tricks.md](docs/tricks.md) |
| Long context: memory a token, scaling, what 256K takes | [docs/256k-context.md](docs/256k-context.md) |
| How the code is laid out; every environment variable | [docs/architecture.md](docs/architecture.md), [docs/environment.md](docs/environment.md) |
| Porting a model; the rules | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Checking an engine; LogProbChain; lessons learned | [docs/checking.md](docs/checking.md), [docs/logprobchain.md](docs/logprobchain.md), [docs/lessons.md](docs/lessons.md) |
| Per-model port notes (DeepSeek V4.1, HunyuanImage, TRELLIS.2, ...); GLM-5.3's math | [docs/ports/](docs/ports/), [docs/glm5next.md](docs/glm5next.md) |
| Model cards | [model-cards/README.md](model-cards/README.md) |
| Where it is going, what is next | `PLAN.md`, `TODO.md`, `NOTES.md` |

## Standing on

- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp):** the GGUF format, the quantization formats and their
  dot products, the reference every layer is checked against (`reference/llama-dump`).
- **[Strata](https://github.com/Niko1221/Strata):** the SYCL kernels in `kernels/strata` (MIT; see
  `kernels/strata/PROVENANCE.md`) - its Intel Arc port is this project author's own (Strata PR #423, merged in
  0.1.39) - and the ideas behind the expert store and the host mirror.
- **[ds4](https://github.com/antirez/ds4)** by antirez: how GLM-5.3's MTP block runs, and the file this runtime
  serves first.
- **Zhipu AI's GLM-5.3**, and the people who quantized it: the uncensored GSQ-RCO and IQ2 files.
- **Intel's oneAPI:** SYCL, oneMKL, and SYCLomatic, which migrated the kernels from CUDA.

## Releases

The version is `yy.mmdd.###`: the commit's date (UTC), then its number among that day's commits, from git
(`./version.sh`; `nextsycl version` prints the one built in). Every push to `main` is built and tested by
`.github/workflows/build.yml` and published as a release `v<version>` with `nextsycl-<version>-linux-x86_64.tar.gz`
(the program, the kernel libraries `libnextsycl-<kind>.so`, `ns.h`, the docs). Other branches and pull requests keep the tarball as a workflow
artifact.

NextSYCL is MIT licensed. The **CorridorKey 2.0** port has its own
[Corridor Key Licence 2.0 and third-party notices](docs/corridorkey/README.md).

[Buy me a cup of tokens](https://buymeacoffee.com/maxfridbe)
