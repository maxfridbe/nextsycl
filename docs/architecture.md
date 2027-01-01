# Architecture

nextsycl runs language, image, video, audio and 3D models on Intel Arc GPUs. Each **kind** of model has a contract - a Rust
trait its server and command line drive - and each model **architecture** has its own engine behind it: a complete
runtime for that model on these GPUs, with its own kernels. There is no generic forward pass parameterised by a config:
the speed here comes from decisions that only make sense for one model (GLM-5.3's KDA scan sized per card, its MLA
indexer's ring, its expert store; Qwen3.8-Flash-Next's verify window and drafter graphs), and every new model gets
the same freedom. The engines are libraries: another program can load one without the server or the CLI.

All GPU work is SYCL (oneAPI, Level Zero). That is the one hard rule: no other GPU runtime anywhere (CONTRIBUTING.md).

## The layout

```
crates/                    THE FOUNDATION - every kind uses it, it knows no kind
  sys        nextsycl-sys        the kernel libraries' shared C ABI (kernels/ns/ns.h), opened at run time
  core       nextsycl-core       GPUs (one SYCL context each), device / host buffers, arenas, copies; which kind's
                                 kernel library this process uses (use_kind)
  gguf       nextsycl-gguf       the GGUF and safetensors file formats
  tok        nextsycl-tok        tokenizers and chat templates
  diffusion  nextsycl-diffusion  what every diffusion engine shares: samplers and schedules by name, the sigma
                                 schedules, LoRA references, pictures (PNG); the diffusion kernels' bindings (Nsd)
  qwen3vl    nextsycl-qwen3vl    the Qwen3-VL text tower (int8 ConvRot): a text encoder image and video engines share
  mesh       nextsycl-mesh       meshes (PBR textures, skins, morph animation), GLB and OBJ, and the CPU tools: weld,
                                 decimate (quadric), remesh (isotropic), re-UV (charts, packing, baking), closest points,
                                 orient (consistent outward winding)
  remover    nextsycl-remover    the background remover the 3D engines share: BiRefNet (Swin-L) on the shared vision
                                 kernels (kernels/diffusion/vision.cpp), and the object picture an image-to-3D model wants
  codec12hz  nextsycl-codec12hz  the Qwen3-TTS 12 Hz speech codec the speech engines share (Qwen3-TTS, Breeze TTS 2):
                                 its decoder (codes to 24 kHz) and encoder (a recording to codes), the resampler; on the
                                 audio library's codec kernels (q3t.h, mm3.h's convolutions) and the diffusion kernels
  speakerenc nextsycl-speakerenc the speaker encoders the speech engines share, on the card or the host: CAM++ on Kaldi's
                                 fbank (FireRedTTS3, Ming-3.0-tts, dots.tts) and ECAPA-TDNN on a 24 kHz mel (Qwen3-TTS, Libra's
                                 x-vector path, Sophon); each engine builds a plan (plain weights) from its own format
                                 (PyTorch state dict, ONNX, safetensors); the card path runs the audio library's
                                 `ns_audio_spk_*` kernels (`kernels/audio/speakerenc/spk.{h,cpp}`: float32 convolutions
                                 with the batch norms folded in, zero or reflect padding, CAM++'s context pooling,
                                 ECAPA's squeeze-excitation and attentive statistics): a shared kernel source of its
                                 own, not any engine's silo (ZONOS3's speaker network is on the card in its own engine)

llm/                       LANGUAGE MODELS
  contract   nextsycl-llm        the contract: Engine, Session / Decoder / Checkpoint, Sampler, EngineKind; host sampling
  glm5next   nextsycl-llm-glm5next   GLM-5.3-Flash
  qwen4exp   nextsycl-llm-qwen4exp   the Qwen3.8-Flash-Next family (IQ2_XS, Coder IQ1_M, Swift 1.5)
  qwen35     nextsycl-llm-qwen35     dense Qwen3.5 / Qwen3.8 (Qwen3.8-27B): gated DeltaNet + gated full attention
  ling3      nextsycl-llm-ling3      Ling-3.1-flash (bailingmoe3): Kimi Delta Attention + gated MLA, 512 experts streamed
  mistrallarge4 nextsycl-llm-mistrallarge4 Mistral-Large-4 (mistral-large4): MLA + NoPE layers + DSA indexer, 128 experts streamed (not run yet)
  example    nextsycl-llm-example    a template: the contract filled with documented stubs

image/                     IMAGES
  contract   nextsycl-image      the contract: ImageEngine, ImageRequest (+ Edit), Step, ImageKind; OcrRequest /
                                 OcrOutput for an engine that reads pictures (reads, ocr)
  qwenimage21 nextsycl-image-qwenimage21  Qwen-Image 2.1: DiT, VAE, pipeline, stage checks
  hunyuanimage21 nextsycl-image-hunyuanimage21  HunyuanImage 2.1: the 17B DiT (base or MeanFlow-distilled), Qwen2.5-VL and
                                 byT5 text encoders, the 32x VAE, APG guidance, stage checks
  unlimitedocr nextsycl-image-unlimitedocr  Unlimited-OCR: pages to Markdown (SAM-B + CLIP-L, a DeepSeek-V2 MoE decoder); Unlimited-SVG: pictures to SVG
  flashvsr   nextsycl-image-flashvsr  FlashVSR v1.1: streaming one-step video super-resolution (Wan 2.1 1.3B, block-sparse
                                 attention over a KV ring, the LQ projection, the tiny conditional decoder), stage checks
  zimage     nextsycl-image-zimage  Z-Image-Turbo: the 6B single-stream DiT (Ming-Image's transformer) on Qwen3-4B's
                                 states, Flux.1's VAE, 8 steps without guidance; a silo of fused passes, stage checks
  depthanything nextsycl-image-depthanything  Depth Anything V2 Small: relative depth (DINOv2-S/14 + DPT), float32 -
                                 video.control's depth control videos
  example    nextsycl-image-example  a template

video/                     VIDEO
  contract   nextsycl-video      the contract: VideoEngine (generate; jobs / run_job), VideoRequest (+ Keyframe),
                                 Progress, Clip, VideoKind
  h3         nextsycl-video-h3   MiniMax H3: H3's engine, jobs and mp4 writer
                                 (MPEG-Diffusion's two-track sampler with H3_MPEG=1: crates/h3/src/mpeg.rs, its silo
                                 kernels/video/h3/silo - docs/ports/mpeg-diffusion.md)
  example    nextsycl-video-example  a template

audio/                     AUDIO
  contract   nextsycl-audio      the contract: AudioEngine, AudioRequest (description, lyrics, length), Step, Audio
                                 (a waveform; WAV with an INFO chunk), AudioKind
  minimaxmusic3 nextsycl-audio-minimaxmusic3  MiniMax Music 3: the language model and depth decoder, the flow
                                 transformer and its windows, the decoder, stage checks
  qwen3tts   nextsycl-audio-qwen3tts  Qwen3-TTS: the prompt per voice kind, the talker and code predictor, the speaker
                                 encoder (nextsycl-speakerenc: ECAPA on the card), stage checks; the 12 Hz codec from nextsycl-codec12hz
  voxcpm2    nextsycl-audio-voxcpm2  VoxCPM2: MiniCPM4 language models, the local encoder and flow-matching DiT,
                                 AudioVAE V2, a .pth reader, stage checks
  ming3      nextsycl-audio-ming3  Ming-3.0-tts: Qwen2 LM, flow-matching DiT head and aggregator, AudioVAE (window-64 Qwen2
                                 + ISTFT), CAM++ speaker model (own ONNX reader; the network is nextsycl-speakerenc's, on the card), stage checks
  breezetts2 nextsycl-audio-breezetts2  Breeze TTS 2: the T5Gemma2 text encoder, the Qwen3 backbone and depth decoder
                                 from CrispASR's GGUF, the prompts of its four templates, guidance, stage checks; the 12 Hz
                                 codec from nextsycl-codec12hz
  vibevoice  nextsycl-audio-vibevoice  VibeVoice-1.5B: the Qwen2.5-1.5B language model, the diffusion head and its
                                 DPM-Solver++, the σ-VAE acoustic encoder / decoder and semantic encoder (streaming), the
                                 script's prompt of up to four voices, stage checks
  s2pro      nextsycl-audio-s2pro  Fish Audio S2 Pro: the Dual-AR's slow (Qwen3, 36 layers) and fast (4 layers) models
                                 from s2.cpp's GGUF, fish-speech's conversation prompt and speaker turns, Fish's RVQ codec
                                 (decoder, encoder, quantizers), stage checks
  omnivoice  nextsycl-audio-omnivoice  OmniVoice: masked diffusion over the Higgs Audio v2 codec's 8 codebooks by a
                                 bidirectional Qwen3-0.6B from omnivoice.cpp's GGUFs, the codec's decoder and encoder
                                 (HuBERT, semantic and DAC encoders, the quantizer), upstream's prompt, length estimate,
                                 voice-design attributes and post-processing, stage checks
  voxtraltts nextsycl-audio-voxtraltts  Voxtral 4B TTS: the Ministral backbone, the flow-matching acoustic transformer,
                                 the Voxtral codec decoder from CrispASR's GGUF, the preset voices' prompt, stage checks
  sophon     nextsycl-audio-sophon  Sophon-Realtime: the full-duplex conversation (Conversation: VAD, turn question,
                                 replies, barge-in, tools), the ear (Qwen3-ASR encoder + projector), the 32B brain (q4 /
                                 q8 made on the card from FP8), the talker fed as the reply is written, stage checks
  haru       nextsycl-audio-haru  Haru-4B: full-duplex in lockstep (Conversation: a frame in, a frame out), Qwen3.5-4B's
                                 Gated DeltaNet + attention layers over the three summed streams, the MeanFlow head, the
                                 streaming VibeVoice codec (the vibevoice engine's code on its kernels), the character
                                 card, stage checks
  zonos3     nextsycl-audio-zonos3  ZONOS3-Mini (Zyphra): the gated-DeltaNet / attention backbone with Full AttnRes and a
                                 Q4_0 latent MoE, the ZAC MR-iSTFT decoders, the MECT-B2 speaker encoder, raw-reference
                                 cloning (the reference encoder + W2V-BERT teacher), steering, markup, LACI, short texts,
                                 streaming, speech editing (FuseAlign, the edit LoRA), stage checks
  voiceisolator nextsycl-audio-voiceisolator  Inworld's Voice Isolator: a recording's voice and background at 48 kHz
                                 (band-split dual-path network: time attention + band attention, bidirectional Mamba),
                                 offline chunks or the realtime model's stream rendered lane by lane, stage checks
  gepard     nextsycl-audio-gepard  Gepard 1.1: the Qwen3.5 backbone (gated attention of head 256) drawing a NanoCodec
                                 frame (32 FSQ heads) a step, the Q-Former voice compressor, the NanoCodec decoder and
                                 encoder from the .nemo, preset voices, a silo (the step as one recorded graph), stage checks
  seedvc     nextsycl-audio-seedvc  Seed-VC singing voice conversion (GPL-3.0): Whisper-small content, RMVPE pitch, the
                                 F0-conditioned DiT (U-ViT skips, RMSNorm from the time embedding), BigVGAN 44.1 kHz,
                                 CAM++ style, chunked long sources, stage checks
  example    nextsycl-audio-example  a template

model3d/                   3D
  contract   nextsycl-model3d    the contract: Model3dEngine (generate: pictures to a mesh; rig: a skeleton and skin
                                 weights, or motion from words), MeshRequest / RigRequest, Abilities, Step, Model3dKind
  hunyuan3d  nextsycl-model3d-hunyuan3d  Hunyuan3D 2.1 (shape + PBR paint) and 2mini-turbo: DINOv2, the Flux-style and
                                 the plain MoE DiTs, the ShapeVAE decoder (coarse to fine), the paint model's 2.5D
                                 UNet, SD VAE, UniPC, views, bake; stage checks
  animateanymesh nextsycl-model3d-animateanymesh  AnimateAnyMesh: a mesh set in motion by a sentence (CLIP-L, DyMeshVAE,
                                 a rectified-flow MMDiT), morph targets; stage checks
  unimate    nextsycl-model3d-unimate  UniMate: a rigged mesh's skeleton animated by a sentence (flan-T5, a graph
                                 flow transformer, adaptive dopri5), skeletal glTF animation; stage checks
  unirig     nextsycl-model3d-unirig   UniRig: a skeleton (Michelangelo encoder, OPT decoder) and skin weights (PTv3)
  skintokens nextsycl-model3d-skintokens SkinTokens / TokenRig: a skeleton and skin weights as one token sequence (Qwen3-shaped decoder, FSQ-CVAE)
  rignet     nextsycl-model3d-rignet   RigNet (GPLv3, its own crate): a skeleton and skin weights from graph networks
  trellis2   nextsycl-model3d-trellis2  TRELLIS.2 and Pixal3D (arch pixal3d): DINOv3, the flow DiTs, the sparse
                                 decoders, the dual-grid mesh, the PBR bake, stage checks
  direct3d   nextsycl-model3d-direct3d Direct3D-V3 1.0 and 1.1, VecShape and optional albedo
  hi3d       nextsycl-model3d-hi3d     Hi3D v1.0: a coarse mesh refined like its picture (DINOv2 + CLIP, the sparse
                                 flow transformers, the self-pruning decoder, FlexiCubes), stage checks
  example    nextsycl-model3d-example  a template

glue/                      WHAT MAKES ENGINES A PRODUCT (libraries too)
  models     nextsycl-models     the registry of what a machine serves, settings, the catalog of supported models
  serve      nextsycl-serve      the servers: OpenAI-compatible APIs over a kind's contract (llm, image, audio), the prompt
                                 cache, telemetry; video: the daemon (queue, a worker process a GPU) and the studio;
                                 describe: image.describe - a picture to its prompt through a chat model that reads
                                 pictures (no engine of its own: docs/api/image-describe.md)

cli/
  nextsycl   nextsycl            the program: argument parsing and output; lists the engines it has, by kind

kernels/                   SYCL ONLY - one library a kind (dist/libnextsycl-<kind>.so)
  ns/                     the shared part, linked into every kind's library: GPUs, memory, queues, copies, tickets
  strata/                 the imported Strata kernels (MIT, the user's B70 port): qwen4exp's alone, in its own library (libnextsycl-llm-qwen4exp.so)
  llm/common/             the llm engines' shared decode kernels (Q8_1 activations, products, expansions to half, grouped experts)
  diffusion/              the shared diffusion kernels (H3's, on oneDNN), linked into the image, video and audio libraries;
                          diffusion/flash: flash attention (ARK on sycl-tla) as libnextsycl-flash.so, loaded on use
  llm/<arch>/  image/<arch>/  video/<arch>/  audio/<arch>/  model3d/<arch>/   an engine's own kernels and its header
                          (ns_<kind>_<arch>_* symbols)
  <kind>/<arch>/silo/     the engine's silo: kernels tuned for that model alone, replacing shared ones for what they
                          cover - their own library, dist/silo/libnextsycl-<arch>.so, opened by the engine at load
  <kind>/<arch>/silo/variants/<name>/   a variant of the silo: its ops tuned for other cards (variant.yml says which),
                          only the ops that differ - dist/silo/libnextsycl-<arch>@<name>.so and its manifest beside it
```

### The rules (checked by `cli/nextsycl/tests/architecture.rs` on every `cargo test`)

- **Every model's runs are recorded** (CONTRIBUTING rule 9): every kind's completion path hands its run to the
  recorder (below, Run statistics); one statistics.db, the last 100 a model, no identifiable data.
- **Dependencies point down.** foundation <- a kind's contract <- that kind's engines; glue <- contracts (never
  an engine); the program <- everything. An engine never depends on another kind, the glue or the program; two
  kinds never depend on each other - what both need moves down into the foundation (as `nextsycl-diffusion`).
- **One GPU runtime: SYCL.** No crate that brings another (Vulkan, CUDA, OpenCL, Metal, wgpu, candle, PyTorch,
  ONNX Runtime...) in Cargo.lock; no other runtime's headers in the project's kernels; the kernel libraries link
  against no other runtime (`./build.sh test`). oneAPI's own libraries (oneMKL, oneDNN) run on the same SYCL queue
  and are fine.
- **One library a kind.** A process of one kind (`nextsycl_core::use_kind`, default llm) opens only that kind's
  kernel library: an llm server never loads image or video code. An engine binds its own symbols by name
  (`nextsycl_sys::Api::symbol`, in its `ffi.rs`); the shared tables hold only `ns.h`.
- **Tuning lives in silos** (CONTRIBUTING.md rule 6). The shared kernels (`kernels/ns`, `kernels/strata`,
  `kernels/diffusion`, an engine's kernels another engine calls) stay as the engines on them were tuned; a model's
  faster version of one goes in its silo, `kernels/<kind>/<arch>/silo/`, built as `dist/silo/libnextsycl-<arch>.so`
  (no shared part inside: its undefined symbols resolve against the kind's library, opened first). The engine opens
  it at load (`nextsycl_core::silo(ARCH)`, once a process; `NS_SILO=0` or `NS_SILO_DIR` to change where), binds its
  symbols by name, asks each op's `_supported` per call and falls back to the shared kernel otherwise - with no
  silo file it runs on the shared kernels alone, just slower. Its load log says which.
- **Tuning for other cards lives in a silo's variants** (rule 6). A silo is per model, not per card: a model tuned for
  a 16 GB card, or a card of fewer units, goes in `kernels/<kind>/<arch>/silo/variants/<name>/` - a manifest
  (`variant.yml`: a one-line `description`, who `measured` it on what, and a `match` rule on what the device reports:
  `vram_mb_min` / `_max`, `units_min` / `_max`, `mhz_min` / `_max`, `sub_group`, and a `name` substring as the last
  resort) and only the ops that differ, with the silo's C names and its header (a delta, not a fork: the architecture
  test refuses an op the default silo does not have; its kernels in a namespace of its own, so two kernels of one name
  never share a process). `kernels/build.sh` links it as `dist/silo/libnextsycl-<arch>@<name>.so` (-Bsymbolic) and
  copies its manifest beside it; the binary embeds no silo, so variants travel as silos do, files in `dist/silo/`
  (or `NS_SILO_DIR`). Resolution is per op and per GPU, once at load: `nextsycl_core::silo_for(ARCH, gpu)` is the
  default silo with the variant that GPU matches over it (`Silo::symbol`: the variant's op when it has one, else the
  default's; a variant op that covers less than the default's hands the rest to it, `kernels/ns/ns_variant.hpp`),
  and an engine binds each GPU's ops when it opens the GPU (qwen35: `Dev::silo`). `nextsycl_core::silo(ARCH)` - an
  engine that binds once a process - takes a variant only when every GPU of the process matches it, so a mixed box
  (the B70 beside the B65) runs such an engine on the default silo. `NS_SILO_VARIANT=<name>|none` (a model card's
  `silo.variant`) forces one or none. A variant gives the same outputs as its silo (`NS_SILO_VARIANT=none` against
  it: the silo's own check), comes with its before / after numbers on its cards, and never changes a memory plan:
  memory is planned from what the device reports (`gpu.memory()`, `gpu_units`), not from a card's name.
- **A variant's settings are its engine's defaults on its cards.** `variant.yml`'s optional `settings:` (option name
  -> value: the engine's declared `EngineOption`s) is read with the manifest; when the engine loads, the program asks
  `nextsycl_core::variant_settings(archs, gpus, options)` - the variant every GPU the engine loads on matches (the
  same rule as `silo(ARCH)`; a load that does not know its GPUs: every GPU of the process), its settings checked
  against the engine's options (an unknown name, a value the option's shape refuses, a per-request option or one that
  sizes memory: the load fails, and so does the architecture test) - and sets each variable the environment (a model
  card's settings, `--opt`, the user's own) does not already have (`apply_variant_settings`; an image, audio or 3D
  load's settings map: `variant_settings_into`; video after the GPU opens, so not the NSD_ / H3_ variables its kernels
  read as it does). Precedence, highest first: a request's options > `--opt` / the environment > the model card's
  settings > the variant's > the engine's default. The load's log and `nextsycl silo` show what applied. An engine's
  alternative host-side paths are options with enumerated values (`a|b|c`, `options::accepts`), so a variant chooses
  a path the engine has without code of its own. Two variants of one silo whose `match` ranges meet on every number
  are refused by the architecture test (`variant::Match::overlaps`); at run time `variant::ambiguity` warns and the
  first by name is taken. Every variant has a gate baseline on a card it matches (`tooling/gate-baselines.json`,
  per card id with the card's `device`).

## The kinds' contracts

**llm** (`nextsycl-llm`) - what the server needs from a language model, and nothing about how it is computed:

- **Sessions:** `session(max_ctx)`, `reset_session`, `copy_session`, `save` / `restore` / `read_checkpoint` - a
  conversation's whole state, opaque (`Session`, `Checkpoint` box the engine's own types; only it reads them).
- **Reading:** `feed`, `feed_until` (stops between chunks for a newcomer), `forward`, `forward_rows`.
- **Decoding:** `decoder` / `decoder_after`, `step` (one or more committed tokens: drafts are the engine's affair),
  `rollback`, `forward_batch` (a row a conversation), drawing through a `Sampler` (`dist` + `uniform` let an engine
  do speculative sampling; `device` lets it draw on the GPU; a plain closure is a sampler too).
- **Reporting:** `gpu_info`, `expert_stats` (MoE engines), `report`, `cache_fingerprint` (what a disk checkpoint
  must match), `save_profile` (what the next load should know).
- **Optional:** `capture_attention` / `take_attention` (LogProbChain), `hold_arena`.
- A file is served by the engine whose `EngineKind::archs` holds its `general.architecture` (`kind_for`).

Every llm engine is held to the same checks: `spec-check` (verify passes equal one-token decode), `batch-check`
(a batch's rows equal each conversation alone), `check` against a reference dump, `bench`, `bench --needle`.

**image** (`nextsycl-image`) - `generate(request, progress) -> pictures`: the prompt, size, steps, guidance, seed,
count, sampler / schedule / shift, per-request LoRAs (`side_loras`: run beside the loaded weights for that request - Qwen-Image 2.1 - else the server reloads with them merged), an optional `Edit` (the picture, reference pictures, a mask,
a strength), RGBA; `defaults()` for what a request leaves out; `Step` progress. A model is several files by role
(`ModelFiles`: transformer, text encoder, VAE...); `ImageKind::roles` says which, `archs` which registry entries.

**video** (`nextsycl-video`) - `generate(request, progress, cancel) -> Clip`: the clip's prompt and settings,
keyframes, an audio reference, the output path; progress by stage; `cancel` stops it at a step boundary;
`unload` gives the GPUs back. The queue, the studio and the tools built on clips sit above the contract.

**audio** (`nextsycl-audio`) - `generate(request, progress) -> Audio`: the description, the lyrics, a length limit,
steps, guidance, seed; `defaults()` (with the longest it makes and its sample rate); progress by the engine's phases,
and an error from `progress` cancels. Files by role, a sharded file as `<role>-1`, `<role>-2` ... (`shards`).

**model3d** (`nextsycl-model3d`) - `generate(request, progress) -> Mesh` (one or several pictures of an object, each
with the side it shows; texture or not; seed, steps, guidance, resolution, a triangle budget) and `rig(request,
progress) -> Mesh` (a mesh in; a skeleton and skin weights, or with a prompt a morph animation); `abilities()` says
which it does, how many views it takes and whether it paints; `defaults()`. Meshes are `nextsycl_mesh::Mesh`, written
as GLB. The server (`nextsycl model3d serve`) answers `/v1/model3d/generate` and `/rig`; the front door runs them as
jobs (`model3d.generate`, `model3d.rig`, as image.generate's) and the CPU tools itself (`model3d.tool`).

## Adding a model

CONTRIBUTING.md walks through a port step by step; each kind's template (`<kind>/example` and
`kernels/<kind>/example`) is the starting point.

## The llm engines

- **glm5next** - GLM-5.3-Flash: KDA + MLA with a DSA indexer, 288 experts (VRAM / pinned host store), MTP.
- **qwen4exp** - Qwen3.8-Flash-Next (Strata's family: the IQ2_XS general model; the Coder IQ1_M and Swift 1.5 files
  are the same architecture): Gated DeltaNet + QSA, hyper-connections, the hashed PLE, 512 experts, all in VRAM over
  the cards. Its glue (`kernels/llm/qwen4exp/qwen.cpp`) is the Strata port's verify window, a stage per GPU; its
  Rust side the memory plan, the PLE rows, sessions and checkpoints. It binds its own ABI from the library by name
  (`nextsycl_sys::Api::symbol`): an engine's symbols are not in the shared tables. Its settings: `NS_QW_MTP` (Strata's MTP
  runtime directory), `NS_QW_EXPERT_PROFILE` (its expert profile: which experts stay in VRAM on one card),
  `NS_QW_CHUNK` (prompt chunk, 2048; Strata serves 4096), `NS_QW_SPEC` / `NS_QW_SPEC_MIN_P` (4 / 0.5),
  `NS_QW_EAGER=1` (no graphs), `NS_QW_WINDOWS=1` (prompts through windows), `NS_QW_PROFILE=1` (round timings), `NS_QW_PLE_PREFETCH=0` (a window's PLE rows read one after another, not asked of the
  kernel together first), `NS_QW_COUPLED=0` (a sampled request's draws on
  the host, its drafts the draft layer's argmax; by default on the GPU with coupled drafts, `ns_qw_set_sampling`).
  The projection modes (llama.cpp's control vectors with the experimental-speed-projection package's
  `--cvec-mode project --cvec-dir per-layer`, Strata's cvec kernel on the stage's own context, `cvec.cpp`):
  `NS_QW_CVEC=<file.gguf>:<scale>`, `NS_QW_CVEC_LAYERS=4,44`, `NS_QW_CVEC_MODE=project|add`,
  `NS_QW_CVEC_DIR=per-layer`. The Coder has 256 experts (the kernels take the count from the file); Swift's router is
  F32 in the file and is converted to BF16 at load (exact).
  Its silo (`kernels/llm/qwen4exp/silo/`, handed to the glue by `ns_qw_set_silo`): the prompt experts as fused int8 DPAS
  products (Strata 0.2.0's ESIMD kernels, `i8moe.cpp`): weights decoded in registers into the s8 operand, no FP16 copy
  of an expert; groups of up to 16 experts a launch, the FP16 path past `NS_QW_I8_ROWS` rows an expert. B70: a 2K prompt
  +40% (Coder) / +20-28% (IQ2_XS), 8K +8-10%, 40K +4-5%; B65 2K +49%; greedy text identical for the first 190-500
  characters and at 8K on IQ2_XS.
- **qwen35** - dense Qwen3.5 / Qwen3.8 (Qwen3.8-27B): gated DeltaNet (glm5next's conv, L2 norm and delta-rule scan)
  and gated full attention (its own, `kernels/llm/qwen35/q35.cpp`), a dense SwiGLU; the weights in their GGUF blocks.
  The first engine with a **silo** (`kernels/llm/qwen35/silo/`): its decode products for the types its files hold
  (Q3_K, Q4_K, Q5_K, IQ4_NL, IQ3_S, IQ4_XS), started from Strata's wide kernels and tuned for its shapes - scales from
  one aligned load, the IQ4 codebook and IQ3_S grid in local memory - 1.3-4.3x Strata's per type on the B70 and the
  same results; Q8_0 / Q6_K and the rest go to the shared ones. Settings: `NS_Q35_CHUNK` (prompt rows a pass: 2,048 when they fit beside the weights and a session, else 1,024 or 512),
  `NS_Q35_PROFILE=1` with `NS_PROFILE=gpu` (every kernel timed on the device between queue timestamps, with its bytes
  and arithmetic: time, GB/s and TFLOP/s against the card's ceilings by phase and kernel, decode and prompt passes apart,
  and the device time between kernels - `llm/qwen35/src/probe.rs`), `NS_Q35_MMVQ_ROWS`
  (rows a sub-group, every silo type) and `NS_Q35_MMVQ_GROUPS` (work-groups of the kernels with a table, 512).
  MTP: the draft block (the GGUF's `MTP/` file, `NS_Q35_MTP`) reads each position's normed hidden state with the token
  after it (eh_proj split into its two halves at load), a gated full-attention layer with its own cache, a SwiGLU,
  its head; it runs behind every pass over that pass's rows. `step` drafts `NS_Q35_DRAFTS` (3) tokens chained on the
  block's own output, verifies them in one pass, keeps what the sampled tokens match and rolls the DeltaNet states back
  from the pass's snapshots (`spec-check`: verify rows bit for bit the one-token decode's - the decode attention splits
  each row's keys as a one-row pass at that position would).
  Pictures (`llm/qwen35/src/vision.rs`): the model's mmproj file (Qwen3-VL's ViT + merger, `NS_Q35_VISION`, found
  beside the model) runs on the first GPU in the prompt arena, its weights a layer at a time (half products, attention
  as batched oneMKL products); a picture is `<|vision_start|>`, a span of ids of its own (the same picture the same
  ids: the prompt cache holds), `<|vision_end|>`. The span's rotary positions are Qwen3-VL's interleaved M-RoPE (t, row,
  column from the span's start; `ns_q35_qk_norm_rope_pos`), the text after it goes on from the span's start plus its
  longer side - the session keeps that offset (`shift`, in its checkpoints too). Against llama.cpp's mtmd (CPU, the
  same Q4 file, a 640 x 480 picture): the picture's 300 rows cos 0.999998, the prompt's last logits cos 0.989 (the text
  alone: 0.989), the same 48 greedy tokens; a picture ~0.6 s on the B70.
  Several conversations at once (`step_many`, the contract's `steps_together`; the server's requests decoding
  together): their verify rows ([token, drafts] each, 8 rows in all) in one pass - the products once over all rows,
  each conversation's positions, attention, DeltaNet recurrence, conv and caches its own (`FullSeg` / `LinSeg`), a
  snapshot set each for its rollback (the second made with the first such step when the cards have 1.5 GiB to spare,
  else the steps run one after another) - then their drafts a row each in one draft-block pass. The same tokens as
  alone (batch-check: 0 of 96 differ, logits identical; greedy answers hash the same alone and together). 256-token
  answers, Q4: B70 one stream 46-48 tok/s, two at once 28.9 + 29.5 = 58.4 (before: 11 + 11, a token each without
  drafts); split over B65 + B70 (256K + 32K) 43.6, two 26.3 + 26.5 = 52.8 (before 22.3). `forward_batch` is a real
  batch too (4 conversations 77 tok/s in all vs 27 alone).

- **deepseek2** - DeepSeek-V3 / R1 (unsloth's dynamic GGUFs: IQ1_S experts): MLA absorbed over an fp16 cache of
  [latent | rotated key] (576 a token and layer; YaRN as llama.cpp runs it), the 256 experts in three tiers - VRAM
  slots, pinned host slots, the file (read by a pool of threads, 1 MiB jobs, what a layer waits for ahead of what is
  read ahead) - exclusive, LRU. Decode multiplies the VRAM experts in one launch a layer (its own IQ1_S / IQ2_XXS
  kernels, `kernels/llm/deepseek2`) and the pinned ones on the CPU where they are (AVX-512 VNNI, `cpu.rs`): PCIe moves
  ~28 GB/s both directions together, so a swap costs more than the CPU's product; a few of the CPU's experts go up to
  VRAM behind it while the copy lane is idle. Q4_K / Q5_K decode products are the qwen35 silo's wide kernels, copied.
  Small uploads and readbacks go through pinned rings copied by kernels (the runtime's memcpy waits behind the
  store's copies on the copy engine). Group-limited routing (8 groups, best 4) on by default (`NS_DS2_GROUPS=0`: as
  llama.cpp runs this file, which has no group metadata). Checked against llama.cpp layer by layer (cosine >= 0.998 to
  layer 59); 1.58-bit R1 on a B70 + B65 with 61 GB of host memory: ~8 tok/s decode, ~135 tok/s prompt reading - a prompt runs a
  layer at a time over spans of 4,096 tokens (attention a chunk at a time, every expert loaded once a span, the next
  layer's file-only experts read behind the current one's) (llama.cpp with its experts
  mmapped: 1.0, 2.8-3.5 with madvise prefetch).

- **deepseek4** - DeepSeek-V4-Flash (unsloth's UD-IQ2_M: IQ2_XXS gate / up, IQ3_XXS and MXFP4 down): 64 MQA heads of
  512 (one key head, the key the value too, a rotated tail of 64, learned sinks) over a window of the last 128 raw
  keys plus compressed ones - ratio 4 with overlapping blocks and the lightning indexer's top 512 on the even layers
  from 2, ratio 128 on the odd ones (each block a per-value softmax pool, normed and rotated at its start; YaRN x16 on
  the compressed layers). Grouped output LoRA (8 groups), mHC (4 streams, GLM-5.3's), sqrt-softplus routing with hash
  routing (the file's token table) on layers 0-2. The rest - experts in VRAM and pinned host slots, the prompt path,
  checkpoints - is the glm5next engine's, forked. Decode multiplies a layer's experts in two launches (gate | up, then
  down: the deepseek2 silo's split-Q8 scheme with IQ3_XXS, IQ2_S and MXFP4 lanes - every layer, `mmvq.cpp`), attention on XMX (`attn.cpp`: 8 heads of a
  row as the DPAS rows); MXFP4 has its own kernels (`ds4.cpp`) - all in its silo, `kernels/llm/deepseek4/silo`
  (dist/silo/libnextsycl-deepseek4.so). Checked against llama.cpp layer by layer (5 tokens: cosine >= 0.98, logits 0.998, the same
  next token; long prompts drift only where near-tied experts swap). B70 + B65, 61 GB of host memory: ~25.6 tok/s
  decode (21.8 at 3.7K, 17 at 140K), ~630 tok/s prompt reading at 3.7K tokens, ~870 at 128K, 943 at 256K (the
  indexer's keys fp16; its prompt scores fused: queries packed once as XMX B tiles in global memory, each key tile
  against a row's 64 heads, relu x weight summed in registers - the GEMM writing every head's score was half a 256K
  prompt). The passes' small tables go up and the routers'
  logits come down through pinned rings copied by kernels (the runtime's memcpy waits behind the expert copies on
  the copy engine), and the shared expert runs while the host routes; the layers split by the cards' speed.
  MTP: the original checkpoint's draft block (its last shard; unsloth's GGUFs leave it out) converted after the pull
  (`llm prepare`, mtp.rs: the FP4 experts losslessly MXFP4, the FP8 matrices Q8_0) into a sidecar opened as a further
  shard - block 43, window-only attention and its own mHC head, on the last card. Its 256 MXFP4 experts are 3.2 GiB, so
  only the most recently used 128 stay in VRAM: one not there is left out of that draft (verification is exact; ~3
  points of acceptance) and a reader thread brings it from the file through pinned staging for the passes after. With
  a 256K reserve that keeps ~200 main experts off the file tier: 23.6 -> 24.7 tok/s. It runs over
  each pass's last 136 rows (a key needs only its row; the window is 128), drafts one token, and `step` verifies it
  with the next in a 2-row pass that is bit for bit two one-row passes (attention splits by a row's own cells, a
  token's experts summed in expert order): spec-check 0 difference, the same text with and without. 64-93% of the
  drafts accepted; B70 + B65 +8-16% (26 tok/s at 3.7K).
  **V4-Flash-0731** (the official release, `general.version` 0731: entry `deepseek4.0731`, its own prompt - the
  efforts' instructions changed) is the same file form; its speculative module is DSpark instead of the MTP block,
  published as a file of its own (`dspark-*.gguf`, architecture `dflash`, `NS_DS4_DSPARK`): three stages (blocks
  43-45, renamed at load) over the means of the streams into layers 41 and 42 and out of 42, a window of 128 keys
  from those plus a 5-token block [token, noise x 4] read without a causal mask, its own mHC head, and a rank-256
  Markov bias of the previous token added before each draft's argmax; `step` verifies 3 drafts in one pass (the same
  text, spec-check 0 difference). A GPU's experts go in a store per expert size (0731's two IQ2_S / MXFP4 layers no
  longer size every slot), and a prompt pass reads an expert only the file holds into pinned staging slots instead of
  swapping it into VRAM. B70 + B65 with 38 GiB pinned: pp 661 (3K, warm) / 1,208 (37.5K) / 1,202 (127K) / 1,070
  (255K), tg 24.1 / 23.6 / 21.6 / 20.1. [Port notes](ports/deepseek-v4-flash-0731.md).
- **muse-glimmer** (`llm/museglimmer`) - Muse Glimmer 30B (Meta's dense agentic model; the abliterated Q8_0): 52
  layers of gated attention (32 / 2 heads of 128, q / k norms, a sigmoid gate from its own projection) and a SwiGLU,
  each followed by its own RMS norm (eps 1e-8) before the residual; 39 layers over a 2,048 sliding window with rotary
  positions (llama.cpp's NORM: adjacent pairs), every fourth over everything without positions; the embedding
  RMS-normed, the logits x 0.196 then soft-capped at 20. A windowed layer's cache is a ring of its window and a pass,
  a full layer's the context. Its kernels (`kernels/llm/museglimmer/mg.cpp`): the norms with the rotation, the ring
  stores, the windowed attention, the gate, the post norm into the residual, the soft cap and argmax on the GPU. Its
  silo: `silo/mmvq.cpp` repacks each Q8_0 matrix at load (quants apart from scales), q | k | v | gate and gate | up
  stacked, and runs decode's products (1..16 rows) on XMX - int8 DPAS of 8 weight rows x a block against the 16
  columns' quants, which the norm / gate / SwiGLU kernels write straight in the packed operand layout: flat in the rows
  (B70: ~550-590 GB/s for 1 or 16), and a column's arithmetic the same however many share the pass; `silo/attn.cpp`
  is flash attention on XMX (the qwen35 silo's, for heads of 128 and the window / ring), for prompt rows and, split at
  absolute key positions with chunks at absolute multiples, for decode rows - so a verify row is its one-row pass bit
  for bit (spec-check: 0 difference; drafted text = plain text).
  DFlash (llama.cpp's src/models/dflash.cpp, common/speculative.cpp; the drafter GGUF beside the model): a 5-layer
  drafter fed the target's hidden states going into layers 2, 14, 26, 38, 50 (fc, a norm, each layer's k / v into its
  own ring caches at every position a pass covers); a draft is one non-causal pass of [last token, MASK x 15] through
  the target's embedding and head, the 15 argmaxes; `step` verifies [token, drafts] in one pass (greedy: the argmaxes
  on the GPU, 64 bytes back). Its K-quant matrices are requantized to the silo's Q8 at load. With two GPUs it runs on
  the first (the target's 52 layers stay on the B70; 6 of them on a B65 cost more than the drafter there). Checked
  against llama.cpp layer by layer (14 tokens: every layer >= 0.9999; 6,153 tokens, the ring wrapped: the same next
  token). B70 + B65: 30-77 tok/s decode with drafts by text (prose ~31-33, code ~75; a step: verify ~62 ms + draft
  ~12.5 ms, 2.5-4.5 tokens), 18.7 without; sampled requests drawn on the GPU (ns_mg_sample: the host sampler's
  distribution), as fast a step as greedy; ~1,350 tok/s prompt at 4.2K, 1,215 at 35K.
  Q4_K_M and Q6_K (`silo/kq.cpp`): K-quant matrices repacked at load a row at a time, losslessly (4-bit parts in Q4_K's
  order, Q6_K's 2 high bits laid out so a mask and a shift land them in a dword's bytes, the scales unpacked); decode's
  products put the weights in DPAS's B operand (a lane a row, expanded by masks into local memory; its scales its own)
  against the rows' token-major quants (the xq layout carries them and each block's sum, for Q4_K's minimum): exact
  as Q8_0's (spec-check 0). Prompt passes expand them to half. With the drafter on the B70 alone: Q4_K_M 25.4 tok/s
  plain, 43 drafted (front door, temperature 1: ~34 prose, ~74 code), 1,404 tok/s prompt at 6.7K; Q6_K 20 plain, 35
  drafted (~31 / ~57). Products ~420-520 GB/s (Q8_0's ~570: the unpack, not the reads, bounds them). A model whose
  matrices the silo does not all take gets float rows from the decode norms (the shared products need them). The chat template's channels (a `to=self` message, then `to=user`) come back as
  `reasoning_content` and `content` (nextsycl_tok::muse_channels).

  Muse Glimmer 1.5 (`muse-glimmer.1.5`: the same file layout carrying Meta's 1.5 template; `kind_15`) runs on the same
  engine with Meta's prompt (`nextsycl_tok::muse15_chat`), the DFlash2 drafter (each drafter layer's attention and FFN
  wrapped in a grouped dynamic depthwise convolution over the block, `ns_mg_dconv`; the candidate selector: the top 16
  of each draft row on the card, `<pred . gate(h), next> + logit` walked on the host with the BF16 codebooks in host
  memory) and the vision tower (`vision.rs` / `vit.rs`: Meta's 50-block ViT run in the first GPU's prompt arena from
  the mmproj's blocks expanded to half a matrix at a time, windows of 32 x 32 patches with a global block every 4th,
  2D rotary positions, the pixel shuffle and the adapter; a picture is `<|image_start|>` + its positions +
  `<|image_end|>`, its rows written over the embedding rows). docs/ports/muse-glimmer-1.5.md. Its drafts are verified as
  a tree (`tree.rs`, after Sneo's four techniques, 2026-12-24): up to 16 nodes (NS_MG_TREE, 32 possible) built from
  the selector's lattice (and, NS_MG_ECHO=1, the conversation's earlier continuations), one pass with the silo's tree
  attention (each node its context and its ancestors, staged a row at a time where they sit: a node's logits are its
  one-row pass's, bit for bit), the path's rows moved down after; at a temperature a drawn child is kept with
  min(1, p/q), the residual drawn otherwise. B70 INT4 + drafter, 5 tasks x 256 tokens: tg 72.5 -> 81.0 at temperature
  0, 62.2 -> 77.0 at temperature 1 (plain 28.5); a 16-row pass costs 1.26 one-row passes, 32 rows 1.86.
- **inkling2_loop** (`llm/inkling2`) - Thinking Machines' Inkling 2 Mini (Apache-2.0; Unsloth's GGUFs, the
  Mainline_Support layout): a looped MoE of 24 layers of 2,304 whose middle twelve run three times (48 applications a
  token, each its own caches), 128 experts (8 a token, sigmoid routing with a bias, SiTU, NVFP4 with a scale an
  expert), attention with a relative-position bias and a sink logit a row (no RoPE; 20 layers over a 1,024 window),
  short convolutions on k, v and both outputs (a state of three inputs a slot), attention over the depth (block
  residuals) and, in the later passes, controllers mixing messages from the pass before. Its kernels
  (`kernels/llm/inkling2/ink.cpp`): NVFP4 / Q8_0 / BF16 decoding (bit for bit ggml's dequantize_row_*), every step
  of the layer on float rows. Its silo: Q8_0 and NVFP4 repacked at load (quants apart from scales), decode products
  on Q8_0-quantized activations (dp4a; the NVFP4 codes through a table in local memory), the routed experts in two
  launches (gate | up with SiTU into the quantized activations, then the weighted down products), fused decode steps (the depth mix with the norms and the
  quantization, the k / v convolutions with their clip / norm / cache write and the sink and tap projections, the
  attention's merge with the gate and quantization, the convolutions with the residual, the controllers), and flash
  attention on XMX for prompts (museglimmer's, with the bias and the sink). A verify row is its one-row pass bit for
  bit (spec-check 0); a verify reads each expert its rows share once. The DSpark drafter (the dspark-*.gguf beside the
  model; `llm/inkling2/src/engine/dspark.rs`, the silo's `draft.cpp`): the target's features at applications 5 / 23
  / 41 and its head's input feed each drafter layer's context k / v; a block pass of [token, MASK x n], the target's
  head, then the Markov head's RNN a position at a time with its latent folded through the head; drafts below
  p 0.8 dropped. The chat template's messages come back as `reasoning_content` and `content`, its JSON calls as
  `tool_calls` (nextsycl_tok::inkling_channels). Notes and numbers: docs/ports/inkling2.md.

- **ricursive** (`llm/ricursive`) - Ricursive Ripple-65B-Preview (Apache-2.0; AtomicChat's AD-Q4_K_M, 37.7 GiB: Q4_K /
  Q5_K / Q6_K / Q8_0, an IQ4_XS embedding): 80 dense blocks of 5,120 with 80 / 8 heads of 128, a SwiGLU of 40,960 clamped
  at 20, four RMS norms a block (the post norms before the residual), per-head q / k norms, a sigmoid output gate from its
  own projection, and a value residual (v reads `x0 + sigmoid(lambda)(h - x0)`, x0 the scaled embeddings); 64 layers over a
  1,024 sliding window with NEOX rotary positions (theta 1e4), every fifth global with no positions. A windowed layer's
  cache is a ring of window + chunk, a global layer's the context; checkpoints are position-ordered, so a different ring
  restores. Layers split over the cards by what fits (the last card first: the B70 holds 56, the B65 24 at 32K), what fits no
  card stays in pinned host memory and is read in place over PCIe (or through a staging copy: PCIe-bound either way,
  ~2 tok/s tg on one card alone with ~20 layers streamed against 10.5 on two cards). Its kernels
  (`kernels/llm/ricursive/rc.cpp`): the q / k norm with the rotation, the ring store, the attention, the gate, the value
  residual, the post norm into the residual; its silo: the Q4_K / Q5_K decode products, the weight expansion, the
  norm with Q8_1 blocks (qwen35's, copied) and flash attention on XMX for 10 query heads a key head (museglimmer's,
  changed): pp 188 -> 531 tok/s at 2K, 57 -> 409 at 31K. Checked against a numpy float32 reference
  (`reference/ricursive-65b`, GGUF-dequantized and BF16 weights): cosine 0.99999 per layer on 5 layers of 1,343 tokens.
  Notes: `docs/ports/ripple-65b.md`.
- **nemotronh** - NVIDIA Nemotron 3.5 Super VL 120B-A12B (`nemotron_h_moe`, llama.cpp's nemotron-h graph): 88
  pre-norm residual blocks of three kinds - 40 Mamba-2 mixers (an input projection to z | x B C | dt, a causal conv +
  SiLU, the selective scan with 128 heads of 64 in 8 groups and a state of 128, a SiLU(z)-gated group RMS norm), 40
  latent-MoE layers (a float32 sigmoid router whose selection bias picks 22 of 512 experts, weights renormalized and
  scaled by 5; the token projected to a 1024-wide latent where each expert is relu^2(up) then down, the weighted sum
  projected back; a relu^2 shared expert on the full width) and 8 attention layers (32 / 2 heads of 128, no
  positions). Its own kernels (`kernels/llm/nemotronh/nh.cpp`): the conv with its bias, the scan, the gated norm,
  relu^2 and the head-128 attention; every product is Strata's Q8_1 kernels (they read the file's Q2_0 and IQ4_NL
  expert downs, whose 2,688 inputs no 256-block type divides). unsloth's UD-Q2_K_XL (53.8 GiB) lies all in VRAM, the
  layers split over the cards by their memory (`NS_SPLIT` overrides). First version: passes of at most 8 rows, the
  routing on the host each MoE layer, an expert a launch; no MTP drafts yet (its block is in the file), no vision
  tower (mmproj). Checked against llama.cpp layer by layer (`reference/llama-dump`): the same next token and top
  logit, logits cosine 0.999997; a token fed alone after the rest gives the same logits as the prompt at once. B65 +
  B70: decode 18.2 tok/s, prompt 27 tok/s (58 tokens).

- **minimaxm3** - MiniMax-M3.1-Flash (`minimax-m3`, llama.cpp's graph): 60 layers (3 dense SwiGLU-OAI, 57 MoE with 128
  experts, top 4 by sigmoid + selection bias, one shared expert), GQA 64/4 heads of 128 with per-head q/k norms and
  MiniMax Sparse Attention (a 4-head indexer scores key blocks of 128, a query attends its best 16 blocks plus its own).
  Its own kernels (`kernels/llm/minimaxm3/mm3.cpp`): rope, SwiGLU-OAI, the indexer scores and top-K, the sparse attend, the
  rank-ordered expert sum; the silo (`silo/attn.cpp`) holds the prompt-pass attention (a work-group a query row and kv
  group, 64-key tiles shared by the 16 heads); the dequant / GEMM / mmvq are glm5next's generic kernels. The 111 GiB of
  routed experts (IQ1_M / IQ2_XXS up, IQ3_XXS / IQ4_XS down) cannot lie on the cards, so each card (layers split evenly)
  keeps what its VRAM budget allows, then a pinned host tier, and the rest is read from the file with O_DIRECT in waves
  (12 reader threads a card to place, 3 a missed expert at run time), a share of it from a second drive's copy
  (`NS_MM31_STREAM_DIR`) and the next layer's guessed experts (its router on this layer's residual) read ahead. Pinned and
  file-read experts are copied into VRAM before their products (a product reading pinned memory in place ran 5.8 ms, in
  VRAM 0.3 ms), and the expert sums add in rank order, so the output does not depend on where an expert lay. During decode each layer's places are a recency cache: the
  most recently used experts live in VRAM, the next in pinned memory, a used expert from either swaps into the VRAM place of the least recent (copies on the card's
  copy lanes, ordered against the compute queue by tickets), and a one-token pass runs its experts through the silo's fused kernel pair (`silo/moe.cpp`:
  gate+up+SwiGLU-OAI and down, up to four experts a launch, float32 activations) and its attention through the key-split decode kernel. Checked
  teacher-forced against llama.cpp's CPU dumps (cosine >= 0.99985 per layer, next token the same). B70 + B65: tg 7.4
  tok/s, pp 113-121 (2K-8K). Profile, ladder and what bounds it: [docs/ports/minimax-m31.md](ports/minimax-m31.md).

## The image engines

- **ling3** - Ling-3.1-flash (`bailingmoe3`, llama.cpp's graph): 72 layers, Kimi Delta Attention on 63 (glm5next's
  convolution, L2 norm, decay gate - the sign of `a` flipped at load -, delta-rule scan and gated output norm) and
  gated MLA on 9 (deepseek2's cache rows, NORM rotation and one-launch decode attention up to `NS_L3_MLA_FUSED_MAX`
  positions, its GEMM path past it and for prompts; a sigmoid gate a head on the values); 4 dense layers, 68 MoE of
  512 experts, top 8 from the best 4 of 8 groups, a shared expert, the last layers' SwiGLUs clamped. The routed experts
  (~119 GiB in bartowski's IQ1_M) in minimaxm3's store: VRAM and pinned host places filled hottest first by the expert
  profile, a warm tier in the page cache, the rest read O_DIRECT for the pass, decode keeping each layer's most
  recently used in VRAM and reading the next layer's likely experts ahead (its routing guessed on the card, read back
  with the layer's own). Its silo (`kernels/llm/ling3/silo`) has the decode experts' fused gate+up and down launches
  (minimaxm3's, with two gate / up types and IQ2_XS). Verify rows equal one-token passes (`spec-check` 0); no drafter
  yet. [Port notes](ports/ling3.md).
- **mistrallarge4** - Mistral-Large-4 (`mistral-large4`, llama.cpp's graph): 72 layers of MLA without a query rank
  (latent 512, 54 rotating layers with learned RoPE factors under YaRN, 18 NoPE of which 9 read layer 35's cache),
  scalable-softmax query scales, the DSA lightning indexer on 44 layers (its keys always cached; past 2,048 positions a
  row attends to its top 2,048, the selection a bitmask the following shared layers reuse); layer 0 dense, 71 MoE of 128
  experts top 4 (softmax) and a shared one; logits soft-capped at 30. ling3's expert store (VRAM / pinned / warm tier /
  O_DIRECT file reads, recency places, read-ahead on the card's guess), the pinned budget by layers with the last card
  first. Its own kernels (`kernels/llm/mistrallarge4`: RoPE with factors, the cache rows, SSMax, MLA over a selection,
  the indexer's scores and top-k) and a silo of the qwen4 silo's fused decode kernels (Q8_0 gate | up in one launch,
  SwiGLU with its quantization, the router on the card). Written 2026-12-05, not run on a GPU yet.
  [Port notes](ports/mistral-large-4.md).
- **qwen-image-2.1** (`image/qwenimage21`) - Qwen-Image 2.1's DiT, VAE and pipeline (text to image, edits).
- **hunyuanimage-2.1** (`image/hunyuanimage21`) - Tencent's HunyuanImage 2.1 from calcuis' GGUFs (ComfyUI's names):
  the DiT's Q8_0 matrices stay Q8_0 (18.3 GiB) and are expanded to half (the shared dequant) into one scratch just
  before each product, every guidance branch reusing the expansion; products feeding the residual are accumulated
  and written in float32 on oneDNN (`kernels/image/hunyuanimage21/mm.cpp`: the text rows pass half's range); every
  step's modulations are computed at once in float32. The text: Qwen2.5-VL-7B Q4_0 (26 of 28 layers: hidden_states[-3]),
  byT5-small in float32 with T5's bucketed position bias; only valid tokens are run (the official model masks the
  padding). Its own kernels (`hi21.cpp`): Q4_0, the modulated / affine layer norm, short-sequence attention (refiner,
  byT5, the text encoder), the single blocks' [attention | gelu(mlp)], the VAE's group norm, DC-AE upsample shuffle and
  channel-repeat shortcuts. Settings: `NS_HI_GUIDANCE` (apg | cfg), `NS_HI_PROFILE`. Checked against the official
  modules (reference/hunyuanimage21): every stage rel <= 3e-3.
- **unlimited-ocr** (`image/unlimitedocr`) - Baidu's Unlimited-OCR (the DeepSeek-OCR architecture): it reads pictures
  rather than makes them (`ImageEngine::reads`, `ocr`; the image server's `POST /internal_api/ocr`, the front door's `image.ocr`,
  the page wfe/ocr). From two GGUFs: the projector (SAM ViT-B + CLIP-L + a linear, F16, float32 here) and the
  decoder (12 layers of 1280: MHA of 10 x 128 with NEOX rotary positions, layer 0 a SwiGLU, then 64 experts of 896
  - softmax gate, top 6 - beside 2 shared; expanded to half at load, Q8_0 / Q4_K / Q6_K / Q5_0). The reading is the
  reference's `infer` step by step: the global view (ImageOps.pad to 1024) and, a side over 640, tiles of 640 on the
  grid of 2 .. 32 closest to the page's aspect (PIL's bicubic resampling: `Picture::resize_bicubic`, bit-exact with
  PIL), image tokens tiles first (a newline after each patch row), then the global view, then the separator; greedy
  with no 35-gram repeated in the last 128 tokens; the cache keeps the prompt and only the last 128 tokens written
  (the reference's ring: a page of any length in fixed memory). Its kernels (`kernels/image/unlimitedocr`): SAM's
  attention with decomposed relative positions, the patch / 3x3 / window rearrangements, quick GELU, the experts'
  gathers and scatters, Q5_0 to half; the linears, norms and attention are the diffusion kernels'. Checked: the
  preprocessing against PIL (identical), the vision tower against the reference's own deepencoder.py on the
  original weights (projector output rel 3e-4, tiles and global view), the decoder against llama.cpp
  (reference/llama-dump/ns-ocr-dump.cpp: every layer cos >= 0.9999; llama.cpp's tile path resamples SAM's and CLIP's
  positions differently from the reference - plain bicubic, CLIP's CLS row from the end - so tiles compare with
  the reference, not llama.cpp). Several pages: each read on its own (each_page, default; joined with <PAGE> marks) or
  under the model's own "Multi page parsing." (single-page instructions stop after page 1); pictures inside a page
  (empty image blocks) read again cropped (figures); columns found first (layout.rs: a gutter free of ink for two
  characters down a quarter of the page splits it - above, each side, below - the sides not split again) and read
  region by region; PDFs split into pages by hayro (pure Rust, Picture::from_pdf) on
  the server and by a vendored pdf.js on the page. B70: a page (tiles) seen and read at ~600-900 tok/s, written at ~120-145 tok/s;
  tests/api/test-ocr.py (three public transcripts, pictures only) passes on Q8_0 and Q4_K_M.
  **Unlimited-SVG** (arch `unlimited-svg`, `svg_kind()`) is the same engine writing SVG (`ImageEngine::vectorize`; the
  image server's `POST /internal_api/svg`, the front door's `image.svg` and `/v1/chat/completions` (an image_url part), the page wfe/svg): from the release's own bf16 safetensors
  (`src.rs` reads every tensor under its GGUF name), one 2048 view on white (no tiles: 1057 image tokens), "<image> SVG:",
  greedy or a temperature, no repetition rule, every written token kept (`Cache::ring` None; in half with the silo), up
  to 30000 tokens; `--opt-weights q8` Q8_0 copies of the routed experts and the head. Its silo
  (`kernels/image/unlimitedocr/silo`, both models): the router and experts of a written token on the GPU, flash-decoding
  over a half cache, SAM's big-grid attention as two oneDNN products around a row softmax, a tiled SAM attention for the
  windows. Checked against the release's code (reference/unlimitedsvg/ref.py): the view exact, the image tokens 3.6e-3,
  the logits cos 0.999998, 200 greedy tokens the same. docs/ports/unlimited-svg.md.
- **paddleocr-vl** (`image/paddleocrvl`) - PaddlePaddle's PaddleOCR-VL 1.6: an element reader (text, tables, formulas,
  charts, seals, spotting - each its instruction, `ImageEngine::ocr_prompts` names them for the page). From two BF16
  GGUFs and the original tokenizer.json (ERNIE's SentencePiece-shaped BPE: spaces as "▁", no prefix - nextsycl-tok
  reads it): the vision tower (SigLIP NaViT, 27 blocks of 1152, at the page's own size - smart_resize to multiples of
  28 within 0.1 .. 1 megapixel, PIL bicubic; the learned 27 x 27 position grid resized bilinear with align_corners as
  transformers does (the repo's remote code and llama.cpp use half-pixel centres); axial 2D rotary positions, 18
  frequencies of the row and 18 of the column a head of 72; float32 weights) and the projector (2 x 2 merge, two
  linears), then the decoder (ERNIE-4.5 0.3B: 18 layers of 1024, 16 query heads over 2 key / value heads, M-RoPE with
  Qwen2-VL's positions - sections 16 / 24 / 24, base 500000; weights in half). Its kernels
  (`kernels/image/paddleocrvl`): the 2 x 2 merge, cache row copies, and one-row attention over grouped heads split over
  chunks of 256 keys (flash decoding: 90 -> 245 tok/s on a page's 1300-token prompt). Tables come back from OTSL as
  HTML (spans kept), spotting as `<|det|>` boxes like Unlimited-OCR's; a plain reading that loops (a dense grade grid)
  is cut and the picture read again as a table, which goes where the loop began. Checked against transformers on the
  original weights (every stage cos >= 0.99999, 40 of 40 greedy tokens). B70: a page seen at ~1000 tok/s, written at
  ~200-250; test-ocr.py: cairn and hslda pass, wtamu reads 84% of its words (the header's right column is skipped by
  the reference too).
- **olmocr2** (`image/olmocr2`) - Ai2's olmOCR-2-7B-1025, a Qwen2.5-VL-7B fine-tune that reads whole pages into
  Markdown (tables HTML, equations LaTeX). From two GGUFs: the projector (F16, float32 here: the two temporal patch
  kernels summed, 32 blocks of 1280 with RMS norms, SwiGLU and 2D rotary positions - 20 frequencies of the row, 20 of
  the column a head of 80 - attending within windows of 4 x 4 units, blocks 7 / 15 / 23 / 31 over the whole page; the
  merger's GELU MLP) and the decoder (Qwen2-7B: 28 layers of 3584, 28 query over 4 key / value heads with biases,
  M-RoPE 16 / 24 / 24 at base 1e6). The decoder's Q8_0 stays Q8_0 on the card, split at load into aligned int8 rows
  and scales: the prompt's pass expands each matrix to half for oneDNN, a written token's reads 16 bytes a lane
  (q8r_gemv: 16 -> 58 tok/s, ~460 GB/s). Patches are laid out in window order on the host (prep.rs), the merger's rows
  gathered back to row order. The reading is olmOCR's pipeline: the page fitted to 1288 on its longest side, its one
  instruction (text first, then the image, in Qwen's chat template), the front matter dropped and a page the model
  says is turned turned (PIL's ROTATE_r) and read again. Its kernels (`kernels/image/olmocr2`): the window attention,
  the Q8 products, row gathers and the one-row grouped attention (flash decoding). Checked against llama.cpp on the
  same GGUFs (ns-ocr-dump with the prompt placing the image: every tower block cos >= 0.99996, the decoder >= 0.998 -
  llama.cpp's CPU products quantize activations to 8 bits - and 32 of 32 greedy tokens). B70: a page seen at ~600
  tok/s, written at ~55-58; test-ocr.py passes all three transcripts.
- **vldescribe** (`image/vldescribe`, arch `qwen3vl-describe`) - an image model's own Qwen3-VL text encoder as a
  describer (image.describe `describer: native`): Qwen-Image 2.1's Qwen3-VL-8B-Instruct and P-H3-Image's Qwen3-VL-4B
  int8 ConvRot files are whole language models (36 layers, the final norm, `lm_head` - the 4B's tied to its token
  embedding - and the vision tower). `nextsycl_qwen3vl::chat::Writer` adds what the encoder lacks for writing: the
  head, a key / value cache (each layer's q | k | v rows, float32) and a greedy or top-p pick; the prompt's pass is the
  encoder's (pictures, interleaved M-RoPE, deepstack), a written token goes through every layer as one row (the shared
  int8 linear, RMS + RoPE and causal attention by rows). It serves the image kind's reading contract (`ocr`: a picture,
  an instruction, a system turn in `extra["system"]`), so a describer card (`model-cards/image/qwen3-vl-*-instruct.yml`,
  the image model's own files) runs on an image server like any image model. No kernels of its own.
- **flashvsr** (`image/flashvsr`) - OpenImagingLab's FlashVSR v1.1 (Apache-2.0), served as `video.upscale` and
  `image.upscale` (`model-cards/image/flashvsr.yml`; docs/ports/flashvsr.md has the port, its checks and its speed): a
  clip as one stream, 8 frames a step - the LQ projection (causal 3-D convolutions as 2-D ones over their taps), Wan 2.1
  T2V-1.3B once at t = 1000 (30 blocks of 1536; the tokens in window order throughout; block-sparse self-attention of
  128 x 128 blocks chosen per head from block means, over a ring of four latent-pair slots a layer: three cached, the
  chunk's own), the tiny conditional decoder (its full-size end a band of rows at a time), the AdaIN colour fix. Half
  with float32 accumulation and a float32 residual stream (nextcuda's numerics); the products and convolutions are
  oneDNN's with their epilogues fused (`kernels/image/flashvsr/dnn.cpp`), the attention the silo's - Intel's ARK sparse
  and dense SDPA on sycl-tla (`kernels/image/flashvsr/silo/tla`, built by kernels/build.sh's silo/tla stanza), a
  128-query tile of its own. One card by default; `NS_FVSR_GPUS=0,1` splits the blocks 14 / 16 and pipelines the cards;
  a size whose stream does not fit runs in 1792 x 1024 tiles over segments of 192 frames (x4). Checked against
  reference/flashvsr/ref.py (the official pipeline on the CPU in float32): the latents 1.2e-3 relative, the decoded
  frames 9e-4, the bytes 61.5 dB. B70: 0.157 s a frame at 2x of 864 x 480, B70 + B65 0.107.
- **rembg** (`image/rembg`) - background removal, served as `image.remove_background` (nextcuda's API: the RGBA picture
  at its own size - its colours, the mask as straight alpha - and with `mask` the 8-bit grey mask; docs/ports/
  remove-background.md has the checks and speeds). Two architectures: `birefnet`, the foundation's remover
  (`crates/remover`, BiRefNet Swin-L in float32, the 3D engines' cut-out) with its own preparation (PIL's bilinear to
  1024, ImageNet normalization; the sigmoid as 8 bits, PIL's bicubic back), and `isnet`, IS-Net general-use as rembg
  runs it - its weights read from rembg's ONNX file by a small protobuf reader (no ONNX runtime), the RSU U-net in
  float32 (the shared vision im2col and oneDNN's GEMM, its own ceil-mode pool, half-pixel upsampling, bias + ReLU and
  sigmoid in `kernels/image/rembg`), rembg's Lanczos preparation and min-max mask. `post_process_mask` (either model)
  is rembg's opening, 5 x 5 Gaussian and threshold, written to OpenCV's 8-bit fixed point.
- **depthanything** (`image/depthanything`, arch `depth-anything-v2`) - Depth Anything V2 Small (transformers'
  DepthAnythingForDepthEstimation, Apache-2.0; Base and Large are CC-BY-NC-4.0 and not served): a picture's relative
  inverse depth (`ImageEngine::depth`), what video.control's depth control videos are made of (nextcuda's API and
  shapes). DINOv2 ViT-S/14 (the taps after layers 3, 6, 9, 12 through its final norm) and the DPT head in float32: the
  shared diffusion linear (oneDNN) for every product, the vision im2col and align-corners resize, its own kernels
  (`kernels/image/depthanything`: embeddings, layer norm, bias / GELU / ReLU, LayerScale residual, the transposed
  convolutions' pixel shuffle, a half-pixel resize) and its silo's attention as products (`silo/gemm_attn.cpp` lays the
  heads out, takes the scaled softmax and merges them; q k^T and p v on the shared linear - the per-query kernel took
  46 ms a layer at 2,550 tokens on a B65, the products a few). DPTImageProcessor's preparation (the side nearest 518 on
  the 14 grid keeping the aspect, Pillow's bicubic, ImageNet's normalization), the depth back at the picture's size
  bilinearly (half-pixel). Checked against transformers on the CPU (reference/depthanything/ref.py, `image depth
  --check`): six frames of two H3 clips (2560 x 1440, 864 x 480, and a 896 x 512 control canvas) - every stage
  within 3e-6 relative, the depth within 2.2e-4 absolute (4e-5 of its 0-7.6 range), the 8-bit map equal on 99.993 %
  of pixels and never more than 1 apart. B65: ~0.10 s a picture at 924 x 518 into the network (the backbone ~58 ms,
  neck and head ~42 ms, synced by section). The clip path is the glue's (video/studio/control.rs `make_depth`, as
  nextcuda's): every frame's depth kept in 16 bits, then one range for the clip (the 0.5th-99.5th percentile), grey,
  near bright. `NS_PROFILE=1` prints a pass by op class.

## The audio engines

- **minimaxmusic3** - MiniMax Music 3 from its diffusers checkpoint (bf16 language model and depth decoder, f32 flow
  transformer, condition encoder and decoder). Its kernels (`kernels/audio/minimaxmusic3`): a small-batch product
  that reads a matrix once for up to 8 rows (half, or int8 with a scale a row against float activations), causal
  attention against a half cache with 4 query heads a key head (split over the keys for one-row decode), Qwen3's
  q / k norm with RoPE, the flow transformer's partial RoPE, the codebooks' embeddings, the frames' layer mix, the
  sampler's step and overlap blend, and the decoder's 1-D convolutions on oneDNN (`conv.cpp`). The shared diffusion
  kernels do the rest (norms, SwiGLU, the flow transformer's GEMMs and attention). Settings: `NS_MM3_INT8=1`
  (`--opt-int8`: the language model and depth decoder in int8; a prompt's wide products expand them to half),
  `NS_MM3_FPMATH` (the decoder's convolutions: strict float32 by default, or f16 / bf16 / tf32),
  `NS_MM3_NSD_CONV=1` (the shared plain-loop convolutions instead).
- **qwen3tts** - Qwen3-TTS from Qwen's checkpoints (the model's bf16 safetensors, the speech tokenizer's f32 one, the
  tokenizer's vocab.json / merges.txt). The language models run on the MiniMax Music engine's kernels (the same Qwen3
  layer shapes; its attention also takes 2 query heads a key head, its convolutions a left / right padding each:
  `ns_audio_mm3_conv1d_lr`); its own (`kernels/audio/qwen3tts`) are the codec's: SnakeBeta, the depthwise causal
  convolution, attention over a causal window, float32 RoPE, layer-scaled residuals, ELU (the encoder's); the
  encoder's strided causal convolutions go through `ns_audio_mm3_conv1d_lr` too. The text embedding stays
  on disk (a row read a token). Its silo (`kernels/audio/qwen3tts/silo`, `dist/silo/libnextsycl-qwen3tts.so`,
  `device.rs`) runs the whole frame on the device: the products with the RMS norm before them read in and SwiGLU taken
  out (one kernel each), q / k norm + RoPE + the cache's store + attention in one kernel (the talker's keys in parts
  of ~32 merged by the last work-group to finish), the draws on the GPU (repetition penalty, suppressed ids,
  temperature, top-k by a radix select, splitmix64 - a seed repeats on the device, not the host path's draws), the
  predictor's input rows from a table made at load (`proj(E_g(c)) + b`); a frame recorded once a request as a SYCL
  command graph and replayed, the host reading each frame's codes three frames behind. Its int8 keeps a half scale
  every 32 weights (Q8_0's blocks); without the silo (`NS_SILO=0`) the shared kernels with the draws on the host and
  int8 a scale a row. Settings: `NS_Q3T_INT8=1` (`--opt-int8`), `NS_Q3T_INT8_ROWS=1`, `NS_Q3T_EAGER=1` (no graph),
  `NS_Q3T_PROFILE=1` (stage timings); `nextsycl audio check DIR --stages kernels` times the silo's kernels. The codec
  (decoder, encoder, resampler) is the foundation crate `nextsycl-codec12hz`, which Breeze TTS 2 shares; its kernels
  stay in `q3t.cpp` (shared kernels now: rule 6). The engine decodes through `decode_bucketed` (each chunk padded to
  50 / 100 / 175 / 250 / 325 frames - the decoder is causal - so its oneDNN primitives are made once a length, the two
  shortest at load).
- **breezetts2** - Breeze TTS 2 from CrispASR's GGUF (q8_0 or q4_k: F16 / Q8_0 / Q4_0 / Q4_K expanded to half on the
  host at load; the text embedding stays on disk), the checkpoint's tokenizer.json and Qwen's codec file (the same as
  Qwen3-TTS's). The backbone (Qwen3) and depth decoder (Llama, llama3 RoPE) run on the MiniMax Music engine's kernels
  (gemv, the half cache, attention: 2 and 4 query heads a key head); its own (`kernels/audio/breezetts2`) are the
  text encoder's bidirectional attention over a symmetric window (heads of 256), its GELU-tanh gate and a per-head RMS
  norm + RoPE from a frequency table. The text encoder's and the prefill's wide products are oneDNN's half GEMM.
  Guidance (an instruction's design or direction) runs a second backbone over the prompt without the instruction; the
  depth decoder runs both branches as one batch of two. Draws on the host. Per-request options: `NS_BZ2_GREEDY`,
  `NS_BZ2_TEMPERATURE`, `NS_BZ2_TOP_K`.
- **vibevoice** - VibeVoice-1.5B from gguf-org's GGUF with the -hf checkpoint's tokenizer.json and config.json (the
  shapes and constants the GGUF does not state). The language model's matrices stay Q8_0 on the card (int8 codes and
  half block scales, split at load; the f16 file's half), the tokenizers' the file's bfloat16, the head and connectors
  half; the token embedding stays on disk, of the tied output head only the four tokens it may say are on the card. Its
  kernels are its own (`kernels/audio/vibevoice`, rule 6: the products copied from mm3's and changed): a decode step of
  the language model (Qwen2.5-1.5B: q / k / v biases, 12 query heads over 2) is 8 launches a layer - norm, q / k / v,
  RoPE + key / value store, split attention and its merge, output, norm, gate / up with SwiGLU, down - its positions
  read from device memory, the guidance's two branches as two rows of one pass (a second, negative cache from an audio
  start alone, stepped only on audio frames, as upstream); a prompt in passes of 256 rows on oneDNN's half GEMM. The
  diffusion head's ten steps run without a read-back: all ten steps' adaLN modulations in one product of 20 rows a
  frame, DPM-Solver++ (2M, v-prediction, cosine betas) on the device. The σ-VAE tokenizers stream a frame at a time over
  time rows: each convolution a product over windows of [carried rows; input] (strided or transposed), a ConvNeXt
  block two launches and its MLP's products (GELU and the layer-scaled residual in their epilogues); many rows on the
  matrix engines with x split into two bfloat16 halves (float32-accurate). A voice's recording goes through the
  acoustic encoder eight frames a piece. Debug switches: `NS_VV_PROFILE` (1 the stages, 2 the tokenizers' operations),
  `NS_VV_GEMV_KS`, `NS_VV_GEMM_SIMT`; `nextsycl audio check DUMP --stages bench` times the products and the
  tokenizers' frame.
- **s2pro** - Fish Audio S2 Pro from s2.cpp's GGUF (one file: the Dual-AR transformer as Q8_0 or F16, the codec as F16
  with its weight norm folded) and the checkpoint's tokenizer.json. The matrices stay as the file has them: Q8_0 on the
  card as int8 codes and half scales (split at load so a lane reads 8 aligned codes), F16 as half; the token and
  codebook embeddings stay on disk (the rows a prompt or a frame needs read from the file). Its kernels
  (`kernels/audio/s2pro`): the decode's product over Q8_0 for up to 8 rows, the Q8_0 matrix expanded to half for a
  prompt's wide products (oneDNN's half GEMM), and fish-speech's RoPE on interleaved pairs from a table of bfloat16
  cosines and sines (upstream keeps them so) with an optional per-head RMS norm. The slow and fast models' attention,
  half cache and embeddings are the MiniMax Music engine's (32 query heads over 8); the codec runs in float32 on the
  Qwen3-TTS codec's windowed attention, depthwise convolution and layer-scaled residuals, the MiniMax Music engine's
  convolutions and the shared Snake / norms / linear layers; its quantizers on the host. Draws on the host (upstream's
  top-p before the temperature, repetition-aware resampling of the first code). Per-request options: `NS_S2P_GREEDY`,
  `NS_S2P_TEMPERATURE`, `NS_S2P_TOP_P`, `NS_S2P_TOP_K`.
- **omnivoice** - OmniVoice from omnivoice.cpp's two GGUFs (the backbone and the Higgs Audio v2 codec; any of the
  release's F32 / BF16 / Q8_0 / Q4_K_M variants, the vocabulary in the backbone's file). The backbone (Qwen3-0.6B, 28
  layers) runs bidirectionally with no cache: each of the 32 steps is one pass over the conditional sequence (style
  and text tokens, a recording's codes, the target) and the unconditional one (the target alone) side by side - the
  products over all the rows, the attention each sequence on its own (the shared fused attention after the 8 key /
  value heads are laid beside the 16 query heads). Its matrices are expanded to half at load (the shared dequant), the
  residual stream float32. Its kernels (`kernels/audio/omnivoice`): the audio rows' embeddings (eight codebooks' rows
  summed), the grouped heads laid out for the attention, the step's scores (guided log-softmax, the best code and its
  log probability a position), GroupNorm a channel and ELU for the encoder; the products, norms, rotary positions,
  attention, GELU and Snake are the shared diffusion kernels, the convolutions the MiniMax Music engine's on oneDNN
  (float32). The unmasking (layer penalty, Gumbel noise on the positions, the schedule), the quantizer's nearest codes
  and upstream's pydub silence trimming run on the host. Per-request options: `NS_OV_SPEED`, `NS_OV_DURATION`,
  `NS_OV_SIGH_SECONDS`, `NS_OV_MIN_SECONDS`, `NS_OV_T_SHIFT`, `NS_OV_LAYER_PENALTY`, `NS_OV_POSITION_TEMPERATURE`, `NS_OV_DENOISE`, `NS_OV_POSTPROCESS`.
- **zonos3** - ZONOS3-Mini from Zyphra's own GGUFs (card zonos3-mini: the backbone with its Q4_0 experts kept in their
  blocks and read by the engine's expert products, the rest float32 on oneMKL; the keep2 decoder resident, the full one
  loaded on first use; the reference encoder, its SSL teacher and FuseAlign loaded for an encode / an edit and freed).
  Its kernels (`kernels/audio/zonos3/z3.cpp`) are nextcuda's port's 53 CUDA kernels rewritten in SYCL: embeddings,
  Full AttnRes scores and mixes, the gated DeltaNet's convolution, prep, scan (a sub-group a value row) and readout,
  small-head attention (causal / windowed / full / relative with BF16 rounding), the MoE router and Q4_0 experts (with
  the edit LoRA's terms), the decoder's lookups, convolutions, iSTFT and resampler, the speaker encoder's grouped
  convolutions and pooling, LACI's windowed attention, FuseAlign's table RoPE and col2im. Host code from nextcuda's
  crate (docs/ports/zonos3.md). Debug variables: `NS_Z3_ENC_F32`, `NS_Z3_ENC_DUMP`, `NS_Z3_EDIT_DUMP`.
- **voiceisolator** - Inworld's Voice Isolator from its released safetensors (cards voice-isolator, the two-sided
  64.0M checkpoint, and voice-isolator-realtime, the causal 58.2M one), float32 throughout as the reference runs off
  CUDA. Its kernels (`kernels/audio/voiceisolator/vi.cpp`): oneMKL's products (the 46 band encoders and decoder heads
  as one strided batch each, padded to the widest band; the time attention's scores and outputs a head at a time),
  layer norms (a band's own weights for the heads), rotary positions, the exclusive projection, a frame's 46-band
  attention in local memory, Mamba's depthwise convolution with SiLU and the selective scan (forward or reversed, the
  carried state in and out). The STFT, its inverse, the bounded correction, the chunks' crossfade and torchaudio's
  kaiser_best resampling are host code (float64 FFT). The realtime model renders a clip as the package's stream does:
  lanes of 6 s windows with 2 s crossfades, each lane's attention from empty and its time Mamba from the previous
  lane's state, the decoder's outputs blended and read the look-ahead later (docs/ports/voice-isolator.md). Options:
  `NS_VI_CHUNKS`, `NS_VI_THREADS`.
- **voxtraltts** - Voxtral 4B TTS 2603 from CrispASR's GGUF (q8_0 served, f16 for parity; F16 / Q8_0 / Q4_0 / Q4_K
  expanded to half at load; the Tekken vocabulary, the 20 preset voices and the codec in the file; the text embedding
  and the voices read from the file a row at a time). The backbone (Ministral 3B, adjacent-pair RoPE made rotate-half
  by reordering q / k rows at load) runs on the MiniMax Music engine's kernels (gemv, the half cache, attention: 4 query
  heads a key head) and Breeze TTS 2's table RoPE; the acoustic transformer's guided pair as one batch of six rows,
  its 7-step Euler ODE on the GPU (mm3's guided step); the codec's ALiBi window attention, whole-row q / k norm, causal
  padding and the flow's input rows are its own (`kernels/audio/voxtraltts`), its convolutions mm3's oneDNN ones, its
  layer-scaled residuals Qwen3-TTS's. Decoded in 375-frame chunks. Per-request option: `NS_VXT_STEPS` (`--opt-steps`,
  or a request's `steps`), `NS_VXT_ENROLLED` (a saved voice's fitted codes, set by the audio server for an enrolled
  voice). No clone from a recording, design or instructions: the open weights have no audio encoder; saved voices are
  enrolled by `nextsycl audio voice enroll` (experimental: their codes fitted through the decoder on the GPU,
  `audio/voxtraltts/src/enrol.rs` on the voxtraltts silo's `vxf.h` kernels; reference/voxtraltts/enroll.py the parity check).

- **YuE2** (`audio/yue2`; [ports/yue2.md](ports/yue2.md)): an AR-NAR Mixture-of-Transformers (28 layers of 2048) writing a
  score and semantic codes, then flow-matched latents, YuE2-Vae's 48 kHz stereo, SheetSage2 for a recording's score. Its
  kernels (`kernels/audio/yue2`): the Q8_0 decode product, the attention's inputs from a host rotary table, the decode's
  attention, the flow's fixed-order heads; the flow's attention is the shared flash kernel, the VAE MiniMax Music's
  convolutions and ACE-Step's snake. Its silo repacks the Q8_0 matrices (decode 3x, the same samples). Checked against upstream's dumps on the B65.

- **MOSS-SoundEffect** (`audio/mosssfx`, arch `mosssfx`; [ports/moss-soundeffect.md](ports/moss-soundeffect.md)): sound
  effects from a description - Qwen3-1.7B's normed last state of the prompt (half), a 1.3B Wan DiT (half: q / k reordered
  per head for their half-split rotary; both guidance branches one batch) over a 30 s DAC latent, the DAC decoder in
  float32 on its silo's oneDNN convolutions (a copy of ACE-Step's), torch's seeded CPU noise rebuilt. The DiT step on its
  silo (`dit.cpp`, the `Plan` in `dit.rs`): one q k v product, the GELU and gated residual adds as the products'
  oneDNN epilogues, the layer norms a sub-group a row, the q / k RMS norms and rotaries one pass, the self-attention on
  the flash kernel (`--opt-dit-kernels shared` / `--opt-attention batch`: the shared path; `--opt-dit-dtype int8`,
  `--opt-graph 1` options). Checked against upstream's pipeline (the whole clip rel 2.2-2.5e-3); B65 124 ms a step,
  13.3 s a clip (was 200 ms, 20.5 s).

- **Sophon-Realtime** (`audio/sophon`, arch `sophon-realtime`; [ports/sophon-realtime.md](ports/sophon-realtime.md)): a
  full-duplex voice conversation, the contract's `Conversation` (`AudioEngine::realtime` / `converse`), served as
  `/v1/realtime` (OpenAI Realtime's events, [api/realtime.md](api/realtime.md); glue/serve `realtime.rs`). The brain
  (DuplexJev: Qwen3-ASR's encoder and an Ultravox projector in float32 - `ear.rs` -, Qwen3-32B - `brain.rs`) and the
  talker (Qwen3-TTS-12Hz-1.7B fine-tuned: `talker.rs`, a copy of the Qwen3-TTS engine's without its silo, on mm3's
  kernels; `speak.rs` feeds it the reply as it is written). Its kernels (`kernels/audio/sophon`): the brain's matrices
  made on the card from the checkpoint's FP8 rows into q4 (4-bit codes with a half scale and offset every 32 weights,
  least-squares fitted) or q8, their decode product, their expansion to half for oneDNN's prompt products, attention
  against a half [position, heads x 128] cache (split over the keys for a few rows), the ear's convolution patches. A
  conversation (`duplex.rs`, the release's duplex.py): a 20 ms energy VAD, the turn question at the pauses, replies
  over the history with earlier turns as audio, barge-in, tool calls. Settings: `NS_SOPHON_BITS`, `NS_SOPHON_SPLIT`,
  `NS_SOPHON_CTX`, `NS_SOPHON_TALKER_INT8`, `NS_SOPHON_GREEDY`, `NS_SOPHON_TURN_CHECKS` / `_THRESHOLDS`.

- **Haru-4B** (`audio/haru`, arch `haru`; [ports/haru-4b.md](ports/haru-4b.md)): full-duplex spoken dialogue in
  lockstep - every 133 ms one frame of the user's audio in, one of its own out (silence included) - through the same
  `Conversation` and `/v1/realtime` with the lockstep extension (one long response, an audio delta a frame in; the
  character card as `nextsycl.card`). A position is the sum of the model's text token, its last audio latent and the
  user's, each latent through its projector; Qwen3.5-4B's text layers (`lm.rs`: 24 Gated DeltaNet layers - causal conv,
  the gated delta rule's [128 x 128] state a head, gated norm - and 8 gated attention layers over a half cache; a frame
  one row, a prompt 128 a pass on vv.h's tiled product) give the hidden state; its tied embedding the next text token (DRY, top-k 25, 0.7), the MeanFlow head
  (`head.rs`, one step) the next latent, the streaming codec (`codec.rs`: the VibeVoice engine's tokenizer code on its
  vv.h kernels) the frame's audio. Its kernels (`kernels/audio/haru`): the DeltaNet's convolution, recurrence and
  gated norm, attention's q / k norm with partial RoPE and cache store, the split attention and its gated merge; the
  products are vv.h's bfloat16 ones (the checkpoint's values). The safetensors are read as they are; 10.9 GiB on one
  card with an hour's context. Settings: `NS_HARU_CTX`, `NS_HARU_GUIDANCE`, `NS_HARU_TOP_K`, `NS_HARU_EOP_BIAS`,
  `NS_HARU_SPEAK_FIRST`, `NS_HARU_DRY`, `NS_HARU_PROFILE`, `NS_HARU_VOICE_CACHE` (`cache.rs`: a call's prompt - card and
  saved voice - kept on the host, so a repeat call starts at once).

## The 3D engines

- **hunyuan3d** - Hunyuan3D (Tencent) from its own files: 2mini-turbo (Tencent's DiT safetensors with its
  DINOv2-giant conditioner, the turbo ShapeVAE decoder) and 2.1 (Comfy-Org's single-file shape model; the paint
  model's PyTorch .bin checkpoints, read by offset through `nextsycl_gguf::pth`, and DINOv2-giant). Its kernels
  (`kernels/model3d/hunyuan3d`): layer norm with affine and modulation in one pass, per-head q / k norms in strided
  rows, the shape decoder's Fourier query embedding (of points or lattice indices), the MoE's routing, gather and
  scatter, GroupNorm, GEGLU, padding / concatenation / nearest upsampling for the UNet. The shared diffusion
  kernels do the linears, attention (self, batched, cross), convolutions and RoPE. CPU: marching cubes and the
  decimation (`crates/mesh`), the picture's preprocessing, the paint model's six views (a port of Tencent's
  rasterizer), UniPC, the bake and the inpainting. Settings: `NS_M3D_HY_TOKENS`, `NS_M3D_HY_DECODE`,
  `NS_M3D_HY_CHUNK`, `NS_M3D_HY_PAINT`, `NS_M3D_HY_PAINT_STEPS` (docs/environment.md).
- **animateanymesh** - AnimateAnyMesh from its PyTorch checkpoints, read without Python (`nextsycl_gguf::pth`, the
  RF checkpoint also holding SD 1.5's CLIP-L text tower), float32 throughout as the reference. Its kernels
  (`kernels/model3d/animateanymesh`): layer norms with two streams (the MMDiT's x and text tokens, each with its
  adaLN modulation), gated residual adds, GELU / GEGLU / quick GELU, dense attention with any row and head strides
  (the qkv packed per head, the sync blocks' two value streams), attention over a CSR of each vertex's mesh
  neighbours (the reference builds a dense N x N mask), farthest point sampling of the 256-d embeddings (the distances
  summed feature by feature, unfused, as pytorch3d; a launch a pick over the whole GPU, the pick an atomic max of each
  work-group's (distance bits, -row) key, in chunks of 256 the host waits on, checks for a cancel and reports; the
  one-work-group kernel kept as the reference), and the flow's guidance and midpoint steps; the linear layers are the
  shared kernels' float32 oneDNN product. Its silo runs 64-wide heads in one float32 pass (scores in registers) and
  the other attention as two oneDNN products and a softmax. Settings: `NS_M3D_AAM_TRAJ` (`--opt-traj`), `NS_M3D_AAM_PROFILE`.

- **unirig** - UniRig from its two Lightning checkpoints, read without Python (the skin one's optimizer state skipped),
  float32. Its kernels (`kernels/model3d/unirig`): layer norms, per-head norms (PTv3's q / k), GELU / ReLU, dense
  attention with any strides, a decode step's attention over a slot pool of keys and values shared by the beams,
  gathers and scatters (the curves' orders), the sparse convolutions' im2col over a neighbour table, the skin head's
  per-head bone attention and its input rows; the linear layers are the shared kernels' float32 oneDNN product. The
  host side: the skeleton grammar, transformers 4.51's beam search with sampling, the voxel prior (voxelization on
  rays, Dijkstra from each joint, threads), the serialization codes, reskinning. Its silo runs the attention as two
  oneDNN products. Settings: `NS_M3D_UNIRIG_BEAMS` (`--opt-beams`), `NS_M3D_UNIRIG_PROFILE`.
- **skintokens** - SkinTokens / TokenRig from its Lightning checkpoint (which carries the skin VAE), read without Python,
  float32. Its kernels (`kernels/model3d/skintokens`): layer and RMS norms, GELU / sigmoid, SwiGLU, Qwen3's per-head q / k
  norms with the rotary embedding (writing the keys and values to the beams' slot pool), grouped-query attention (dense,
  with any strides; and a decode step's over the slot pool), gathers; the linear layers are the shared kernels' float32
  oneDNN product. The host side: the sampler, the skeleton grammar and the skin phase's switch, transformers' beam search
  with sampling, the FSQ codes, the 8-nearest-sample carry to the vertices. Settings: `NS_M3D_SKINTOKENS_BEAMS`
  (`--opt-beams`), `NS_M3D_SKINTOKENS_SKIN_END` (`--opt-skin-end`).
- **rignet** - RigNet (GPLv3, its own crate) from the authors' trained_models.zip (the checkpoints inflated at load,
  the legacy torch format read by `nextsycl_gguf::pth`). Its networks on the GPU (`kernels/model3d/rignet`: EdgeConv
  gathers and max-aggregation, global pooling; eval BatchNorm as a per-channel affine after each ReLU), the geometry on
  the CPU.
  Settings: `NS_M3D_RIGNET_FACES`, `NS_M3D_RIGNET_BANDWIDTH`, `NS_M3D_RIGNET_THRESHOLD`.
- **trellis2** (`model3d/trellis2`, arch `trellis2` and `pixal3d`) - Microsoft's TRELLIS.2 and Tencent ARC's Pixal3D from
  Aero-Ex's GGUF flows and the fp16 decoders, stage by stage as Trellis2ImageTo3DPipeline: the object picture
  (`nextsycl-remover`'s `prepare`; Pixal3D squares it with a tenth to spare), DINOv3 ViT-L/16 (float32 linears, attention
  in half, the 2-D RoPE half-split through `nsd_rope`), the flow DiT every stage runs (30 blocks of 1536: shared +
  per-block adaLN; its own kernel for TRELLIS's per-head RMS norm with the interleaved 3-D RoPE; flash attention over
  every token; the picture's keys and values made once a stage, the unconditioned pass's cross-attention its value
  bias - exact, the keys all equal; Q8_0 expanded to half per product; float32 residual, float32-output products on
  oneDNN, `mm.cpp`), FlowEulerGuidanceIntervalSampler on the host, the structure decoder (dense conv3d as the sparse
  gather over the full grid, a 3-D pixel shuffle), the sparse decoders (host coordinate maps; children's neighbour maps
  derived from their parents'; the submanifold convolution a row-blocked 27-tap gather and a GEMM; the texture decoder
  replays the shape decoder's subdivisions), the cascade, then on the CPU the dual-grid mesh, `tools::orient`, vertex
  clustering to ~4x the budget, the quadric decimation, `tools::unwrap` and the bake (renormalized trilinear voxel
  samples at each texel, snapped to the decoded surface from two voxels outside). Pixal3D's blocks add `proj_linear`
  of DINOv3 patch features `grid_sample`d at each voxel's projection (`pixal.rs`: a manual field of view; NAF's half
  taken as the low-res samples unless `--opt-naf`: `naf.rs`, NAF's encoder and its neighbourhood attention at the
  sampled points only; `--opt-fov auto`: MoGe-2, `moge.rs`; `--opt-multiview`: the `_mv` flows, each view's features
  averaged; resolution 1536: Pixal3D's own cascade re-quantization). Each stage loads its model and drops it after (`NS_M3D_T2_RESIDENT=1` keeps them);
  a stage refuses to start when the card has less than its need plus 1.5 GiB free. `NS_M3D_T2_PROFILE=1`: stage times,
  the DiT's parts, the card's peak. Checked against `reference/trellis2/ref.py` / `reference/pixal3d/ref.py`: every
  stage rel <= 6e-4 on the reference's inputs (the guided samplers' 12 steps 5.8e-3); B70: the 1024 cascade 80 s
  (9.1 GiB peak), 512 21 s, Pixal3D 45 s.
- **budget3d** (`model3d/budget3d`, arch `budget3d-idol`) - BudgetAny's Budget3D-Idol and -Turbo (fine-tunes of Sperid
  Labs' Idol): one picture to **3D Gaussian splats** (`Model3dEngine::splat`, `nextsycl_model3d::Splats`, a 3DGS PLY)
  at a token budget. Idol's framing (BiRefNet, `nextsycl-remover`), DINOv3 ViT-H+/16 and the FLUX.2 VAE encoder (both
  gated: named by `NS_M3D_B3D_DINO` / `NS_M3D_B3D_VAE`, the cards' local parts), Idol's flow transformer (24 joint
  blocks of 1024 over [latent | picture | camera], learned RePo rotary positions, the guided branches in one batch)
  run on Budget3D's token layout (merged octree cells and cubes, refined back to every point after the head), Idol-
  turbo's phase LoRAs merged at load, then Idol's octree anchor decoder and Gaussian decoder. Its kernels
  (`kernels/model3d/budget3d`): per-sequence modulated layer norm and gated adds, RePo's rotation with the per-head RMS
  norm, the refiners' small attention, the token gathers, the ScaleMixer, the VAE's group norm; the shared diffusion
  kernels do the linears and attention. Checked against `reference/budget3d/ref.py` (and `encoders.py` for the picture
  side) stage by stage (docs/ports/budget3d-idol.md has the numbers). Settings: `NS_M3D_B3D_RESIDENT`,
  `NS_M3D_B3D_PROFILE`; per request `--opt-budget`, `--opt-gaussians`, `--opt-mode`.
- **direct3d** (`model3d/direct3d`, arch `direct3d-v3`) builds a coarse shape with VecShape when a request
  has no mesh. Its DINOv2 encoder and field decoder use dense attention. A uniform grid defaults to 160 cells
  per axis (`vecshape-cells`, 64–512). The default sampler uses 4096 latents, 50 steps and guidance 5.
  DINOv3 layers 4, 8, 16 and 32 condition the 512, 1024 and 1536 sparse refinement stages. The default
  cascade ends at 1024 with 15 steps and guidance 4 per stage. `mode=single` runs just one stage.
  Normal and shifted windows each use half the heads. Each head is padded from 96 to 128 with the query
  scale adjusted for oneDNN. The pixel decoder processes slabs of at most 1024 patches. The stage weights
  are released between passes. Version 1.1 adds a 1024 albedo pass (15 steps, guidance 2) and GLB baking.
  The CLI injects the optional research editor as a callback. It streams Qwen3-VL encoder matrices, runs
  the existing Qwen image kernels on the same queue and drops the editor before DINOv3. The 3D crate
  depends on the model3d contract and shared crates. Its denoiser requests deterministic oneDNN matrix
  products and keeps up to 64 primitives per context, draining the queue before eviction. This avoids
  changing the shared diffusion path. On an Arc Pro B70 the 512-patch 1.1 shape check sustained
  8,467 conditioned and 8,501 zero-context patches/s, including pixel decoding and readback.
  See [settings and measurements](direct3d/README.md).
- **hi3d** (`model3d/hi3d`, arch `hi3d`) - Hi3D v1.0 (built on Sparc3D): a coarse mesh and a picture of the same object
  to a high-resolution geometry-only mesh (`Abilities::refine`: `generate` with `MeshRequest::mesh`; the front door's
  `model3d.refine`, which makes the coarse mesh first with a generator when none is given). The picture framed as
  `prepare_image` does, DINOv2-large at 756 px and CLIP ViT-L/14's pooled embedding (L2-normed, side by side: 2,917 x
  2,048); the mesh's surface voxels (the Triton voxelizer's separating-axis test on the CPU, shrunk 5 % at a time to the
  pass's budget); per pass (64 -> 512, 128 -> 1024, 192 -> 1536) 25 Heun updates of the 1.8B sparse flow transformer
  (submanifold-conv I/O stages around 24 blocks of 2112 on the downsampled voxels, rotary positions then QK RMS norm,
  guidance against the zero condition from sigma 0.7) and the self-pruning PTv3 decoder (group norms over all voxels,
  window attention along z-order at the latent level, three occupancy-pruned doublings, children's neighbour maps from
  their parents'); FlexiCubes and ear-clipped holes on the CPU; components, decimation, unit radius. Its kernels
  (`kernels/model3d/hi3d`; silo `kernels/model3d/hi3d/silo`: fused products, sub-group layer norms): the gathers, the
  paired downsample's mean, PointGroupNorm, window attention, the rope-then-RMS q / k, heads padded to 128 for the
  flash kernel. Checked against `reference/hi3d/ref.py` stage by stage (docs/ports/hi3d.md). Settings:
  `NS_M3D_HI3D_RESIDENT`, `NS_M3D_HI3D_PROFILE`; per request `--opt-euler`.

## The model registry

`nextsycl models` (`glue/models`) keeps what a machine serves: an entry's id, kind, files, GPUs, contexts and engine
settings, so an engine's settings are given once, at `models add --set`, and `nextsycl llm start <id>` applies them.
[registry.md](registry.md) has the commands. Where an entry's files live is the registry's business too:
`nextsycl_serve::drives` (the front door's Drives panel, `system.move`, `nextsycl models move`) copies a model's files
to another drive (with the sidecars its model card lists - files its engine finds beside the model by convention), checks them, repoints the entry and removes the old files that no other entry names. The front door loads nothing on the cards a GPU run holds (`NS_GPU_LOCK`, `cards_taken`; below) and plans placement with the memory every process holds (the root sampler's gpustat file).

### Run statistics

The front door keeps the last 100 runs of every model in one SQLite file, `statistics.db` beside serve.json (the
registry's state; `glue/serve/src/home/stats.rs`, CONTRIBUTING rule 9), so the page can chart what a model's work
takes and an outlier can be explained by what else the box was doing.

| column | what |
|---|---|
| `id` | the row |
| `at` | the run's end, UTC Unix seconds |
| `started` | when it was sent to its server (a chat: when the chat server took it; a clip: its end less its whole time) |
| `model_id`, `kind`, `method` | the model, its kind, the method or route (`image.generate`, `/v1/chat/completions`, `llm.chat`, `video.generate` ...); indexed `(model_id, at)` |
| `schema` | the metrics' version (1); raised when what a kind tracks changes - old rows stay as they were and read |
| `metrics` | JSON, by kind (below) |
| `system` | JSON: the box at the run - `jobs` {`running`: [{kind, model}] (the run's own taken out), `queued`}, `loaded` (the other models on the cards), `gpus` [{gpu, busy_pct, vram_used_mb, vram_total_mb, models}], `mem_avail_mb`, `load` [1, 5, 15 min], `cpus`, `at`, `samples`; null when no sample was of its time (a run read in long after it ended) |

Metrics by kind (schema 1):

- **llm** (every chat, whichever way it came - llm.chat, `/v1/chat/completions`, the switcher and Open WebUI, a chat
  describer - read from the chat server's own request log every 10 s): `prompt_tokens`, `reused` (the prompt cache's),
  `prompt_read`, `pp_tok_s`, `tg_tok_s`, `generated`, `ttft_s` (start to first token), `context_tokens`, `read_s`,
  `generate_s`, `drafts_accepted`, `energy_j`.
- **image** (and OCR, describe on an image server, upscale, vectorize, background removal - the door's
  `finish_request`): `seconds`, `width`, `height`, `n`, `megapixels`, `megapixels_total`, `steps`, `s_per_mp`
  (`s_per_frame` for an upscaled clip), the server's `tokens` / `tok_s` where it gives them.
- **video** (each clip the studio made, read from its records): `seconds` (its whole time, the engine's load in it),
  `video_s`, `frames`, `width`, `height`, `resolution`, `megapixels` (a frame), `s_per_frame`, `s_per_video_s`,
  `steps`, `engine` (the denoiser's quantization).
- **audio**: `took_s`, `audio_s`, `realtime` (audio_s / took_s), `steps`.
- **model3d**: `took_s`, the request's `resolution` / `octree_resolution` / `steps` / `faces` when it gives them.
- every door run also `run_s` and `wait_s`.

The system snapshot is sampled every 2 s with the cards (`Home::activity`, a ring of 40 minutes) and a run takes the
sample nearest its middle. Writes never slow or fail a request: a run goes over a bounded channel to one recorder
thread that owns the file in WAL mode (a full channel drops the run, said in the log; a failed write is logged).
Each insert prunes that model to its last 100. **No identifiable data** is stored: the extractors read named numeric
fields only - never a prompt or text, a file name or URL, an upload or voice name, a seed, a request id, label,
project or batch, an address, a token or a client's name (`nothing_identifiable_is_stored` plants each in every
source and finds none in the file).

`system.stats {model, limit}` answers a model's runs newest first, each with `outlier` and `why` (contention in its
snapshot - other jobs running, MemAvailable under 4 GiB, the load over the CPUs - or its chart's figure more than 2x
off the model's median), and the chart its kind is read with (`chart`: x, the y series, which way is better). System
rows carry `stats_runs`; the page shows a graph icon beside a model only when it is above 0. They also carry `speed`:
the medians of the kind's figure over the model's kept runs (llm tg then pp, image seconds a megapixel, video seconds a
frame, audio the real-time factor, 3D seconds a run; a model whose runs lack the figure falls back to the time a run),
every model's read from the file in one read-only pass at most every 30 s - the page shows it above the model's name
beside its release day and sorts a kind by it (wfe/home/src/components/Sort.tsx). The chart is hand-drawn
SVG: llm pp and tg (one chart each) against the prompt's length, image seconds against megapixels, video seconds a
frame by resolution, audio the real-time factor and 3D the time run by run; outliers are rings with the snapshot in
their tooltip. Comparing: the graph icon of another model of the same kind adds it to the open chart as a series of
its own (a colour a model, each with its x); a model of another kind starts a new chart.

### The GPU run lock

GPU work the front door does not manage (a test, a benchmark, a build) holds the lock file `NS_GPU_LOCK`
(/tmp/ds2run.lock, `flock`) while it runs. The front door only reads it (/proc/locks: the holder's pid), never takes it.

- **Naming the cards.** Once it holds the lock, a run writes the side file beside it, `<lock>.cards`
  (/tmp/ds2run.cards), as `{"pid": P, "gpus": [1]}` - P the lock holder's pid as /proc/locks shows it (for `flock -w N 9`
  that is the `flock` process's, so the writer reads it from /proc/locks), written to a temporary name and renamed.
  hardac1's `~/src/gpu-lock.sh` (`gpu_lock GPUS`) does this.
- **What it takes.** The named cards only: no model loads there; a model with another card of its loads on that one;
  a model whose one copy spans a named card (Sophon: `gpus: 0,1`, `spans: true`) and a chat model spread over one do
  not load. A request that cannot load is refused 503 `cards_taken` (retryable, retry_after_s; /v1 Retry-After), a job
  waits (`stage: cards_taken`). What is loaded keeps answering on every card. The video queue still pauses while any card
  is taken.
- **The safe default.** A holder with no side file, a side file naming another pid (a stale one: a run that ended or
  crashed), no card, or one that does not parse: every card is taken. The old runners that only flock keep the whole box.
- **No card left blocked by a crash.** The side file counts only while a holder with its pid holds the lock; the lock
  goes when the holder's process ends, so a file left behind means nothing.
- **What system.busy says.** `cards_taken` is the sentence only when EVERY card is taken (the box loads nothing: a
  platform routes around it); `cards_taken_gpus` lists the taken cards (empty: none); each `cards[]` row has `taken`
  (the sentence, or null). `system.state` carries `cards_taken` and `cards_taken_gpus` too. The feature flag is
  `cards_taken.gpus`.
- **A run never waits for the front door while it holds the lock** (it loads nothing on the run's cards meanwhile, so
  work for them waits forever). Under the lock, a helper yields (exit 75) when a job waits with `stage: cards_taken`
  or, for a run that named no cards, whenever the box is busy.


Since 2026-11-17 a run on some cards holds each card's own lock beside the box's, `/tmp/ds2run.gpuN.lock`
(`gpulock::card_file`; gpu-lock.sh takes them in card order on fds 20+N): the front door takes exactly those cards, and two
runs on two cards go side by side. The box's lock (a run that names no card, or an old flock-only runner) still takes
every card, and a run on some cards waits for it.

Since 2026-11-18 a hung run frees its cards on its own. gpu-lock.sh's `gpu_lock GPUS [WAIT_S] [MAX_HOLD_S]` writes a deadline beside each lock it takes (`/tmp/ds2run.deadline`, `/tmp/ds2run.gpuN.deadline`: pid, deadline, `GPU_LOCK_OWNER`, cwd), MAX_HOLD_S (default 3 h) on. The host's user timer `gpu-lock-watchdog.timer` runs `~/src/gpu-lock-watchdog.py` every minute. For a lock past its deadline, it stops every process that has the lock open: SIGTERM, then SIGKILL 60 s later, plus `podman stop` for a named `podman run`. It never stops the front door's or the studio's processes or containers. A lock held with no deadline (an old flock-only runner) is only logged after 8 h. Log: `~/src/gpu-lock-watchdog.log`. Still wrap the run itself in `timeout --kill-after=60 <limit>`; the watchdog is the backstop.

## What stays shared on purpose

- **One kernel library a kind**, not one an engine: one toolchain run builds them all, and an engine's code reaches
  only the processes of its kind.
- **The expert-store and pipeline ideas** are not a shared library yet: GLM's are tuned to its shapes. When a second
  MoE engine wants the same, factor what both actually share - not before.
