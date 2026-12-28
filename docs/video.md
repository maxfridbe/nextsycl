# Video

[← nextsycl](../README.md)

MiniMax H3's engine, daemon, studio and tools (the sycl-h3 studio) as `nextsycl video`. A second engine,
**HunyuanVideo-1.5** (`video/hunyuanvideo15`: silent 480p text to video and image to video, 5 s clips; cards
`hunyuanvideo-1.5-480p-t2v-distilled-q8`, `-480p-t2v-q8`, `-480p-i2v-step-distilled-q8`), runs behind the same daemon
and studio: added to `NS_VIDEO_ENGINES`, `video.generate` takes it as `engine: "HV15"` / `"HV15-CFG"` / `"HV15-I2V"`
(docs/ports/hunyuanvideo15.md). **MovieRoll** (cards `movieroll-distilled-t2v-q8`, `-i2v-q8`, `movieroll-base-t2v-q8`: films by rolling
diffusion - a minute from one prompt, any length from video.roll's events on HunyuanVideo-1.5's engine) runs behind them too - video.generate as engine `MR` / `MR-I2V` / `MR-BASE` (the
prompt as its events), and video.roll / video.rollAppend / video.rollEnd for a film steered while it runs and watchable
as it is made (an HLS playlist beside the clip) (docs/ports/movieroll.md).
**pi-H3** (cards `minimax-h3-pi-2step`, `-4step`, and `-2step-vae`, `-4step-vae`: Lakonik's 2- and 4-step adapters of
H3's FL2VA model, the DWD ones making the frames from the denoiser without the VAE decoder) is the H3 engine with an
`adapter` file - video.generate as engine `PI2` / `PI4` / `PI2-VAE` / `PI4-VAE`: a prompt, a first and a last frame,
sound; **no reference pictures (ref2va)** (docs/ports/pi-h3.md).

**[SAM 3.1](../reference/sam31/README.md)** (card `sam3.1-interactive`) runs `segment`, `track` and `session` jobs.
It returns object IDs and masks for inline images or sequences. The [prompt guide](../model-cards/guides/sam31.md)
includes examples for the CLI. The standalone client can also decode local movies with FFmpeg.

```sh
nextsycl models pull minimax-h3 [--dir DIR] [--from DIR]      # --from: adopt copies already on the machine
nextsycl video start [--model ID] [--engine ID]... [--gpu N ...] [--shared-gpu N ...]   # the daemon, in its container
nextsycl video serve [--bind ADDR] [--port N]                   # the studio: H3's web front end and clip queue (HTTPS: port + 1)
nextsycl video job generate --prompt "..." --width 768 --height 576 --seconds 5 --steps 8 --out DIR/clip.mp4 [-f]
nextsycl video ps [-a] | inspect ID | cancel ID... | rm ID... | status | gpus | unload [--gpu N] | logs [--web]
nextsycl video speech FILE --character NAME | scene SCENE.json | join PREFIX | speechpct CLIP... | plan measure
nextsycl video job <kind> ... --here                            # a job in this process (load, run, exit)
nextsycl video stop [--web | --all]
```

- **The engine** (`video/h3`, the `VideoEngine` contract; its code is the foundation crate `crates/h3`, which P-H3-Image's image engine runs too): H3's h3-core, its jobs (generate, encode, decode,
  denoise, check-block, bench-blocks) and mp4 writer, on the diffusion kernels of `libnextsycl-video.so` (H3's under
  the `nsd_` prefix; SageAttention from `libnextsycl-flash.so`). Its options: `nextsycl video engines`.
- **The daemon** (`glue/serve` video::daemon): H3's queue, one worker process a GPU slot (it loads on the first
  job, unloads after `NS_VIDEO_IDLE`), the card lock and the front end's model switch for a GPU shared with chat.
- **The studio** (`video serve`, a host process): H3's front end (`wfe/video`, TSX on snabbdom) and its legacy API,
  the clip queue, projects, scenes, films, the language-model switch (`NS_VIDEO_LLM_MODES`). HTTPS beside its port
  (`video studio --listen 0.0.0.0:8090` also answers https on 8091; `--https-port N` or `NS_VIDEO_HTTPS_PORT`, 0: off):
  the same routes, for a browser elsewhere (the microphone needs https). Its self-signed certificate is kept in
  `<--dir>/tls/` (cert.pem, key.pem 0600; `NS_VIDEO_STUDIO_DIR/tls` under `video serve`), made once and again only
  when missing, unreadable, near its end or no longer naming this host, as the front door's (docs/host-services.md
  "HTTPS"); `GET /cert.pem` on both ports. `video serve` gives it its port + 1 unless another service has that port
  (its default 8095 + 1 is the second image server's 8096: then none, said).
- **Samplers**: a job's `sampler` and `schedule` take ComfyUI's names (`--sampler euler_ancestral`, `dpmpp_2m`,
  `uni_pc` ...; the same 29 samplers and 10 schedules as the image engine); without them, Euler on H3's own shifted
  schedule. The studio's Create form has both. A 3 s 768x576 clip, 8 steps on the B70 takes 46-52 s with euler,
  euler_ancestral or dpmpp_2m alike (one model call a step; heun-type samplers take two or three).
- Settings: `NS_VIDEO_MODEL`, `NS_VIDEO_ENGINES`, `NS_VIDEO_OUT`, `NS_VIDEO_GPUS`, `NS_VIDEO_SHARED_GPUS`,
  `NS_VIDEO_IDLE`, `NS_VIDEO_GPU_LOCK`, `NS_VIDEO_LLM_SWITCHER`, `NS_VIDEO_MODELS_DIR` (seen as /models: H3's paths
  in scene files, the pixel upscalers), `NS_VIDEO_LISTEN` / `_PORT`, `NS_VIDEO_STUDIO_DIR`, `NS_VIDEO_LLM_MODES`,
  `NS_VIDEO_TEMPLATES`, `NS_VIDEO_CHARACTERS` (`docs/video/characters.example.json`).
- Checked against H3's own `h3d` on the B70, the same clip: the latents differ from H3's by as much as two H3 runs
  differ from each other (cosine 0.996 - H3 is not bit-reproducible run to run), the frames the same scene; 8.0 s a
  denoising step either way at 896x672, 4.5 s (19,191 tokens).

What a clip can be made from (ComfyUI's H3 nodes, each checked against them where noted):

| Mode | How | Keys (job spec; the studio's form has each) |
|---|---|---|
| text to video+audio | the prompt | `prompt` |
| image to video, first / last frame, both | keyframes pinned at frame 0 / the last frame; their pictures shown to the text encoder too (`<Picture i>`, as ComfyUI's image-to-video node) | `first_frame`, `last_frame`, `te_pictures` |
| motion guide, clip continuation | a clip's last frames (22) anchored as one moving keyframe, its sound tail - how a film carries on; the last latent of the clip before (jumps in exposure: chain a PNG) | `guide_clip`, `first_audio`, `first_latent` |
| several guides, a pose mid-clip | `guide_clip` comma-separated, each `<clip or picture>[:frames[:at]]`: e.g. `prev:22:0,anchor.png:1:120` carries the last clip on and puts the anchor's pose at frame 120, so the picture flows into it and away from it instead of snapping to a `last_frame`. A picture guide is one frame (pose, no motion) and takes `exposure_ref`'s gain as `first_frame` / `last_frame` do; a moving guide does not. Feature `video.multi_guide` | `guide_clip` |
| references (Ref2VA) | up to 9 pictures, 3 clips (their sound too) and 3 sounds named `<Picture i>`, `<Video k>`, `<Audio j>` in the prompt; the Ref2VA denoiser (`minimax-h3-ref2va`). The 32B text encoder's vision tower (`visual.*`, range-fetched from the bf16 file) runs from crates/qwen3vl - checked against ComfyUI: cosine 0.99994 | `ref_images`, `ref_videos`, `ref_audio`, `ref_image_size` |
| effects | Comfy-Org's ten embeddings: `embedding:minimaxh3_bullet_time` in the prompt (ComfyUI's splitting; cosine 0.999999) | `embeddings` (from the model's roles) |
| ControlNet (Fun ControlNet-Union 2.0) | a control video - canny, depth, HED, MLSD or pose frames, made beforehand - the clip follows. `video.control` makes one from any clip (nextcuda's shapes): canny edges or gray on the CPU (the studio), depth with Depth Anything V2 Small (an image-queue job; `model-cards/guides/depth.md`); its answer's `name` is what `control_video` takes | `control_video`, `control_strength`, `control_start`, `control_end`; with `ref_images` / `ref_videos` too on Ref2VA (feature `video.control.refs`; not pi-H3 or MPEG) |
| video inpainting | a mask (white: regenerate; a picture or a video) over a source video, through the same ControlNet | `control_mask`, `control_source` |
| regenerate a stretch / box, extend | a clip's latents kept outside the seconds and box asked for | `source`, `regen`, `regen_box` |
| a 768p draft at 2560x1440 (Open-H3-Regenerate-2K-IC) | the draft as `<Video 1>` on the Ref2VA denoiser + HyperFlow 8-step + LMS Sharp + the IC LoRA, 3 steps from the upscaled draft; its sound kept (the `regen2k` job, the `minimax-h3-regen2k-ic` model; docs/ports/open-h3-regenerate-2k.md) | `regen2k`, `regen_sampler`, `regen_resolution`, `sharp` |
| text, first / last frame to video+audio in 2 or 4 steps (pi-H3) | Lakonik's pi-Flow adapters merged into the int8 FL2VA denoiser; the DWD cards' frames from the denoiser's last hidden states (no VAE decode); not ref2va (the `minimax-h3-pi-*` models; docs/ports/pi-h3.md) | the model id (engine `PI2`, `PI4`, `PI2-VAE`, `PI4-VAE`); `first_frame`, `last_frame` |
| reference shots in 2 or 4 steps (pi-H3 over Ref2VA, EXPERIMENTAL) | the same adapters over the Ref2VA denoiser: fast drafts of reference shots - the subject holds, the camera, place pictures and carried guides drift; no ControlNet or masks (`minimax-h3-pi-4step-ref2va`, `-2step-ref2va`) | the model id (engine `PI4-REF2VA`, `PI2-REF2VA`); `ref_images`, `ref_videos`, `ref_audios`, `first_frame`, `last_frame` |
| text to video+audio on two tracks (MPEG-Diffusion) | 16 of 20 steps at half resolution, then full-resolution tokens on the region a head on block 25 picks (people, faces), the rest the half-res track enlarged; ~2x faster at 1344x768 on the B70 (3 s: 216.6 s -> 100-111 s; 6 s: 577.7 s -> 220-237 s, sampling + decode), the region softer than a full-res render (the `minimax-h3-mpeg` model; docs/ports/mpeg-diffusion.md) | the model id; `mpeg: false` runs it at full resolution |
| blocks 15-34 on a shared + 8 routed experts (Agnes-AI's MoE conversion, Winnougan's int8 experts files) | each token runs 9,216 of the dense MLP's 14,336 neurons in those blocks; exact to the node pack's MoE (every token's expert the reference's), a different model from dense (velocity cosine 0.97), a step ~1-1.6% faster from 15k tokens up and slower on short clips, the experts (16.9 GB) in pinned host memory (the `minimax-h3-moe` / `minimax-h3-ref2va-moe` models; docs/ports/h3-moe.md) | the model id; `--opt-moe 0` the dense MLP |
| a smaller text encoder in the 32B's place (text-only prompts) | Qwen3.5 0.8B-9B / Qwen3.8-27B (any of six quantizations) through ComfyUI-H3-Text-Encoders' Plato's Keys: LoRA keys per-token cosine 0.92-0.95 to the 32B, ridge 0.85-0.88; saves the 32B's 14.4 GiB pinned host copy, not card memory (the 32B streams through ~1.1 GiB); `auto` takes the 32B when it fits, else the closest stand-in that does (docs/ports/h3-platos-key.md) | `te_key`, `te_donor`, `te_quant` |

![the video studio](screenshots/video-studio.webp)
