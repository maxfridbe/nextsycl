## video.control: control videos for the H3 Fun ControlNet (canny, gray, Depth Anything V2 Small)

Goal: level with nextcuda's `video.control` (a control video made from a source clip) and `video.generate`'s
`control_video` taking it, with nextcuda's shapes exactly (its glue/serve/src/home/spec.rs, methods.rs, control.rs and
video/studio/control.rs at a9e3e43, 47850b2, f0fc4b9, aff685a, b315f61, read from github.com/maxfridbe/nextcuda).

### What was already here

The H3 Fun ControlNet-Union 2.0 and the inpaint mode (crates/h3 `control.rs`, `jobs.rs` `clip_control_hint`), the job
keys and `video.generate`'s `control_video`, `control_mask`, `control_source`, `control_strength`, `control_start`,
`control_end` (ported 2026-10-09 with every ComfyUI H3 mode), the `controlnet` role on the INT8 / Q6_K / Q4_K_M cards.

### What was added

- **`video.control`** (methods.rs `VideoControlReq`, spec.rs answer and errors - nextcuda's): `file` (a clip in the
  clips directory), `control` (canny, gray, depth; pose refused 400), `model` (depth), `width` / `height` (256-1344,
  multiples of 32; none: the source's aspect at about 768 x 576), `frames` (17k + 5, 22-362; none: the most the source
  has from `start_s`), `start_s`, `low` / `high` / `normalize` (canny); the job fields for depth (`wait`, `label`,
  `reentrant_id` ...) and nextsycl's `rsvp_s` / `max_willing_to_wait_s`. The answer: `name`
  (`ref_<unix>_<stem>-<control>.mp4`, what `control_video` takes), `file` (its URL), `control`, `width`, `height`,
  `frames`, `fps`, `seconds`, `source_frames`, `source_seconds`, `start_s`, `low`, `high`, `took_s`, `levels` (canny),
  and for depth `model`, `range`, `frame_seconds`, `job`.
- **canny and gray** on the CPU in the studio (glue/serve/src/video/studio/control.rs, nextcuda's file: OpenCV's Canny
  with its L2 gradient and hysteresis, BT.601 luma; the clip read at 24 fps from `start_s`, scaled to cover and cut in
  the middle, a short source's last frame held). ffmpeg through `video::media::tool`: hardac1's ffmpeg-free cannot
  decode H.264, so the host side runs the video daemon's container's.
- **depth**: an image-queue job (`jobs::runs_as_job`, `kind_of_method` image) like video.upscale. The front door
  (home/control.rs) picks the depth model (capability `depth`, 409 when none is enabled), checks the source and
  settings at submit, and sends the image server POST /v1/videos/depth {path, name, width, height, frames, start_s}; the
  server reads every frame, the engine estimates its depth, `make_depth` keeps them in 16 bits and writes the clip
  scaled by one range (0.5th-99.5th percentile of all frames' values, near bright). The image container sees the clips
  read-only: it writes the video into its own output directory and the front door moves it beside the clips.
- Features `video.control`, `video.control.canny`, `video.control.gray` always; `video.control.depth` only while a
  depth model is enabled (nextcuda b315f61).
- **Depth Anything V2 Small** (image/depthanything, card `depth-anything-v2-small`, Apache-2.0; docs/architecture.md
  has the engine). Its attention is float32 products in its silo (see there for the speed story).

### Checks

- **Parity** (`nextsycl image depth --check`, reference/depthanything/ref.py: transformers 5.19 on the CPU, float32,
  run with `python -I` from its own directory on hardac1): six frames of two H3 clips - three 2560 x 1440 frames
  (924 x 518 into the network), two 864 x 480 (938 x 518), one 896 x 512 control canvas (910 x 518), on the B65. The
  input identical; embeddings 4.8e-8 relative; the four taps 2.7e-6; the last fusion 1.6e-6; the head's output 1.5e-6
  (largest 1.96e-4 absolute); the depth at the picture's size 1.7e-6 relative, at most 2.2e-4 absolute on maps of
  0-5.4 to 0.36-7.6 (about 4e-5 of the range); the 8-bit map (own min-max) equal on 99.993 % of pixels or more, at
  most 1 apart. (The shared kernel's attention, tried: 73 ms a pass but 1.4e-4 relative, 9.7e-3 absolute - kept out.)
- **Speed** (B65, `NS_PROFILE=1`): 1.44 s a picture as first written (the per-query attention 46 ms a layer, and
  slice copies on the card of 160 ms each); the taps now views, the attention as products: ~0.10 s (backbone ~58 ms,
  neck and head ~42 ms).
- **The clip path**: the image server's POST /v1/videos/depth (the build copy's server, B65) on an 864 x 480 H3 clip from
  1 s, 768 x 448 x 73 frames: 7.5 s (0.099 s a frame), range 0.303-6.803 (the same as with the first, slower kernels).
- **End to end** (B65, the build copy, `video job generate --here`, minimax-h3 INT8, 768 x 448, 2 s, seed 1234, "a stone
  temple courtyard at dusk ..."): with that depth video as `control_video` (strength 1; the ten control blocks loaded in
  5.1 s) the clip took 91 s, without it 60 s. Each clip's own depth (the same route) against the control's, Pearson
  over 56 frames at 192 x 112: **0.870** with the control (frames 0.85-0.88), **0.235** without - the clip follows the
  depth.
- Not run on hardac1: canny and gray through the front door and the studio (their ffmpeg is the video daemon's
  container's there); the unit tests run them through a local ffmpeg.
- **Tests**: glue/serve/tests/front_door.rs `video_control_depth_needs_a_depth_model_and_is_an_image_job` (409 without
  a depth model, depth absent from the features, 400 for a model that does not estimate depth, the source and settings
  checked at submit, 404 for a missing clip; with one: the feature listed and a job of the image queue; the model's
  capabilities and methods), home/control.rs unit tests, studio control.rs's (canny, gray, the depth clip through
  ffmpeg with a stand-in estimator, a cancel).

## video.control.refs: reference pictures and a control video in one clip (Ref2VA + ControlNet)

Goal (2026-12-05): nextcuda's H3 clip runs `clip_refs` and `clip_control_hint` together; here the studio refused
(`"references and control do not mix"`). A platform shot hit it (h3_20261205_122430: a depth control video of a
lighthouse shot, three reference pictures - a dry-stone wall, a white lighthouse with a red band at dawn, a figure on a
cliff edge - that never reached the clip; it ran on INT8 and came out a grey stone tower under a midday sky).

### What changed

- **Engine** (crates/h3): the ControlNet runs on the Ref2VA denoiser as on the plain one (same ten blocks after layers
  0, 5 ... 45, the same strength and start / end window). Ref2VA packs the references between the keyframes and the
  targets (layout.rs: text, keyframes, references, audio, video); in the control stream their rows get zero hints,
  like a keyframe's, and the residuals go to every row but the audio ones - the references' rows too, as ComfyUI's
  patch and nextcuda place them (`Control::on_refs`, the job's `control_on_refs`, default true; false keeps them off
  the references, an A/B). The control blocks read **FL2VA's timestep curve** under Ref2VA (`Control::curve`, the
  job's `control_curve`: a checkpoint whose `adaln_t_table` is read; the Ref2VA cards' `control-curve` role names the
  FL2VA int8 denoiser, 32 KB of it is read). The patch was trained beside FL2VA, whose curve Ref2VA's differs from by
  ~2% (cos 0.99985) - the same thing pi-H3 over Ref2VA needed (`H3_PI_CURVE`).
- **Cards**: minimax-h3-ref2va and minimax-h3-ref2va-moe gain the `controlnet` and `control-curve` roles (registered
  entries get them with `nextsycl models refresh <id>`).
- **Studio / API**: REF2VA and REF2VA-MOE take `control_video`, `control_mask`, `control_source`,
  `control_strength`, `control_start`, `control_end` beside `ref_images` / `ref_videos` (video.engines.list: under
  `takes`, nothing under `not`); refs + control picks REF2VA (REF2VA-MOE when asked) instead of the 400. pi-H3 over
  Ref2VA (PI2-REF2VA, PI4-REF2VA) and MPEG still refuse control. Feature `video.control.refs`; the Ref2VA models'
  capabilities now include `controlnet` and `inpaint`. REF2VA-MOE runs the same code path (the experts are inside the
  denoiser's blocks, the control blocks are their own), not run on a GPU with control. `control_mask` with references
  goes the same way (its hint channels), not run on a GPU either.

### The shot, A/B (B70, a build copy, `video job generate --here`, minimax-h3-ref2va, 832 x 480, 8 s, 20 steps, seed 1180912046)

The platform's prompt and three references, its depth control video. Contact sheets (frames 12, 48, 84, 120, 156,
187) in /var/mnt/4TBSSD/refctl-work/sheet-*.png on hardac1; each clip ~360-380 s (control adds ~25 s to ~335).

| run | control | placement / curve | layout follows the depth video | look follows the references |
|---|---|---|---|---|
| INT8 (the platform's) | 1.0, 0-1 | no references | yes, closely | no references sent: grey stone tower, midday blue sky |
| C | none | - | no (wall, sun, camera tilts to an empty sky) | yes: lichen wall, white + red lighthouse, dawn sun |
| A | 0.7, 0-0.55 | refs kept off, Ref2VA curve | no (camera pans along wall and cliffs; lighthouse small at the end) | wall and lighthouse yes; light overcast, not dawn |
| B | 1.0, 0-1 | refs kept off, Ref2VA curve | barely (a wall across frame 0; then cliffs) | partly; overcast |
| D | 1.0, 0-1 | no references (the look in words) | yes, exactly (the Ref2VA denoiser takes the patch) | dawn, white + red tower from the prompt |
| E | 1.0, 0-1 | refs kept off, FL2VA curve | partly (wall in frame 0; the tower comes to the centre late) | yes: the reference lighthouse, dawn sun |
| F | 1.0, 0-1 | **refs too, FL2VA curve** | **yes: the tower where the depth has it, the camera rising to the lantern, the wall in frame 0** | **yes: the reference lighthouse and keeper's house, sun on the horizon, the dry-stone wall** |
| G | 2.0, 0-1 | refs kept off, FL2VA curve | yes, exactly | no: a dark silhouette tower, murky colour, blocky - over-driven |
| A2 | 0.7, 0-0.55 | refs too, FL2VA curve | no - almost frame for frame A | as A |
| H | 1.0, 0-1 | refs too, Ref2VA curve (nextcuda's exactly) | yes - almost frame for frame F | yes - as F |
| I | 0.7, 0-1 | refs too, FL2VA curve | no - almost frame for frame A | as A |
| J | 1.0, 0-0.8 | refs too, FL2VA curve | yes - as F | yes - as F, the sunrise a little warmer |

What it says:
- The residuals belong on the references' rows too. Kept off them (A, B, E, G), the references win the layout unless
  the strength is pushed until the look breaks (G). With them (F) both hold. ComfyUI's and nextcuda's placement is
  the right one; it is the default.
- FL2VA's curve for the control blocks is a small thing: with the references kept off it moved the clip a little
  toward the control (B -> E), with the residuals on them it changes nearly nothing (F against H). It stays (the
  curve the patch was trained on, as pi-H3 over Ref2VA), but the placement is what made it work.
- **Strength 0.7 is under the threshold** on this shot: A, A2 and I come out nearly frame for frame the same whatever
  the end (0.55 or 1) and the placement - the references take the layout in the first steps and the control never gets
  it back. At 1.0 it holds (F, H, J). One seed: the change from 0.7 to 1.0 is a jump, not a slope, so 0.8-0.9 were not
  tried and may go either way.
- control_end is a fraction of the schedule in noise space (ComfyUI's percent_to_sigma on H3's shift-12 video
  schedule): 0.55 is noise level 0.907, the first ~11 of 20 steps; 0.8 is 0.75, the first 17. At strength 1.0 an end
  of 0.8 (J) is as good as 1.0 (F) and leaves the last steps' detail to the model.
- **Production sweep (2026-12-06, the deployed build, end 1.0, same shot and seed; clips h3_20261206_063020 / _063021):**
  at 1.0 (and end 0.8, h3_20261205_164326) the output follows the depth's placement and the camera's rise but keeps the
  references' wider framing (the whole lighthouse and its keeper's house, where the depth is a close-up of the tower);
  at 1.25 the tower is larger and centred as the depth has it and the lantern rises in at the end, with the references'
  look kept (red band, keeper's house, dusk light); at 1.5 the framing matches the close-up but the references fade (the
  house gone, the band faint, the wall a fence) and the tower's base shows ghosting seams.
- **Ranges**: control_strength 1.25 (1.1-1.3; under ~0.8 the references win the layout, at 1.0 the framing stays the
  references', from ~1.5 the control wins and the references and image quality suffer); control_start 0; control_end
  1.0 (0.8 is close at 1.0; not much under 0.8: the layout settles late on H3's schedule).
