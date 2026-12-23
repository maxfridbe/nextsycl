# TODO

Paused 2026-10-06. State: GLM-5.3-Flash (ds4 IQ2 file) on B70 + B65, served as the box's chat mode `glm53`, MTP on
by default (`--no-mtp` turns it off).

## Tools on every LLM card (user asked 2026-12-14) - code in progress on branches, live checks partly blocked

The user's rule: every LLM card that can call tools should serve them. On 2026-12-14, 27 cards said `tools: false`, and in every
template that dropped tools the cause was the template ignoring its `tools` argument (`_tools`), not a decision.
- In progress (agents, no GPU): DeepSeek V4.1-1214 (new port, branch ds1214), then V4.1-1017 (all deepseek41 cards), V4-Flash +
  V4-0731 (deepseek4) and R1 (deepseek2) on the same branch; Muse Glimmer (7 cards) + qwen3.8-27b-q4-describe on branch tools-muse.
- Left for later, because it would interfere with current work: a live GPU tool call on the archived quants
  (V4-Flash IQ2_M, V4-0731 IQ2_M, the V4.1-1017 quants). Their files are on brainiac's HDD archive (`nextsycl models archive`), so
  check them only if one is unarchived. The template tests cover them until then.
- Not applicable: janus-pro-7b-q4km, a plain chat model with no tool training.
- Not applicable: deepseek-r1-iq1s. R1's template has marks for tool calls and tool outputs in a history, but no tool definitions, and the model was not trained to call tools. Its template now writes those marks when a client sends tool history.
- Done 2026-12-14 on main (not deployed): Muse Glimmer x7 + describe (211c43c6); DeepSeek 1214 port + 1017 + V4/0731 tools (ds1214 merge).
- After merge and deploy: a live tool call through :8000 on each served card that changed (1214, R1, a Muse card, the describe card).

## Port: Qwen-SVG when its weights are released (user asked 2026-12-11) - waiting on Qwen; check regularly

github.com/QwenLM/Qwen-SVG (Qwen-Image team, arXiv 2612.15631, 2026-12-09): one model writes images (CodeImage: paths +
gradients), animations (CodeVideo: animateTransform / CSS keyframes), text (CodeLanguage: `<text>` or stroke paths) and sound
(CodeAudio: `<cosine at gainOffsetDb bins="k:q,...">` MDCT-style windows, 16 kHz / 64 ms window / 32 ms hop, plus `<band>` noise
energies, decoded by a JavaScript renderer) as one SVG. As of 2026-12-11 the repo holds only README + tech report: no weights
(nothing on Hugging Face Qwen/ or ModelScope), no base model or size named, and the JS CodeAudio decoder is not published.
- Check: the repo's file list (`curl -s https://api.github.com/repos/QwenLM/Qwen-SVG/contents`), Hugging Face
  (`https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1`), ModelScope Qwen/.
- When weights land: a sonnet agent ports it (likely an `llm` engine on its base architecture + the decoder for CodeAudio),
  with a testing page on the model's own sub page /open/<id>/ (not the main page) for the new output types - rendered SVG,
  playing animations, decoded CodeAudio audio, and the code beside it. Check its speed claims; iterate.

## Decode speed-ups for the ported MoE/LLM engines (user asked 2026-12-09) - reviewed, not started

docs/ports/moe-speedup-review-2026-12-09.md ranks 12 changes from a read-only review of 13 engines against nextcuda's playbook.
The top three are: nemotronh's expert decode kernel at ~150 GB/s; mistrallarge4's drive overlap and gated read-ahead; and weights-once
multi-row expert kernels (inkling2's moe_union as the template) for minimaxm3 / qwen4 / deepseek4 / nemotronh, then more drafts with PIPESTOP.

## Review the 12 leftover worktrees with work not on main (user asked 2026-12-08) - not started

On 2026-12-08 the cleanup removed every worktree under .claude/worktrees whose commits were all on main, 94 of them. These 12
are left, about 38 GB. For each one, decide whether to merge, port the useful part or drop it; then remove the worktree and its branch.
- `h3image-deblock` (10 commits, 2026-11-11): deblock with nextcuda's names (deblock boolean or 0..1, deblock_strength).
- `nsport` / agent-a812c260f2b66372f (6 commits + uncommitted changes, 2026-10-20): Ming-Image-0.1-Design on SYCL
  (image/mingimage, from nextcuda 5e710bc).
- `video-control` (5 commits + uncommitted changes, 2026-11-11): a control clip named without .mp4; control_video docs.
- `deepseek41-lanes` / promethevs-review (4 commits, 2026-11-03): the review's four levels a block and five lanes.
- 8 unnamed agent branches (1-2 commits each): agent-aaf0b95e0fbb9cdd5, agent-a6710f7a3d93bd3be (2026-10-16),
  agent-a06a988c0ab197f8d, agent-a200c476f7ac49f3c, agent-a8e1f5091b438e52b (2026-12-02), agent-af59038262d8a0bcf,
  agent-a3640ee30f99d357c, agent-ae2172b98666378b4 (2026-12-04). For each: `git cherry main <branch>`, then read its commits.
Also the separate checkout ../nextsycl-mpeg (branch mpeg-diffusion).

## Binary transfers by id: one binary endpoint for downloads and uploads (user asked 2026-12-07) - built on a worktree branch, not merged or deployed
Spec: docs/api/blob.md (code glue/serve/src/home/blob.rs). Done: four POST-only methods (user, 2026-12-07: "no http methods
on binary. name it rpc post only"): `POST /rpc/blob.upload` (raw bytes, Content-Type or sniffed, X-Blob-Name; HTTP 200 +
`X-Blob-Id` + the envelope, `new` false when the bytes were already there), `POST /rpc/blob.download {id, offset?, length?}`
(raw bytes; X-Blob-Id / X-Blob-Size / X-Blob-Offset; a failure is the JSON envelope), `blob.stat {id}`, `blob.delete {id}` -
errors are the usual HTTP-200 envelope; no GET/HEAD/PUT/DELETE, no Range on the methods; the first routes (POST/PUT /rpc/blob, GET/HEAD/DELETE /rpc/blob/<id>) stay as a deprecated facade with Deprecation headers (blob_legacy.rs, user 2026-12-08) until removal step R2. The id is the XXH3-128 hash of the
exact bytes (user's decision: dedupe, a client can blob.stat before uploading). Every field in `upload_fields` takes `blob:<id>` (or the bare id); every answer's `data[]`
item that links a made file (image / audio / model3d) carries `id`; `response_format: "blob"`; `system.files.stat|get|delete`
take `kind: blob`; OpenAPI paths + docs + env `NS_BLOB_OUT`; tests (store, sniff, offset and length, resolution, answer ids,
no base64 unless asked).
Second pass (same branch): the internal hop names files (`nsfile:<path>` under NS_MEDIA_ROOTS, glue/serve/src/media.rs; the
front door refuses it from callers; inline base64 is spooled to a file) - no base64 between the front door and the audio /
image / model3d servers; video fields take blobs (video.generate's first_frame ... ref_audios, video.roll first_frame,
video.control file: put in the clips directory as ref_blob_<id>.<ext>), and finished clips carry `file_id` (Range GET).
Deploy note: the kind servers' containers get new read-only mounts, so restart them with the front door.
Left: video.upscale's file/video and `source` take no blob; video listings' clips have no ids; model3d's settings JSON / preview beside a mesh have no id; the base64 `<kind>.upload`,
`upload:<name>`, `data[].url` and `b64_json` / `wav` are deprecated but still there (remove them in a step, as the file
links); move the wfe pages, studio, test scripts and peers (tell brainiac-nvidia-vibe: nextcuda parity) to ids; a
sweep for old blobs if the store grows (none: kept until deleted, like uploads).

## Voice conversion / audio.styletransfer (user asked 2026-12-07) - ported on a worktree branch, not merged or deployed
Fun-CosyVoice3-0.5B's conversion path (S3 speech tokens -> flow-matching DiT -> HiFT; no LLM) as `audio/cosyvoice` and
`audio.styletransfer` (a source recording + a target recording or saved voice -> the source re-spoken, 24 kHz). Docs:
docs/ports/cosyvoice3-vc.md. Left: sources over 30 s (chunking with a crossfade), a streaming form, a silo tuned for the DiT
(fused attention), the CosyVoice2 / 300M cards if wanted, singing and cross-language checks.
Seed-VC singing (f0 DiT, 44.1 kHz; GPL-3.0 approved, opt-in card `seed-vc-sing`) is the second converter: `audio/seedvc`,
docs/ports/seedvc.md, ported on a worktree branch 2026-12-07, not merged or deployed. Left: a streaming form, a silo tuned for the DiT,
the non-f0 speech models.

## DeepSeek-V4-Flash-0731 (unsloth GGUF; user asked 2026-12-04) - ported, merged and deployed 2026-12-05 (speed round 8970126e)
Source: https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF. Files on hardac1 in
/var/mnt/4TBSSD/nextsycl-models/deepseek-v4-flash-0731/ (UD-IQ2_M, 3 shards, + the DSpark drafter beside them).
Done (docs/ports/deepseek-v4-flash-0731.md): the same architecture as the preview (the engine `deepseek4` reads it as
it is); its own entry `deepseek4.0731` for the prompt's changed efforts; its DSpark drafter in the engine
(`NS_DS4_DSPARK`, exact, prose 48% / code 94% of drafts kept); parity against llama.cpp on the CPU (three prompts,
the same next token); cards deepseek-v4-flash-0731-iq2m and -256k.
Left: the speed rows on B70 + B65 (4K / 32K / 128K / 256K) and whether the drafter pays there (a draft card if it
does) - not measured: production's ming3-tts audio holds the B70 (~2.8 GB, respawned after each idle exit), so the
all-card lock never came; then the tuning pass. Other quants in the repo: IQ1_S 82.5, IQ1_M 86.9, IQ2_XXS 90.9,
Q2_K_XL 96.8, IQ3_XXS 104.2, IQ3_S 116.1, Q3_K_M/XL 128, IQ4_XS/NL 136.7, Q4_K_XL 155.1, Q8_K_XL 161.9 GB.
The old V4-Flash (deepseek-v4-flash-iq2m and -256k cards) is disabled and its files moved to brainiac's HDD
/var/mnt/24tb/nextsycl-models-archive (archive.json records them).

## Speech models to port, newest first (user list 2026-12-04) - 1-3 done and deployed (Ming-3.0-tts, AuK, FireRedTTS3); 4 (Gepard) ported, not deployed
Ordered by first release, newest at the top. The stars and ages are the user's figures as of 2026-12-04. Already in
nextsycl: VoxCPM2 (`voxcpm2`), VibeVoice-1.5B (`vibevoice-1.5b`; the Realtime model is not), OmniVoice (`omnivoice`
card) and Qwen3-TTS (`qwen3-tts-*`, `libra-tts`). Licences marked * carry extra terms; read them before porting. None
of these cards has been read yet.

| # | model | first release | age | stars | licence | GitHub | in nextsycl |
|---|---|---|---|---|---|---|---|
| 1 | Ming-3.0-tts-0.5B | Oct 2026 | ~1.5 months | 697 | MIT | inclusionAI/Ming-3.0-tts | no |
| 2 | AuK | Sep 2026 | ~3 months | 1.6k | MIT | Tencent-Hunyuan/AuK | no |
| 3 | FireRedTTS3 | Aug 2026 | ~4 months | 1.7k | Apache-2.0 | FireRedTeam/FireRedTTS3 | no |
| 4 | Gepard | Jun 2026 | ~5.5 months | 24 (train) / 15 (infer) | Apache-2.0 | nineninesix-ai/gepard-train | ported (`gepard`, 1.1; docs/ports/gepard.md), latency round 2026-12-07 (first audio 0.05 s streamed), not deployed |
| 5 | dots.tts | Jun 2026 | ~6 months | 1.4k | Apache-2.0 | studio-dots-ai/dots.tts | ported 2026-12-07 (`dots-tts`, SOAR; silo 2026-12-07; faster cards `dots-tts-mf`, `-mf-1step`, `-mf-2steps`; not deployed; docs/ports/dots-tts.md) |
| 6 | OmniVoice | Apr 2026 | ~8 months | 17.7k | Apache-2.0 | k2-fsa/OmniVoice | yes (`omnivoice`) |
| 7 | LongCat-AudioDiT | Mar 2026 | ~8 months | 596 | MIT | meituan-longcat/LongCat-AudioDiT | no |
| 8 | MOSS-TTS | Feb 2026 (v1.5 May 2026) | ~10 months | 4.4k | Apache-2.0 | OpenMOSS/MOSS-TTS | no |
| 9 | Qwen3-TTS | Jan 2026 | ~10 months | 14.9k | Apache-2.0 | QwenLM/Qwen3-TTS | yes (`qwen3-tts-*`) |
| 10 | KugelAudio | early 2026 | ~10 months | 280 | MIT | Kugelaudio/kugelaudio-open | no |
| 11 | GLM-TTS | Dec 2025 | ~1.0 year | 1.1k | MIT | zai-org/GLM-TTS | no |
| 12 | VoxCPM2 | Sep 2025 (v2 in 2026) | ~1.2 years | 43.6k | Apache-2.0 | OpenBMB/VoxCPM | yes (`voxcpm2`) |
| 13 | VibeVoice-Realtime | Aug 2025 (Realtime Dec 2025) | ~1.3 years | 57.7k | MIT* | microsoft/VibeVoice | 1.5B yes; Realtime no |
| 14 | Chatterbox | Apr 2025 (archived Aug 2026) | ~1.6 years | 28.5k | MIT | resemble-ai/chatterbox | no |
| 15 | Dia | Apr 2025 | ~1.6 years | 19.4k | Apache-2.0* | nari-labs/dia | no |
| 16 | Orpheus-TTS | Mar 2025 | ~1.7 years | 6.4k | Apache-2.0 | canopyai/Orpheus-TTS | no |
| 17 | Spark-TTS | Feb 2025 | ~1.8 years | 11.0k | Apache-2.0 | SparkAudio/Spark-TTS | no |
| 18 | Fun-CosyVoice 3.0 | Jul 2024 (v3.0 Dec 2025) | ~2.4 years | 24.6k | Apache-2.0* | QwenAudio/CosyVoice | no |
| 19 | GPT-SoVITS | Jan 2024 | ~2.9 years | ~65.2k | MIT | RVC-Boss/GPT-SoVITS | no |
| 20 | OpenVoice | Nov 2023 | ~3.0 years | 38.4k | MIT | myshell-ai/OpenVoice | no |
| 21 | VALL-E-X | Aug 2023 (archived) | ~3.3 years | 7.9k | MIT | Plachtaa/VALL-E-X | no |
| 22 | StyleTTS 2 | Jun 2023 | ~3.5 years | 6.4k | MIT | yl4579/StyleTTS2 | no |
| 23 | Tortoise-TTS | May 2022 | ~4.6 years | 14.9k | Apache-2.0 | neonbjb/tortoise-tts | no |

## VRAM overcommit: make a spill fail cleanly instead of hanging the host (user asked 2026-12-03) - not started

Today every card keeps a 1.5-2 GiB VRAM guard because an allocation past VRAM is not refused: xe/TTM evicts VRAM buffers into
host RAM, those pages are unswappable and charged to no process, the OOM killer kills near-empty victims and the host livelocks
(four hard hangs Sept 2026; recovery stack and watchdog since). The stack is open source; the fix is policy, not our code.
Leads (to check against the running 7.3 kernel's drivers/gpu/drm/{ttm,xe} source first - safe, no root):
- TTM's host page limit (a `ttm` module parameter, root-writable at run time): low enough that eviction fails early and the
  allocation returns an error instead of exhausting RAM?
- The dmem (device memory) cgroup controller: does xe register VRAM regions on this kernel? A per-container VRAM cap would make
  a runaway engine hit its own limit.
- Charging evicted pages to the allocating process / memcg (likely a kernel change, upstream-only).
Then a planned window (the user's approval + sudo): oversubscribe one card on purpose with one setting at a time and see
clean error vs hang (watchdog resets in ~2 min; no production jobs running). If a setting gives clean errors, shrink the guard
to ~0.5 GiB per card (fragmentation and runtime growth still need some) and let engines try-then-back-off.

## Amazon Ergo (antirez/ergo-gguf; user asked for a plan 2026-12-03) - not started

**The file.** `antirez/ergo-gguf`: one 368,112,467,968-byte GGUF, arch `ergo`, made for DwarfStar (antirez/ds4: Metal, CUDA,
ROCm; no SYCL, no CPU path). Routed experts calibrated IQ2_XXS (up) + Q2_K (down); router and every other weight left BF16 / F32.
Base `Amazon-FMR/Ergo` (1.1T total). Other sources: `ggml-org/Ergo-GGUF` (MXFP4, 622 GB - too big), `Amazon-FMR/Ergo-dspark`
(official DSpark drafter, 6.5 GB safetensors), REAP-192E / 50%-cleaved prunes (MXFP4, not GGUF).

**The model** (config.json): 64 layers, hidden 8192, 64 query / 8 KV heads of 128, local attention over a 512 window with a
global layer every 4th (16 global), RoPE theta 1e6, 1M context; layer 0 dense (FFN 32768); MoE 256 experts top-8, sigmoid
top-k with DeepSeek's balance bias, routed scale 2.83, squared ReLU with no gate (up + down only), an RMS norm on the experts'
output, a shared expert of 8192; vocab 262,144, untied head. About 52B active ("55b" flavor) - twice Ling's 25B.

**License** (Amazon Ergo Open-Weights License + AUP): use, modify, redistribute free; a Model-as-a-Service business above
US$20M yearly revenue needs a deal with Amazon; no reconstructing training data; not for under-18s; AUP prohibitions. Card:
`commercial: true` with that note.

**Fit on hardac1 (arithmetic, not measured).**
- Disk: 368 GB on the 4TB P310 once the DeepSeek V4.1 Q2_K_XL archive finishes (~590 GB free then).
- The non-expert weights are BF16, about 40 GB (attention ~19, shared experts ~17, head 4.3; the embedding stays on the
  host). Requantize at load (Q8_0 ~20 GB, or q4_K ~11 GB as deepseek41 does its dense part) - else they eat the cards.
- Routed experts ~320 GB. Resident: VRAM after dense + cache + the 1.5-2 GiB guard ~30-40 GB, pinned ~40 GB (keep host
  MemAvailable >= 8 GiB): ~75 GB, under a quarter. A hot-expert profile should lift hits to maybe 45-55% of uses.
- Per token: 64 x 8 experts x (2 x 8192 x 4096) = 34B weights at ~2.3 bits = ~9.8 GB; misses ~4.5-5.5 GB from the SSD.
- Expectation: tg ~1-2, pp low hundreds at best. The slowest LLM on the box; Mistral-Large-4 (also 52B active) is the same
  class. The cache: 8 KV heads, 48 windowed layers -> ~64 KB a token for the 16 global ones, so context is cheap.

**Plan (a port agent, as for Ling):**
1. Download to /var/mnt/4TBSSD/nextsycl-models/ergo/ after the Q2_K_XL archive frees room; check size and sha256 (lfs oid).
2. Reference: llama.cpp has `ergo` (ggml-org's GGUF) - check it loads antirez's file on the CPU (capped container); if
   not, a per-layer numpy reference from the GGUF + Amazon's modeling code, teacher-forced as for Ling.
3. Engine `llm/ergo`: minimaxm3's expert store (VRAM / pinned / O_DIRECT file tiers, profile), sliding + global GQA
   (qwen35 / glm5next kernels), deepseek-style sigmoid routing with bias, squared-ReLU up/down experts with the output
   norm; dense part requantized at load; IQ2_XXS + Q2_K expert kernels in a silo.
4. Parity: teacher-forced cosines per layer, logits, greedy tokens vs the reference.
5. Tune: profile hits, pinned budget, the copy path; numbers at 2K / 8K / 32K, code / prose, pp and tg.
6. Drafter: bound first (docs/drafters.md, the R1 method - 1/2/3-row verify cost, distinct experts); Amazon's DSpark only if
   the bound clears ~10%.
7. Card `ergo-iq2xxs` (gpus all, streams), docs/ports/ergo.md, models.md, README; deploy and register on the user's word.

## Looped DeepSeek-V4.1-Flash (recurrent depth adapter; user asked 2026-12-03)

blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth (2026-12-01): `sliderforthewin/Looped-DeepSeek-V4.1-Flash`,
a 35M-parameter adapter (~71 MB bf16) on the frozen DeepSeek-V4.1-Flash-1017 - the base the deepseek41 engine serves. Layers
0-23 once, 24-35 two or three times (Core LoRA, a zero-init gated workspace entry), 36-39 once (Coda LoRA); per-pass 128-token
sliding-window KV slots; optional LoopCD (omega x (pass2 - pass1) before layer 36; 0.3 on their 1.75-bit runs). T = 1 is stock bit
for bit. Claimed: LiveCodeBench Med+Hard 33 problems, FP 75.8 -> 84.8% with 27% fewer tokens; 1.75-bit 57.6 -> 75.8% with LoopCD
(one seed, the stock FP arm on another stack). The same author and design as Looped-Qwen3.8-27B (docs/ports/looped-qwen38.md),
which was exact here but did not pay. Code: vLLM plugin jasontitus/mlx-stq-trainer/vllm_loop, sushi PR #280; no GGUF, no licence
stated on the post. Not started.

- [x] Licence of the adapter repo: MIT (HF card, 2026-12-03); checkpoints r4bp-000200, r5a-000225/250/300 (core 94 MB, coda 31 MB, entry 16 MB)
- Other models it could go on (HF, 2026-12-03), best first:
  - `sliderforthewin/Looped-Qwen3.8-Flash-Next` (MIT, 281 MB; T2/T3 checkpoints, paired scorecards 2026-12-01): the qwen4exp engine's
    base (the served Qwen3.8-Flash-Next family). One B70, mostly resident experts, so an extra pass costs layers, not drive reads -
    the best place to try looping here. Check the adapter fits the Coder / Swift fine-tunes or only the base.
  - deepseek41 (this entry): the costliest - decode is expert streaming, and repeated passes route through experts again.
  - Looped-Qwen3.8-27B: done (docs/ports/looped-qwen38.md), exact, did not pay.
  - GLM-5.3-Flash: no adapter exists. It would mean training one (their recipe: an MLX trainer, ~300 steps on a rented H200, under
    $50 - not on the Arc cards), and glm5next decode is expert-swap bound (tg ~18), so extra layers cost the most there. Not worth it.
  - MiniMax-M3.1-Flash: no adapter either (HF searched 2026-12-03); decode is expert-copy bound (tg 12-14, both cards), so it would cost
    as on deepseek41, after training one. Not worth it.
  - `outerreaches/inkling-2-mini-looped-fok-sidecars` (MIT): not recurrent depth - small GGUF "skill cartridges" and a coda adapter
    for Inkling-2-Mini (already a looped model); a different idea, unread.
- [x] Read the plugin's code (repo `vllm_loop/`: math_ops.py, plugin.py, DESIGN.md): the LoRA targets (wq_a, wkv, wq_b, wo_a by
      group, wo_b, shared w1 / w3 / w2), the entry per hc stream with the anchor's carried mix, per-pass 128-key windows only
      (layers 21-39 read layer 20's compressed keys), the indexer re-run at 24 / 28 / 32 (2026-12-05)
- [x] `NS_DS41_LOOP*` on the deepseek41 engine (2026-12-05, docs/ports/looped-deepseek41.md): T = 1 the stock text (md5), T = 2 / 3
      coherent; the prompt cache carries the passes' rings; LoopCD as an option; card `deepseek-v4.1-flash-iq2xxs-looped`
      (T = 3 + LoopCD 0.3, not registered); the adapter (root, v41-000060) in /var/mnt/4TBSSD/nextsycl-models/looped-deepseek-v4.1-flash
  - cost on the 3K document: pp 240 -> 145, tg 14.0 -> 10.35
- [ ] T = 2 / 3 against the plugin's math on the CPU (a reference as reference/looped-qwen38's); verify rows with the drafter
- [ ] Our cards are IQ2_XXS / IQ1_M / Q2_K_XL (it was trained on MXFP4): expect to need LoopCD; Q3_K_XL is closest but tg ~4.4
- [x] a short eval first (2026-12-06, docs/ports/looped-deepseek41.md): 24 exact-answer math / code-trace problems, greedy,
      effort medium, 4,096 tokens - stock 22/24, T = 3 + LoopCD 23/24 (one problem the stock arm ran out of tokens on), 15%
      fewer tokens, tg 21.0 -> 12.4: does not pay on this set
- [ ] Eval sampled as they did (temperature 1.0, 32K): 9-problem subset first (~5.5 h both arms), 33 problems ~20 h of both cards

## Port: Nemotron-Labs-Image-30B-A3B (user asked 2026-12-02)

nvidia/Nemotron-Labs-Image-30B-A3B @ 64f7f6d8 (2026-12-01): the raster image generator of NVIDIA's Nemotron-Labs-VisualCreation
("Pixel as Code"). An autoregressive text-to-image model: a Nemotron 30B-A3B MoE that writes discrete visual tokens, decoded by
its bundled tokenizer (Nemotron-Labs-Image-Tokenizer, an L24 SQ ViT). 133 GB of safetensors (bf16), transformers code. Licence:
NVIDIA One-Way Noncommercial - non-commercial only. Not started; card and paper not read yet.

- [ ] Read the card, paper.pdf and the transformers code: the token grammar, sizes, sampling, the tokenizer's decoder
- [ ] Reuse: the nemotronh engine and silo (Nemotron 3.5 Super: Mamba + MoE kernels) for the 30B-A3B, if the backbone matches
- [ ] Quantize for the cards (int8 / k-quants), parity against the transformers code on the CPU; `image.generate` card
- [ ] Speed on the B70 / B65 (tokens per picture, seconds per picture) and the licence on the card (commercial: false)

## Inkling-2-Mini (2026-11-22)

Engine `llm/inkling2` (`inkling2_loop`), cards `inkling-2-mini-q4kxl` / `-q8kxl`; notes, parity and speed in
[docs/ports/inkling2.md](docs/ports/inkling2.md).

- [x] Engine, exact against llama.cpp 690b87d (CPU): layers 0.9987-0.9999 cosine (27 tokens), greedy 48/48 and 32/32
  tokens (2,410), spec-check 0; NVFP4 / Q8_0 / BF16 decoding bit for bit ggml's
- [x] Silo: repacked products, fused decode steps, XMX prompt attention
- [x] Register `inkling-2-mini-q4kxl` and `-q8kxl` in production (2026-11-22, drafter on for both)
- [x] The DSpark drafter (2026-11-22, round 2): features at applications 5 / 23 / 41 + the head's input, the
  Markov head folded through the head, drafts gated at p 0.7; B65 temperature 1.0: code 55.6 -> 83.8, prose 55.8 ->
  56.6; drafted text = plain text (greedy and sampled)
- [ ] The drafter's cost: its base logits read the whole head (0.49 GB) a draft; a smaller copy of the head for
  drafting only (drafts need not be exact) would cut ~0.7 ms a step
- [ ] Vision: the 23-layer ViT (`mmproj-*.gguf`, patch 20, merge 2) through `image_tokens`, parity against llama.cpp
  mtmd (`reference/llama-dump/ns-mtmd-dump.cpp`), as deepseek41's sidecar
- [ ] Decode toward the bound (B70 tg 71 of ~137): the experts' NVFP4 products (383 GB/s; the 16-operation decode
  still costs ~15%), the attention output product (~220 GB/s alone, latency-bound: a 4-way line split and two lines in
  flight did not help), the post-projection step (0.83 ms), the depth mixes (1.2 ms; fusing the convolution into them
  lost)
- [ ] Prompt: the experts expanded to half one at a time (an XMX int8 grouped GEMM on the repacked blocks instead)
- [ ] **Next (user approved 2026-11-22, queued): the cheap experiment first.** Fold the depth mix and its norm into
  the start of the product that consumes it. Each work-group recomputes the 2,304-wide mix from L2, and the mix's
  117 launches per token are gone. Measure whether removing launches buys the time the profile suggests. A similar
  fold (the router into gate | up) lost in round 1, so this is a test, not a sure win. Exact as always: spec-check 0,
  the same greedy tokens, NS_SILO=0 scoring per quant, gate on both cards.
- [ ] **Then, only if the experiment pays: one fat kernel per layer application.** On the B70 a token is ~14.9 ms of
  device time: experts 4.8 and dense products 3.8 (both near bandwidth), and ~6.3 ms of small latency-bound steps
  (depth mixes 1.2, attention 1.0, post-projection 0.83, router 0.75, controllers ~1.3, norms). That is ~1,000 launches
  per token, each one row of 2,304. Replace ~20 launches per application with one kernel whose resident work-groups
  walk the phases, with a device-wide barrier between them.
  - Guess, not measured: ~10-11 ms per token (B70 plain tg ~71 -> 90s). The floor is reading the weights, 7.3 ms.
  - Risks: Arc SYCL has no supported grid barrier (atomics plus a spin, and a wrong spin wedges the GPU: bound every
    spin, test small first); every work-group must be resident; round 3 page-faulted both cards with far less.
  - Cost: days. A new decode path in the silo beside the current one (kept as the fallback and reference), exact on
    both cards and both quants. The technique would carry over to other engines' decode.

## Port: MovieRoll long-form video, on HunyuanVideo-1.5 (user asked 2026-11-23)

Plan: [docs/ports/movieroll.md](docs/ports/movieroll.md).

- [ ] Phase 0: the user accepts MovieRoll's licence on HF (403 today); files to the 4 TB; CPU reference dumps
- [ ] Phase 1: `video/hunyuanvideo15` on `video.generate` (T2V / I2V 480p, distilled cards; encoders from hunyuanimage21)
- [ ] Phase 2: MovieRoll's rolling window, HieraKV, recompute, events, streaming VAE decode
- [ ] Phase 3: `video.roll` / `video.rollAppend` / `video.rollEnd`, HLS output while it generates
- [ ] Phase 4: speed (int8 XMX, Sage attention, int8 KV, two cards)
- [ ] **Lip-sync after MovieRoll (user asked 2026-11-24).** MovieRoll is video only (no audio in or out), so its long takes
  can't follow a voice the way H3's shots do. Port a lip-sync stage that redraws the mouth region of an existing clip to
  match a voice track. Candidates: LatentSync, MuseTalk, Wav2Lip. Check each one's licence, quality on long moving shots
  (several faces, profile views, a face leaving the frame), and speed per second on the B70. Serve it as a method that
  takes a clip plus audio (or a MovieRoll film plus YuE2/TTS output) and returns the synced clip. Not started.

## Review another DeepSeek engine: Promethevs (2026-11-02)

Findings: [docs/reviews/promethevs.md](docs/reviews/promethevs.md).

- [x] Read https://github.com/Magnvs7/Promethevs for optimizations our DeepSeek engines do not have (nothing of it run)
- [x] `llm audit` / `audit-report` against Q8_K_XL (routed experts original); margin gate `NS_DS41_GATE`, `mtp-greedy`, `subst`, Q2_K drafter: all off by default, numbers in the review
- [ ] Why two numeric paths of the same weights agree only 97-98% (the audit's floor): residency ruled out, QSIM not the whole of it
- [ ] Gates between 0.9 and inf (2, 4): the records say most of the agreement is there; a resident or cached exact tier for their cost
- [ ] Register `deepseek-v4.1-flash-q8kxl` if the user wants it served (card written, not registered)
- [ ] Audit a quant token by token against an exact path (first: Q3_K_XL as the stand-in, no download)
- [ ] MTP drafts' acceptance with greedy decoding (ours 55% sampled, theirs 94.6% greedy)
- [ ] A low-bit draft head (ours Q8_0 holds 6.7 GB of VRAM)

## DeepSeek-V4.1 on Unsloth's GGUFs (2026-10-21)

Why: V4.1 on the VQ file (~1.6 bit experts) degrades past ~2K generated tokens (a story's unique-word ratio 0.6 -> 0.2,
5-gram repeats up to 0.97, also at temperature 0.6; an SVG chat looped at ~7.3K tokens) where the old V4 IQ2_M wrote a
clean 4.1K-word story. Not the sampler (nucleus only), not decode vs prefill (cos 0.9965 at 7.3K). The VQ GGUF is deleted
(the card keeps its pinned URLs / SHA-256s; its registry entries are disabled; code, silo and cards stay).
Test: the 10K-token story (scratchpad prompt "Write a very long, detailed science-fiction story (at least 9000 words) about a
lighthouse keeper on a drifting space station. Do not stop early."), unique-word ratio and 5-gram repeats by 500 words.

- [x] Engine reads the llama.cpp / Unsloth form (arch `deepseek41`, reference: llama.cpp PR 30817), merged to main
  - [x] MXFP8 (ggml 43), metadata aliases (`ple.*`, `indexer.*`), tensor names, no draft towers, merged `ffn_*_exps` roles
  - [x] the Engram from `per_layer_token_embd` (MXFP8 reordered on the host; Q5_K / Q6_K / IQ4_NL dequantized on the GPU)
  - [x] dense weights in any type the shared kernels multiply (Q8_0 / Q6_K / Q5_K), BF16 as float32
  - [x] routed experts as merged tensors (MXFP4, Q3_K, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, Q2_K by layer) on the
        silo's std kernels, bit-exact against ggml's dequantize_row_*
  - [x] cards for UD-Q3_K_XL and UD-IQ2_XXS (exact and `-fast`); [ ] registered in the live registry (not deployed yet)
  - [x] story test: Q3_K_XL a clean 2,903-word story, IQ2_XXS a clean 12,000-token novel: the VQ quant, not the engine
  - [x] the DSpark drafter (`NS_DS41_MTP=1`): works, 55% accepted, loses (tg 5.5 against 10 tok/s)
  - [ ] the DeepSeek Engram safetensors (2 x 101 GB beside the old model) go once the Unsloth files run (the user's call)
- [ ] IQ2_XXS performance (2026-10-21 profile: tg 13.4 tok/s = ~72 ms/token: the GPU chain ~44 ms (device time 40 ms: dense
      Q8_0 / Q6_K ~16, expert products ~8, attention kernel 2, shared expert, head 3) + ~22 ms waiting on ~6 cold file experts a
      token, each ~3.7 ms; pp 258 tok/s at an 8192 chunk, read-bound at ~3.3 GB/s of the drive's ~5)
  - [x] read-ahead on 16 threads, a job a slab; confidence 0.3; parallel slab reads; profile in generate; std kernel grids in local
        memory + 2 rows a sub-group (+2%); O_DIRECT (opt-in: faster cold, loses page-cache hits); drafter (loses: miss-bound)
  - [x] context ladder to 140K ([docs/ladders/deepseek-v4.1-flash-iq2xxs_ladder_stats.md](docs/ladders/deepseek-v4.1-flash-iq2xxs_ladder_stats.md)):
        pp ~450-475 tok/s from 10K to 140K; tg 7-9 exact / 11-13 `-fast` in the first few hundred tokens at every depth (the
        drive's reads, not attention); 256K / 1M not run (tg under 15)
  - [x] an LRU pinned host tier (`NS_DS41_HOST_LRU`): tg 12.2 against 12.9 tok/s, no gain, opt-in
  - [x] speed round 2026-12-05 (docs/ports/deepseek41-unsloth.md "Speed round"): the pinned tier an LRU + O_DIRECT decode reads
        + 30% of reads from the 4 TB replica (cards): exact g3k pp 183 -> 221, tg 8.0 -> 12.3; code tg 8.7 -> 12.3; fast tg
        18.3 -> 21.1, pp 256 -> 324 (same exact text); prompt chunks 16384 -> 8192 (cards): 3K pp 236 / tg 13.1, 26K pp 559 -> 479
  - [x] speed round 4 2026-12-06 (port doc "Speed round 4"): split attention 92 -> 40 us a call (its loads), the expert kernels'
        register spills (IQ2_XXS gate B70 81 -> 69 us, IQ2_S 82 -> 65); exact g3k tg 13.38 -> 13.78, steady 53.2 -> 50.6 ms a
        token; the dense Q8_0 products are at the memory bound (520-580 GB/s), a packed Q8_0 did not pay; not deployed
  - [ ] the expert products are still ~250-340 GB/s on the B70 (IQ2_S's 2,048-entry grid filled by each of 1,024 work-groups;
        groups 512 is faster on the B70 bench, slower on the B65, equal end to end)
  - [ ] tg after a prompt: the cache is cold to the text (tg ~11-13 `-fast` for the first ~1K tokens, ~23 sustained) - warm the
        tiers from the prompt's own routing (the prompt passes already read those experts from the file)
  - [ ] one MoE pass over a GROUP of chunks per layer (attention chunk by chunk, then all the group's tokens through the experts:
        each expert read once a prompt, not a chunk; long prompts 2-4x; the group's streams > 8K tokens need pinned host spill)
  - [ ] fuse the small dense launches of a layer (q_a | kv | compressor | indexer, the shared expert's gate | up): ~5 ms a token
  - [ ] a better guess than GUESS_HIT for read-ahead (recalibrated once, 2026-10-21); the profile from many more prompts
  - [ ] expert re-quantization of the cold tail (imatrix from Unsloth) to fit the resident tiers - quality risk, big
- [ ] A repetition guard in the front door (presence / frequency penalty): none exists
- [ ] Re-fetch the VQ GGUF only if wanted (card `deepseek-v4.1-flash-vq`, 40 checked parts)

## Port: Open-H3-Regenerate-2K IC (user asked 2026-11-15)

- [ ] 768P H3 draft -> 2560x1440 refinement, as in github.com/slmonker/ComfyUI-OpenH3Regenerate2KIC (Apache-2.0;
      its workflows: T2VA, Ref2VA, draft-to-2K). Upstream weights huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC
      (NVlabs/Sana sol-engine; licence "other" - read it): IC LoRA, HyperFlow 8-step + LMS LoRAs, the 3D-conv latent
      upscaler (minimax_h3_latent_upscaler_3d_conv_v1_bf16), fast H3 VAE v2 (24 layers), its own base_model
      (transformer_ref, text encoder, VAE - compare with our MiniMax-H3 before downloading). Pipeline: draft as
      <Video 1> Ref2VA conditioning -> VAE encode -> latent upscaler -> HyperFlow + LMS Sharp + IC LoRA, up3/up4/hf8
      sigma grid -> fast VAE decode -> mux the draft's audio. Goes in video/ (crates/h3).
      Done (docs/ports/open-h3-regenerate-2k.md): the regen2k job (crates/h3/src/regen.rs), card minimax-h3-regen2k-ic
      (reuses our int8 Ref2VA, TE, VAE, upscaler, LMS; 26 GB of the bf16 checkpoint's AdaLN tensors for HyperFlow's
      two-time embedding), video.generate regen2k + the studio's "Regenerate 2K"; one denoiser call vs the release's
      Diffusers code: cosine 0.99988.
- [ ] Open-H3-Regenerate-2K-IC: the fast H3 VAE v2 decoder (24 layers, shifted 5x16x16 windows + per-block global
      tokens; needs a masked / varlen window attention kernel) - the H3 decoder is used meanwhile; faster streaming
      (pinned double-buffered block uploads, or HyperFlow + LMS + IC merged into the int8 weights once); run 1080p, up4, hf8.

## Port: Haru-4B full-duplex speech (user asked 2026-11-15)

- [x] Ported 2026-11-16 (audio/haru, arch haru, card haru-4b; docs/ports/haru-4b.md): the safetensors read as they are
      (bfloat16), parity against the release's PyTorch code per stage (codec rel 2e-5 / 3e-6, prompt logits 1e-4, 17
      teacher-forced frames argmax 17/17), a 133 ms frame in 25 ms on the B65; /v1/realtime's lockstep extension built,
      the wfe Conversation panel with the character card. Not deployed. Open: see the port doc.
- [x] huggingface.co/higurashi-ai/Haru-4B (Apache-2.0; code github.com/higurashi-ai/Haru; bf16 safetensors with LM,
      audio projections, MeanFlow head and codec in one file) and its GGUFs huggingface.co/sakasegawa/Haru-4B-GGUF
      (F16, Q8_0, Q6_K, Q5_K, Q4_K; made for speech.cpp - check the tensor layout against the safetensors). A
      full-duplex speech-to-speech model: every 133 ms (7.5 Hz) one 3200-sample 24 kHz frame of the user's audio in,
      one frame of its own audio + text out; user audio, model audio and model text summed into one LM position; a
      64-dim continuous audio latent from an MLP head with one MeanFlow step; a character card (fixed layout, see the
      repo README) sets the character, a 3 s - 3 min reference clip the voice. Nine languages. Base model, research
      release.
- [x] A new back-and-forth WebSocket endpoint on the front door (2026-11-15, built with Sophon-Realtime first):
      `/v1/realtime` (OpenAI Realtime's events, docs/api/realtime.md) on the audio server, the front door's splice
      (`?model=`, `/open/<id>/v1/realtime`), the audio contract's `Conversation`. For Haru: its lockstep frames as the
      designed extension (api/realtime.md "Lockstep models": one response.audio.delta per input frame, the card under
      `nextsycl.card`) - built 2026-11-16 with the engine (docs/api/realtime.md "Lockstep models").
- [x] A live-conversation mode in the nextsycl wfe (2026-11-15): the audio page's Conversation panel (microphone in,
      speaker out, the running transcript, the model's voices and the saved voices). For Haru: the character card
      (2026-11-16: lockstep play-out behind a 0.2 s jitter buffer, no barge-in cut, the card's fields).

## Port: Sophon-Realtime (right after Haru-4B; user asked 2026-11-15)

- [x] Flash ported 2026-11-15 (audio/sophon, arch sophon-realtime; docs/ports/sophon-realtime.md): the brain q4 made on
      the card from FP8, the Flash talker, the conversation (VAD, turn question, barge-in, history as audio, tools),
      /v1/realtime, the wfe Conversation panel, card sophon-realtime-32b-flash. Not deployed. q8 matches the reference
      (logits cos 0.99988); B70 + B65: tg ~21 tok/s, first audio ~1.5 s after the user's last word. Open: q4's error in
      the last layers, speculative drafting, decode speed, Tag / E2E / 4B builds.
- [ ] github.com/adventists-ai/sophon-realtime (Apache-2.0 code and weights): a second full-duplex voice system, to
      flesh out the back-and-forth API Haru-4B starts. One 32B "brain" (listens, decides when the user has finished
      via DuplexJev, writes a tagged reply: [laughter], [sigh], <strong>) and three voices for it: Tag (expressive
      speech model), Flash (one pass per 80 ms frame; Flash-4bit is sized for one 32 GB GPU), E2E (~350M talker ->
      continuous voice vectors -> decoder). Zero-shot voice cloning from 3-12 s, barge-in, tool calls ("Live mode"
      hands lookups to a bigger backend model). Weights: huggingface.co/adventists-ai/Sophon-Realtime-32B-{Tag,Flash,E2E},
      Sophon-Realtime-32B-Flash-4bit-MLX (Mac; see flash/README.md for the 32 GB GPU build).
- [x] (2026-11-15: the beta and GA event shapes, Sophon's extra_body, tool calls; GPT-Live's live/ gateway not.)
      Its server speaks the OpenAI Realtime / GPT-Live interface: make our WebSocket endpoint compatible with that
      (session.update, input_audio_buffer.append, response.* / conversation.item.* events, tool calls), so Haru and
      Sophon share one API and the wfe conversation mode drives both; check what Haru needs that the format lacks
      (its 133 ms frame-in/frame-out lockstep) and add it as an extension.
- [x] Fit on hardac1: the 32B brain at 4-bit on one card or split over the B70 + B65, the talker on the other.
      (q4 18.9 GiB of matrices; the card sophon-realtime-32b-flash: brain on GPU 0, talker on GPU 1; both fit one
      32 GB card too, 27 GiB planned.)

## Port: ZONOS3-Mini speech (platform peer asked 2026-11-15; live on nextcuda)

- [x] (2026-11-16: ported, checked and heard; docs/ports/zonos3.md.) zonos3-mini (kind audio, arch zonos3, speech [voices, clone]) as on nextcuda: spec in nextcuda docs/ports/zonos3.md
      (d148318 + 1d571aa). huggingface.co/Zyphra/ZONOS3-Mini gguf/ at d2d142a8: backbone-ptq.gguf (experts Q4_0),
      zac-keep2.gguf (decoder), zac.gguf (full decoder, lazy, +4 GiB), spk-encoder.gguf, steer.gguf, voices/<lang>/<preset>
      .codes.npy + .embedding.npy (27 presets, savannah default). Own kernels + Rust host, no Zyphra ggml C++ (MIT runtime,
      Apache-2.0 weights; origin notes). audio.speak / /v1/audio/speech: voice preset or saved cp- voice, ref_audio clone
      (first 60 s, no transcript), cfg, seconds, seed; options speaker-mode reference|embedding, controls "ID=DOSE,...",
      speaking-rate, loudness, fmax, decoder keep2|full, sampling defaults (0.75, 80, 0.69, rep 2.4, silence 3). 44.1 kHz;
      >~400 chars split by sentences 0.25 s apart. Gotchas: pad the delay pattern's cold-start triangle (codebook c while
      c > stream row, counting the 3 silence rows); decode the silence frames ahead and cut them. nextcuda: ~15x real
      time on an RTX 5070, 2.1 GiB, logits cos 0.9997, decoder PCM cos 1.0. The platform routes any "zonos3" id to a box
      listing it.
- [x] Delta (nextcuda b0f25cf): main file backbone-ptq-edit.gguf (same as the release on plain text); new roles
      zac-encoder (zac-encoder.gguf) and ssl-teacher (ssl-teacher.gguf), rev d2d142a8, SHA-256s pinned. speaker-mode
      reference with a recording = raw-reference cloning (first 60 s -> zac-encoder + 16-layer W2V-BERT teacher -> codec
      codes as prefix); needs Zyphra's BF16 rounding (fp32 teacher drifts 24 %, cb0 agreement 80 %); nextcuda parity vs
      zac-encoder-cli cb0 97.5 %, cb1 95.5 %, cb2-9 76-89 %; +5.6 GiB only during the encode, codes cached for the last
      64 recordings. Options normalize on/off (Zyphra textnorm, Rust port), level on/off (default on: -19 dBFS speech,
      3 s gated window, 0.5 s gain smoothing, -12..+40 dB, soft limiter; off = decoder level -3 dB). Markup [pause],
      [pause 0.25|0.5|1|2], [start], [ipa ...], [steer ID=DOSE,...]words[/steer] (ids as zonos3-cli --request);
      (laugh) read aloud, [laugh] / <laugh/> dropped; the text pass leaves a card's `keep` regex spans alone.
- [x] Final delta (nextcuda faa02ae, on GitHub; spec docs/ports/zonos3.md there): card roles edit-adapter
      (edit/accents.gguf: the edit LoRA only - no accent adapters ship, accents are steering accents_* directions),
      aligner (Zyphra/fusealign a4d58de4) and 43 laci-* heads files; capabilities [voices, clone, edit]. Option laci
      (default off, needs cfg 1): alignment probes on attention layers 3 and 7, their attention masked on retries,
      Zyphra's skip/stall/truncation detector, rollback re-prefills prompt + kept rows (as Zyphra's server). Option
      short-text (default auto): a filler sentence + codes-only silence classifier (Whisper-exact 18/18 vs 10/18 off,
      6 texts x 3 seeds; Zyphra's server 18/18 vs 9/18). Streaming: /v1/audio/speech streams while decoding (stream:
      true), 300-frame decode context, last frame held back, causal leveler; stream = whole take to rel 1.2e-6. Speech
      editing: RPC audio.edit {audio, original_text, target_text, model?, seed?, options?, response_format?} ->
      {data:[{url}], regions:[{original, edited, old_words}]}, capability speech_edit; FuseAlign word bounds within 1 ms
      of fusealign-cli; edit LM with the LoRA applied at run time (cos 0.99987, argmax 93 % vs Zyphra's ggml runtime);
      transcript from our own Whisper; <= 30 s clips, <= 3 regions, no CJK segmentation. Corrections: [pause 2] ~0.5 s
      in both engines (0.53 vs 0.52 s, 8 seeds); reentrant repeats reuse a job only when its fingerprint (body, build,
      model files) matches; leveler gated over the 10 s around each frame, gain up to +50 dB.
- [ ] (2026-11-16: model-cards/annotations.yml for the speech and song archs, kept through the speech text pass; image / llm cards not yet.) Model cards: an `annotations` list (syntax / keep / does / tested) and `annotations_note`, as nextcuda's
      model-cards/annotations.yml (the platform shows them beside the text box per engine) - for every card, not only
      ZONOS3.

## Done

- [x] Server (`nextsycl serve`): OpenAI API, streaming, thinking split out, prompt-prefix reuse, graceful stop (7931d08)
- [x] Wired into the box: studio llm mode `glm53` + model-switch entry (LIGHT: no tools, no background tasks)
- [x] MTP speculative decoding (8faf2e9): draft block over the whole conversation, 2-row verify, KDA snapshot
      rollback, exact acceptance. Greedy 13.1 -> 15.7 tok/s, 87% of drafts accepted on a code prompt; verify rows
      bit-identical to one-token decode (`nextsycl spec-check`: 0 difference over 94 rows)

## Long context (done 2026-10-06)

- [x] The DSA lightning indexer (llama.cpp de25343 `build_kpool_select` / `set_input_kpool`): pools of 4, a pool
      visible once complete, top 512 pools per row plus the row's incomplete pool, dense below 512 pools
- [x] Pooled keys in the pass that completes them (a 4-token ring of ik | ig per layer); scores as GEMMs; a radix
      top-k with a scan compaction (deterministic); attention scores in local memory (<= 2,051 cells a row)
- [x] The MTP block through its own indexer
- [x] VRAM held for the sessions' attention caches before the expert store sizes itself
- [x] Parity: 3,180-token prompt against llama.cpp - layer 3's attention output 0.99999 with selection active, the
      same next token; deeper layers drift smoothly (0.98 by layer 23, no layer jumps); spec-check 0 difference
- [x] 12,202-token prompt runs (prompt 60 tok/s, decode 12.1 tok/s - flat with context); the chat mode serves 64K
- [ ] 128K: the latents are float32 (2 KB a token a layer; 6.5 GB for two 128K sessions) - fp16 latents first
- [ ] Prompt speed (2026-10-06): 396 tok/s at 3K, 425 at 12K (from 23 at the start of the long-context work; 4,096
      chunks; experts, dense matrices and MLA attention in fp16 on XMX; host experts copied on a copy queue beside
      the compute; the KDA scan a sub-group per column; hc mix a GEMM). Left at 12K: the experts' fp16 GEMMs and
      expansion (~11 s), MLA's per-row gather of its cells (2.1 s: score a row block against the union of its
      cells), KDA 3.7 s. Next: a fused dequant + XMX GEMM; MLA over row-block unions
- [ ] Decode past 2K: 12.1 vs 15.7 tok/s short - the indexer's per-token GEMM + the attention kernel

## Prompt speed: what Strata's prompt path teaches (its numbers on the B70, docs/INTEL.md there)

- [ ] **Bigger chunks.** Strata reads prompts in 4,096-token chunks; at 2,048 an 80K prompt took 278 s, at 4,096 77 s
      (its experts not in VRAM are streamed once per chunk). Here a 512-token chunk routes ~14 tokens to an expert;
      at 4,096 it would be ~114, so every expert's weights (from VRAM or over PCIe) serve 8x the tokens, and the
      expanded fp16 GEMM path (measured slower at 512: 22.6 tok/s) becomes a real GEMM. What stops it: the arena
      (~1.5 MB of temporaries a token: 6 GB at 4,096). Trim the per-token temporaries (fp16 activations, in-place
      KDA/MoE buffers), and borrow VRAM for the rest.
- [ ] **Borrow expert slots for the prompt** (Strata's "prompt path borrows N cache slots"): during a long prompt,
      lend part of the VRAM expert cache to the chunk's temporaries / a streaming ring, give it back for decode.
      Strata mirrors the lent slots in pinned host memory so the refill after the prompt is a RAM copy (its "lend
      mirror": prompt +15-40%, refill 720-2,240 -> 200-380 ms).
- [ ] **A stager: stream the next layer's experts while this one computes** (Strata's 96-slot streamed ring, a copy
      queue, a polled sequence flag - never host waits on queue events: they deadlocked under Level Zero v2). Today
      the in-place PCIe reads sit on the compute critical path.
- [ ] **Group by expert across the chunk, one launch a layer** - done (the grouped kernels); prompt lanes 32 a row.
- [ ] **QSA / indexer scores as GEMM tiles** (Strata's QSA block scores: a GEMM tile per block pair) - the indexer
      here already scores by GEMM; the MLA prompt attention (12 s of 47 at 3K) is the per-row kernel: tile it.
- [ ] **Dequant with vector stores** (Strata: 575 -> 841 tok/s at 2K / 8K) for any path that still expands weights.

## Decode (2026-10-06 night: 18.5-20 tok/s)

- [x] hc pre fused, async swaps on two copy lanes, 4 lanes a row, prefetch by the next layer's router (2 a layer),
      the prompt arena's VRAM lent to experts at decode, the strongest GPU last
- [x] Expert cache policy studied offline (reference/expert-cache): LRU is the best simple policy; the rest of the
      gap to Belady needs better prediction
- [ ] Swaps are still ~1/3 of decode time (both cards on Gen5 x8)
- [x] Better expert prediction: guesses by chance of use (rank hit rates; reference/expert-cache) - p >= 0.6,
      read at the router's wait: decode 18.4 -> 19.4 tok/s. Two layers ahead predicts worse (93% at rank 1 vs 96%)
- [ ] The rest of the gap to Belady: a guess from a later state (needs the hidden state before the layer's attention
      on the host - another wait), or the copies of a wrong guess cancelled
- [ ] Two requests at once would use both cards at the same time (each is ~55% busy at decode today)

## Prompt: experts without the fp16 copy (started 2026-10-07)

The prompt path expands each expert to fp16 (13.8 s of a 36K prompt) and oneMKL multiplies it (17 s). At 128 tokens
oneMKL is bound by reading the 33.5 MB fp16 expert (92 us at 128 tokens, 94 at 256), so a kernel that reads the 2 MB
of IQ2_XXS instead could win twice.

- [x] joint_matrix (XMX) GEMMs on Xe2 measured (scratchpad, kept in kernels/engines/glm5next/fused.cpp's notes): A and a col-major B
      straight from global memory reach oneMKL (63-82 TFLOPS); staging B through local memory (any layout) or a
      global scratch is 2-3x slower; a B fragment filled in registers works - lane n holds column n's 16 k in order
      (probed by loading a known matrix; the coordinate form of joint_matrix_apply faulted the GPU)
- [x] fused.cpp: each lane decodes its 16 IQ2_XXS weights into B (two 8-value groups), 32 tokens a sub-group -
      exact against expand + oneMKL; in a real 12K prompt 223 us a call vs 215 for expand + GEMM: no gain
- [x] Cheaper decode: 32 k a lane a step (the group's 8 bytes read once - grid indices, scale, signs - for two B
      tiles), 8 row tiles a sub-group above 64 tokens (large register file). Alone (4096 x 4096, 64 experts
      rotated so the weights come cold): B70 117 us vs 202 for expand + oneMKL at 64 tokens, 135 / 214 at 128; B65
      150 / 344, 224 / 358. Not helping: the grid table in local memory; each sub-group staging B through its own
      local-memory tile and a block load (164-196 us vs 144-146 for the register fill); -fp-model=precise costs
      nothing here
- [x] In the engine (12K, NS_PROFILE=gpu): 172 us a call for the experts of <= 64 tokens vs ~200 for the
      engine's own expand (109 us, faster than the bench's) + oneMKL; above that oneMKL's larger tiles win (with no
      limit gate/up took 9.5 s vs 7.9). NS_FUSED_MAX now defaults to 64: gate/up 7.3 s vs 7.9 of GPU time over
      both cards, the same text; end to end within the run-to-run noise (504-541 tok/s either way)
- [x] The down projection (Q2_K: 16 k share a scale byte and a shift of 16 quant bytes, no table) the same way:
      alone 39-40 us at 64-128 tokens (B70); in the engine the down took 2.8 s of GPU time at 12K vs 3.3 expanded
      with NS_FUSED_DOWN_MAX=128 (the default; 2.9 at 64, 3.25 at 256), the same text
- [x] The B fill, other ways (plain fp16 weights, B70, 128 / 256 tokens: oneMKL 113 / 101 us, a direct block load of
      B 125 / 123, the apply fill 170 / 148): get_wi_data element writes 159 / 149 - the same; apply without the
      fill first is removed by the compiler (3 us: no work). With joint_matrix a register-filled B costs ~30-45 us
      over a block load whatever the form, and B staged through local memory was 2-3x slower: fused decoding cannot
      beat expand + oneMKL for the large experts this way
- [x] Fused decoding in ESIMD (reference/esimd-fused.cpp: xmx::dpas, B decoded with vector selects straight into its
      VNNI layout, A by 2D block loads, the weight words a step ahead): exact, but slower - B70, 64 / 128 / 256
      tokens: best 181 / 278 / 402 us vs expand + oneMKL 318 / 244 / 242 and joint_matrix's fused 110 / 135 / 200.
      Few row tiles a thread: the decode dominates (each thread decodes its B tile for one dpas - RM=1 scales with
      the tokens: 1,372 us at 256); many: too few threads to hide the chain (gathered words -> gathered grid ->
      decode -> dpas); the weights' 16 rows 1 KB apart are a scattered gather a step.
- [x] The three: the grid in local memory, one 8-byte gather for a row's group (no gain over two 4-byte), and a
      work-group sharing the decode - its threads split a 256-k block's 8 groups, write the B tiles into local
      memory (two buffers, a barrier a block), each loads every tile for its own rows. One work-group over all of
      an expert's rows (16 a thread) decodes every weight once: B70 103 / 117 / 157 us at 64 / 128 / 256 tokens
      (joint_matrix 117 / 135 / 200), B65 165 / 213 / 327 (206 / 224 / -); past 256 (B70) or 128 (B65) expand +
      oneMKL wins (512: 335 vs 294 on the B70). In the engine (fused.cpp, ns_moe_fused_gu_esimd; NS_ESIMD_MAX):
      36K 1,052-1,063 -> 1,096-1,097 tok/s
- [x] The down projection (Q2_K) the same way (reference/esimd-down.cpp): exact, slower than the joint_matrix down
      already in the engine - B70 48 / 52 / 69 us at 64 / 128 / 256 tokens vs 39 / 40 / 55, B65 105 / 143 / 132
      vs 47 / 66 / 119. K is 2,048 (8 blocks a row) and Q2_K's decode needs no table: little to share, and the
      work-group's barriers and local-memory round trips cost more than they save. Not used
- [ ] The B65's ESIMD gate | up past 128 tokens (decode-bound: its fewer units)
- [x] The expansion itself: alone (reference/expand.cpp, 2048 x 4096, cold) IQ2_XXS took 67 us on a B70 and 100
      on a B65 a work-item 8 values of one block; two blocks a work-item (their grid loads overlap) 40 / 58 us,
      exact; bigger work-groups or 4 blocks no better; Q2_K (36-37 us) already at its bound. In the engine the gain
      is small: the B65's gate/up expansion at 36K 4.17 -> 3.92 s (its build of the old kernel was already faster
      than the bench's), 36K 989 -> 992 tok/s
- [x] The expansion beside the GEMMs (a side compute queue, expert k + 1 expanded while expert k multiplied, two fp16
      buffers): slower - 36K 919-927 vs 995 tok/s. The GEMMs at these widths are memory bound too (they read the
      33.5 MB fp16 expert): the expansion still waited 4.5 s and the gate/up GEMMs went 4.0 -> 4.5 s. Reverted. The
      fp16 copy itself is the cost: only not making it (the fused kernels, wider) or bigger chunks (fewer per
      token) remove it

## Prompt: the two GPUs in a pipeline (2026-10-07)

- [x] A prompt of several chunks ran the GPUs in turn (each idle through the other's layers). `feed` now runs the
      first GPU's layers on a thread a chunk ahead (NS_PIPELINE=0: in turn): 12K 542 -> 721 tok/s, 36K 527 -> 744
      (B70 first), the same text; in the server's order (B65 first) 12K at 786. Splits (12K / decode): B70 first 22
      731 / 21.1, 26 802 / 20.4; B65 first 22 786 / 20.9, 20 740 / 21.7, 18 502. Smaller chunks lose (2048: 585,
      3072: 609 - the experts' weights serve fewer tokens)
- [x] Measured the stages (NS_PIPE_TRACE=1; NS_PROFILE=gpu NS_PROFILE_PART=i profiles one GPU): 36K, B65 first, a
      chunk 4.1 s on the B65 vs 3.45 on the B70 (with the draft block's 0.22). Splits do not balance it: a layer moves
      its experts too (21: 3.9 / 3.6, the same total; 20: the B70 4.7). The hand-off is ~17 ms a chunk
- [x] The KDA scan was latency bound by occupancy: a sub-group a value column, H x 128 long-running sub-groups - ~3
      waves on the B65 (twice the B70's scan time for the same layers). Now 4 (B70) or 8 (B65) columns of a head a
      sub-group (shared loads, overlapping reductions; NS_KDA_COLS): the B65's scan 1.46 -> 0.54 s at 12K, the B70's
      0.25; 36K 914 -> 989 tok/s, the same text (each column's arithmetic unchanged)
- [ ] The B65's stage is still the longer one: its MLA attention (4.2 s at 36K) and the experts' expand + GEMM
- [x] The server read 36K in 82 s against generate's 37: its two 64K sessions' VRAM pushed experts to host memory,
      whose share went by layer count - the B65 left part of its share unused while 268 of the B70's experts stayed
      on the file only (read from it each prompt pass). A GPU's unused share now goes to the next: 0 on the file,
      36K through the server in 38.4 s; benchy 2K 345 -> 435, 8K 408 -> 762, 40K 720 -> 1,011 tok/s
- [ ] The shares by need both ways (only a later GPU gets an earlier one's spare today)
- [ ] Bigger prompt chunks: 6144 read 36K at 1,072 tok/s vs 961 (generate; 2 x 6K = 3 x 4K at 12K, decode the
      same), but in the server (two 64K sessions reserved) the 40K prompt faulted the B70 (an engine reset, the host
      heap corrupted, exit 139). Suspect the driver's VRAM spill path (the box's known hang): the expert budget keeps
      a fixed 2 GiB besides the arenas, while a pass's own buffers (the stream ring and work buffers, t x ~64 KB each,
      ~1.5 GiB at 6144) grow with the chunk. Budget those per chunk, then retry - with VRAM headroom checked before,
      never by reproducing the fault. Cutting a prompt into equal chunks did not help at 4096 (40K: 975 vs 1,011)
      Measured 2026-10-07 (NS_PIPE_TRACE now prints each GPU's free VRAM after a chunk): at 36K in generate the
      free VRAM after a chunk is about the same at 4096 and 6144 (B65 1.85 / 1.85 GiB, B70 1.54 / 1.38) - the store
      gives the bigger arena its room - and 6144 read 1,060 vs 938 tok/s. 7168 failed with a clean allocation error
      (no silent spill), so the server's fault at 6144 may not be memory at all: its chunks were 5,680 tokens then
      (the equal split, since reverted). Next: a server run at 6144 with plain chunks, watching free VRAM - only
      with a margin of >= 1.5 GiB at every chunk end, stopped at once otherwise
- [x] Done: in the server at 6144 the B70 then ran out cleanly (a 100 MB allocation failed, no fault): the expert
      budget's fixed 2 GiB was the pass buffers at 4096. Now 0.6 GiB + ~352 KB a chunk token (2 GiB at 4096 as
      before, 2.7 at 6144: ~100 experts fewer a GPU); NS_VRAM_GUARD_GIB stops a read before a GPU runs short. 6144
      is the default: benchy 40K 1,011 -> 1,096 tok/s, 2K 435 / 428, 8K 762 / 736, decode 17.7-18.5; the last two
      chunks split evenly when the last is under half (8K: 711 -> 736); free VRAM >= 1.79 GiB at every chunk end
- [ ] Fused gate/up: no gain from more column tiles a sub-group (NB 2: slower, NB 4: spills) or limits past 64 (128:
      the same 7.5 s, 192-256: 8.1)

## Kinds: language, image, video, audio (docs/architecture.md, CONTRIBUTING.md, 2026-10-09)

- [x] The layout by kind: the foundation (crates/: sys, core, gguf, tok, diffusion), each kind's contract and engines
      (llm/, image/, video/), the glue as libraries (glue/models: registry and settings; glue/serve: the servers,
      prompt cache, telemetry), the program (cli/nextsycl); crates renamed nextsycl-*; one kernel library a kind
      (libnextsycl-llm|image|video.so; libnextsycl.so a link to the llm one); the architecture's rules as tests
- [x] The image contract (ImageEngine: request, edit, defaults, steps) and the video contract (VideoEngine: clip
      request, keyframes, stages, cancel, unload); samplers / schedules / sigmas / LoRA references / pictures shared
      in nextsycl-diffusion; a template engine of each kind (llm/example, image/example, video/example) with its own
      kernel, and `nextsycl <kind> selftest`
- [x] `nextsycl llm ...` (the old top-level names still work); `nextsycl image|video engines | selftest`
- [x] The catalog of supported models (model cards since 2026-10-11: model-cards/<kind>/<id>.yml, direct HF links,
      sizes, SHA-256, settings, prompt guides - read at run time) and
      `nextsycl models search | pull` (resumes, checks SHA-256, hard-links equal files, `--from` adopts copies)
- [ ] The catalog's files mirrored somewhere of our own (a backup of the links)
- [x] Qwen-Image 2.1 (image/qwenimage21) on SYCL: the Qwen3-VL text encoder in int8 ConvRot (crates/qwen3vl, shared),
      the DiT from the Q8_0 GGUF in half (the text's K/V once a prompt, image rows each step), the RGBA VAE; the
      diffusion kernels (kernels/diffusion = H3's h3sycl.cpp, oneDNN). `nextsycl image check` against
      reference/qwenimage21/ref.py run on the same quantized files: text encoder layer 0 rel 2.8e-3 (36 layers:
      cosine 0.998, int8 activation rounding compounding), DiT block 0 / velocity 2e-4 / 3e-4, 20 Euler steps 2.1e-3,
      VAE max 3 / 255. `nextsycl image gen` (in-process): 1024x1024, 40 steps in 44 s on the B65 (1.07 s / step)
- [x] Qwen-Image 2.1: edits and compositions (up to 8 pictures: the vision tower, the VAE encoder, the block-causal
      prefix; checked at 512 and 1024), true guidance, ComfyUI's 29 samplers and 9 schedulers (crates/diffusion
      samplers.rs, checked against ComfyUI's code); /v1/images/edits (multipart / JSON) and the page's Pictures
- [x] `image start | ps | logs | stop` (the server's container in the background; a stop waits for the pictures in
      progress) and the images API through the switcher (`--images`: /v1/images/* passed on, its model listed);
      ComfyUI's samplers and schedules in the video engine (`sampler` / `schedule` in a job, the studio's Create form)
- [x] `nextsycl serve`: the box at a glance (glue/serve home, wfe/home): every GPU's VRAM by process, the services with
      their links, start / stop image and music servers on a GPU (a held card refused unless forced), the chat model
      through llm.mode; `audio start | ps | logs | stop` (cli served.rs, shared with image)
- [x] The front door (:8000, a service): models enabled per GPU, load on demand, idle unload (image / music
      --idle-exit, the switcher's idle, video workers), VRAM vouching; /rpc/<kind>.<method> + /v1 behind a bearer
      token, /openapi.yml, describePromptGuideMD; the API tab
- [ ] Qwen3.8-Flash-Next's own vision input for chat (transformers has qwen4_exp's vision tower); `image inspect | bench`
- [x] H3's other modes (ComfyUI nodes_minimax_h3.py): Ref2VA (the vision tower in the text encoder, references in the
      denoiser, the ref2va model), keyframe pictures to the text encoder, the effect embeddings, the Fun ControlNet
      Union 2.0 (control videos, masked inpainting); the studio's References and Control panels, its uploads
- [ ] H3: several guides at once (ComfyUI chains MiniMaxH3AddGuide: "multiframe reference"); built-in control
      preprocessors (canny at least; depth / pose need networks); the ref2v turbo LoRA's 4 steps in the studio
- [x] Qwen-Image speed, round 1 (B70, 1024x1024, 40 steps 30.0 -> 26.5 s): layernorm + modulation fused, one
      work-group a row (1.69 -> 0.37 ms a call); prefix + block attention read in place through strides (5.9 -> 5.2 ms)
- [x] Qwen-Image speed, round 2 (B70, 1024x1024, 40 steps): `NS_QI_INT8=1` int8 ConvRot block matrices (rotated and
      quantized per row at load; 26.5 -> 18.5 s, PSNR 39.2 dB against half); the linears' outputs half before the
      gated add; the VAE's single-head attention (D 1152) as two GEMMs + a softmax (228 -> 35 ms). Half: 25.7 s
- [x] Qwen-Image attention: ARK's half flash kernel on sycl-tla (kernels/diffusion/flash -> libnextsycl-flash.so,
      compiled ahead for bmg-g31, loaded on first use; q, k, v read in place through strides): 4.95 -> 2.46 ms a block
      at 4k tokens (~110 TFLOPS); 1024x1024 40 steps half 25.7 -> 24.1 s, int8 18.5 -> 16.9 s. Tried and dropped:
      ARK's persistent schedule (sycl-tla rejects the shape and exits), SageAttention int8 q / k (4.0 ms with its
      quantize passes, 10x the error)
- [ ] Qwen-Image speed, next: the small passes (norm + modulate, gate add, SwiGLU, RMS + RoPE: ~1.7 ms a block,
      ~13%) fused into fewer; the VAE's 3x3 convolutions (0.45 s a picture)
- [ ] Qwen-Image 2.1 Q6_K / Q4_K_M: the dequant reads Q4_K / Q6_K; Q4_K_M also has Q5_K tensors
- [x] LoRAs merged at load (nextsycl-diffusion's `lora`: PEFT / kohya / diffusers files; W += s B A on the GPU before
      half or int8; `--lora NAME[:SCALE]`): the uncensored LoRA checked against ref.py `--lora` (20 steps 8.4e-4;
      without it 3.3e-3)
- [x] Few-step Qwen-Image 2.1 (its "Lightning"): Viggle's turbo (the merged Q8_0, its fused gate_up, and the LoRA)
      and Pruna's 8 / 5-step LoRAs, their sigma presets in the catalog; LoRAs into the small linears too (the
      timestep and modulation ones); checked against the reference (turbo 2.9e-3, Pruna 2.2e-3 after all steps)
- [x] `nextsycl image serve` (OpenAI images API, files, history, progress, GPU; LoRAs by request = a reload) and
      `--wfe` (wfe/image: TSX on vendored snabbdom, H3's scheme; README screenshots, docs/screenshots/shoot.py)
- [x] Engine options: `--opt-NAME` on every command and `options` in API requests, declared per engine
      (`EngineOption` in nextsycl-core: name, variable, value, help, load / request), checked (a typo lists them),
      forwarded as variables in-process and into containers; `<kind> engines` lists them; the image page shows the
      per-request ones. qwen4exp, glm5next and Qwen-Image declare theirs
- [ ] LoRAs per request as a side path (no reload); `image start | stop | ps`; the switcher's images route; edits;
      Qwen-Image (20B) and lightx2v's Lightning LoRAs
- [x] H3 into video/ (from the deployed H3 studio, newer than its sycl-port branch): the engine (video/h3) and its
      jobs on libnextsycl-video.so, the daemon (glue/serve video::daemon), the studio (glue/serve video::studio) and
      its front end (wfe/video), the tools; `nextsycl video start | serve | job | ps | inspect | cancel | rm |
      status | gpus | unload | logs | speech | scene | join | speechpct | plan | stop`; the catalog's minimax-h3
      entries; checked against H3's h3d (same spread, same speed)
- [x] The GPU box's production on nextsycl video (2026-10-09): nextsycl-video.service (the daemon) and
      nextsycl-video-studio.service (the studio on :8090, which also switches chat); h3-engine / h3-studio disabled
      (kept for a rollback); the H3 studio's state, clips, LLM modes and templates carried over
- [ ] Video: dedupe against the foundation (its gguf / safetensors / tokenizer / LoRA readers -> crates/), the text
      encoder into crates/qwen3vl (the 32B GGUF form), the ESRGAN weights in the catalog
- [x] The audio kind (2026-10-09): its contract (description, lyrics, length; a waveform out, WAV with an INFO chunk;
      progress that cancels), template (audio/example + kernels), libnextsycl-audio.so, `nextsycl audio engines |
      selftest | gen | check | serve`
- [x] MiniMax Music 3 (audio/minimaxmusic3): the 8B language model and depth decoder (half; int8 opt-in), the
      condition encoder, the 2.4B flow transformer over 200-frame windows with their overlap, the Flow-VAE decoder
      (oneDNN convolutions); checked stage by stage against diffusers' own code on the same files
      (reference/minimaxmusic3/ref.py: 51 forced frames 4e-4, 30 flow steps 1.2e-3, decoder 8e-7, three windows
      stitched 3.6e-3). Served: the reference's /v1/audio/speech + the page (wfe/audio). B70: a minute of song in
      118 s half, 89 s int8; B65 155 / 136 s
- [x] Music: the flow transformer in int8 ConvRot (`--opt-dit-int8`): flow 42 -> 33.5 s a minute of song, rel 8.6e-3
- [ ] Music speed: the
      frame's eight host round trips (draws on the GPU, the frame as one graph); the depth decoder's seven passes
      read 8 GB a frame in half - int8 only, or a smaller form. Tried: the flow stage beside the frames on a second
      queue of the same card (the card takes the two in turns: 118 -> 114.5 s; dropped)
- [x] The last Python on the serving path ported (2026-10-09): the model switcher (`nextsycl switch`, glue/serve
      switch.rs) and the GPU telemetry sampler (`nextsycl gpustat`, gpustat.rs), checked side by side with the scripts
      (the same JSON field for field; models list, aliases, plain and streamed answers) and in service on the GPU box
      (the Python units kept as *.bak-python). What is left outside Rust + SYCL there: the chat front end (Open WebUI,
      third-party), and dev tools (reference/ dumpers, the screenshot script, the page smoke test)
- [x] Qwen3-TTS (audio/qwen3tts, 2026-10-09): CustomVoice (nine voices + instruction), VoiceDesign, Base x-vector
      clone (x-vector, in context); the talker and code predictor on the music engine's kernels, the 12 Hz codec, the ECAPA speaker
      encoder on the host; checked against qwen-tts (greedy frames identical, codec 1e-6..1.7e-3); served through the
      audio server, `audio.speak` and the page. B70: 70 frames/s half, 93 int8 (5.6x / 7.4x real time)
- [x] Qwen3-TTS: the in-context clone (`ref_text`: the recording's codes from the codec's Mimi encoder - 1,152 of
      1,152 codes as the reference's - as the prompt's example)
- [x] VoxCPM2 (audio/voxcpm2, 2026-10-10): plain / designed / cloned / continued speech at 48 kHz; MiniCPM4 LMs, the
      local encoder and flow-matching DiT, AudioVAE V2 from its .pth; checked (teacher-forced patches 1e-3..4e-2, VAE 1e-6)
- [x] Breeze TTS 2 (audio/breezetts2, 2026-10-16): design / clone / direction / vocal events in English and Chinese from
      CrispASR's GGUF (q8_0; q4_k card); the 12 Hz codec moved to crates/codec12hz (shared with Qwen3-TTS, re-checked);
      checked against upstream (f16: 4e-4..9e-4 a stage, Q8_0 3e-3..1e-2). B70: 22 frames/s guided, 28 unguided.
      Next: int8 / graphs for speed, a served registry entry, streamed answers
- [x] VibeVoice-1.5B (audio/vibevoice, 2026-10-17): long-form scripts of up to four speakers, each voice cloned from a
      recording (no transcript), from gguf-org's Q8_0 GGUF + the -hf tokenizer / config; checked against transformers'
      implementation (f16: logits 4e-4, head 4e-7, decoder 2e-4); the contract's references / speakers, voices and
      ref_audios through the server and the front door. B70: 43.5 frames/s (5.8x real time), 5.6 GiB.
- [x] VibeVoice speed (2026-10-18): the language model's decode step, the head and the tokenizers on the engine's own
      kernels (Q8_0 on the card, no read-backs in the head, convolutions as products over windows, the matrix engines
      on split bfloat16): B70 79.3 frames/s (10.6x), B65 64.0 (8.5x), 4.0 GiB; the tokenizers 50-100x closer to the
      reference. Left (docs/ports/vibevoice.md): 12.6 ms a frame against 6.4 ms of weights - small products, norms,
      the tokenizers' latency-bound high stages (a fused block kernel, ~1 ms), graphs (<= 0.5 ms).
      Next: SYCL graphs for the tokenizers' ~500 small launches a frame, the head's ten read-backs on the device
- [x] Fish Audio S2 Pro (audio/s2pro, 2026-10-17): plain / cloned speech in ~80 languages at 44.1 kHz, free-form inline
      tags (`instructions` as one), several speakers; s2.cpp's GGUF kept as Q8_0 on the card, Fish's codec (decoder,
      encoder) in float32; checked against fish-speech (F16: logits 1e-4, greedy frames identical; codec 1e-6 with the
      GGUF's half weights). B70: 42 frames/s (2.0x real time). Next: sampling on the GPU, graphs for the fast model
- [x] Voxtral TTS (audio/voxtraltts, 2026-10-17): Voxtral 4B TTS 2603 from CrispASR's GGUF (q8_0 card), nine languages,
      20 preset voices (no clone / design / instructions: the open weights have no encoder); Tekken in nextsycl_tok;
      checked against vllm-omni's code (f16: teacher-forced hidden 3-6e-4, flow 1e-6, codec 5.5e-4). B70 30 frames/s
      (2.4x real time). Encoderless enrolment (experimental, stage A of docs/proposals/voxtral-encoderless-clone.md):
      `audio voice enroll` fits a saved voice's codes on the GPU (Rust + SYCL since 2026-12-23, 31-66 s a voice on a B70;
      first PyTorch XPU, 1-2 min a voice, B65); likeness 0.956-0.968 vs
      the nearest preset's 0.813-0.952, WER 0. Next: an "enroll" button / job placement in the front door; the flow in
      int8 or a per-frame graph
- [x] Qwen3.8-27B (llm/qwen35, 2026-10-10): the dense qwen35 graph (gated DeltaNet + gated full attention, dense
      SwiGLU) on the shared products / KDA scan and its own attention and gates; checked against llama.cpp on Q8_0
      (cosine >= 0.99993 every layer, same next token); served as qwen3.8-27b-q8 / -q4 / -q3 (tools, reasoning)
- [x] Silos (2026-10-10): a model's tuned kernels in `kernels/<kind>/<arch>/silo/` -> `dist/silo/libnextsycl-<arch>.so`,
      opened by the engine at load, the shared kernels for what it does not cover or without it (CONTRIBUTING.md
      rule 6); qwen35's decode products the first (Q4 decode 17.7 -> 22.5-23.5 tok/s at 2K, Q3 12.3 -> 20.4)
- [x] Qwen3.8-27B MTP (2026-10-10): the draft block from the MTP file, 3 chained drafts a step, DeltaNet snapshots
      for rollback; verify rows exact (spec-check 0 difference); decode at 2K 26 -> 43 tok/s (Q4), 18.5 -> 41.8 (Q8)
- [x] Qwen3.8-27B on two cards (2026-10-11): layers split, the last GPU filled first (head + draft block there), each
      GPU's own work memory, the rows crossing once a pass; Q8_0 and UD-Q4_K_M at 256K + 32K (`-256k` entries); exact
- [ ] Qwen3.8-27B: the vision tower (mmproj: pictures in chat)
- [ ] Qwen3.8-27B decode: time between kernels (launches; graphs), Q6_K head in the silo; two cards for speed (each
      matrix split across both - two crossings a layer, through host memory today)
- [ ] VoxCPM2 speed: the DiT's 9 evaluations a patch as one graph with the Euler update on the GPU (host round trips
      now); batch the guided and unguided rows through the products already, fuse the local attention; streamed answers
- [x] Saved voices (2026-10-10): clone from WAV / MP3 / FLAC / Ogg / M4A, design through the voice-design model, speak by name
- [x] Qwen3-TTS: the draws on the GPU, the frame as one graph (its silo, 2026-10-18): B70 half 70 -> 82 frames/s,
      int8 93 -> 125; the codec's primitives made once a chunk length (a short answer 1.1 -> 0.6 s)
- [ ] Qwen3-TTS: streamed answers (the codec chunk by chunk as frames come); the predictor's attention inside its
      o-projection (~4% a frame); the encoder's primitives by length buckets (an in-context clone's first request
      +0.3 s); the 0.6B checkpoints
- [ ] Music: the two cards together as the reference runs (the language model on one, flow + decoder on the other,
      the windows streamed between them) when chat is not on the B65; `audio start | stop | ps`; 32 kHz output (the
      reference server resamples); the caption rewriter (MiniMax's music-caption-rewriter skill) as an option

## Several models (docs/engines.md, 2026-10-08)

- [x] The split: ns-runtime (the contract: Engine, opaque Session / Decoder / Checkpoint, Sampler, the registry by
      architecture), engines/glm5next (GLM's model description + engine + tools, moved as they were), its kernels
      in kernels/engines/glm5next; the server, the CLI and the prompt cache drive only `dyn Engine`. The same
      numbers before and after: spec-check (2 / 3 / 5 rows, short and long) and batch-check exact, llama.cpp
      parity 0.995209, generate's text identical
- [x] kernels/strata refreshed to the user's intel-arc-0.1.40 (3f37281): GLM unchanged (spec-check, batch-check
      exact, parity 0.995209)
- [x] engines/qwen4exp (the files say `qwen4exp`): Qwen3.8-Flash-Next IQ2_XS on both cards, every weight and expert
      in VRAM (B70 layers 0-38, B65 39-47; 36.5 GiB, 4.7 s from the page cache). The glue
      (kernels/engines/qwen4exp/qwen.cpp) is Strata's verify window (verify.cpp at 0.1.40) per stage, eager, all
      experts planned on the device; the PLE rows hashed and read in Rust. spec-check 2 / 4 / 8 rows (short, 3K,
      12K) and batch-check exact (max diff 0). Decode 37 tok/s, prompt 142 tok/s (8-token windows)
- [x] The chat templates by engine (`EngineKind::chat`: glm_chat, qwen_chat); ns-tok's `qwen35` pre-tokenizer
- [x] qwen4exp: the prompt path (kernels/engines/qwen4exp/prefill.cpp = Strata's prefill.cpp default path: the HC
      reads as BF16 GEMMs, Gemm::native projections, the GDN / QSA chunk kernels, the selection as GEMM tiles, the
      experts grouped on the host and run dequantized to FP16 + oneMKL, the writes fused with the next norm); a
      prompt reads as Strata's does (all but the last token in chunks, the first 256, then a window). 3K 702 tok/s
      (2048 chunks) / 805 (4096), 12K 1,023 tok/s (was 142). Strata's own output on the same ids: identical text
      on a short prompt; 3K identical for ~65 tokens (Strata on one B70 computes its non-resident experts on the
      CPU, so not bitwise there). spec-check 8 rows and batch-check still exact
- [x] qwen4exp at Strata's own numbers (INTEL_PERFORMANCE.md, benchy v1 on the B70), one card: the MTP draft layer
      (kernels/engines/qwen4exp/mtp.cpp = Strata's MtpDrafter, NS_QW_MTP=<mtp rt dir>; --spec 4 --spec-min-p 0.5 as
      NS_QW_SPEC / NS_QW_SPEC_MIN_P), the window / commit / drafter as SYCL graphs a session (recorded when it is
      made), the cold experts in pinned host memory read over PCIe by the plan (resident_plan_set_mirror; ranked by
      Strata's expert profile, NS_QW_EXPERT_PROFILE), greedy picks on the GPU (Sampler::greedy). 20 / 2,185 / 8,000 /
      40,000 tokens: prompt 62 / 795 / 1,180 / 1,254 tok/s (Strata 60 / 745 / 1,050 / 1,117), decode 76 / 80-87 /
      82-89 / 70-75 (70 / 77 / 78 / 72). Two cards are slower (the B65 runs a layer at half the B70's speed)
- [x] qwen4exp served (2026-10-08): the chat template, the prompt cache (the drafter's K/V in the session state),
      the Coder IQ1_M (256 experts: the count a parameter; its expert blobs to 2.5 MiB: 4 MiB staging) and Swift 1.5
      (its F32 router converted to BF16 at load), the projection modes (Strata's cvec kernel, `cvec.cpp`; the same
      text as Strata's). Strata no longer serves: the Open WebUI switcher and the H3 studio start nextsycl
- [x] `nextsycl models` (list / add / download / remove / enable / disable): one registry the switcher and the
      studio's mode file read
- [x] qwen4exp's sampled decoding coupled (Strata's STRATA_SPEC_COUPLED): a sampled request's rows drawn on the
      GPU, Philox(seed, position), and each draft drawn from the draft layer with the same chain and the uniform of
      the row that verifies it. 18 requests (3 prompts x 3 seeds, 400 tokens), host draws vs coupled: 0.7 63.6% ->
      68.9% of drafts accepted, 56.6 -> 59.6 tok/s; 1.0 59.9% -> 70.1%, 55.4 -> 58.7. Greedy unchanged (the same
      text); a request's `seed` replays its text. NS_QW_COUPLED=0: the host draws
- [x] Tool calls on Qwen3.8-Flash-Next: the template's tool path (ns_tok::qwen_chat with the request's tools, the
      `tool` role, earlier calls), the calls parsed out of the answer (qwen_tool_calls) into OpenAI's tool_calls,
      arguments typed by the schema, held back from the stream; a weather round trip (call, result, answer) through
      the switcher, streamed and not
- [ ] GLM-5.3's tool path (its template's <tool_call> form)
- [ ] qwen4exp's decode window, 2 ms behind Strata's. The same 2,185 ids, greedy, fresh, 169 drafts accepted in
      both: Strata 87 rounds in 3,182 ms (36.6 ms a round: its window ~28.7, commit 3.6, drafting 3.6; 80.4 tok/s);
      here the window 30.5 on average (T=4 31-33, T=3 28, T=2 25, T=1 22), commit 0.8, drafting 3.1 - about 35 ms a
      round, 79-86 tok/s. The window's 2 ms need a kernel-by-kernel profile of both
- [x] qwen4exp's first pass (a model just loaded decoded 10-20% slower than the same text again): the PLE rows. A
      window reads 16 rows a token (64 at T=4) from the 27 GiB table, hashed from the token's n-grams; read one after
      another, the rows not in the page cache came off the SSD in turn (~6 ms a window) - and this box's page cache
      cannot keep 63 GB of model. posix_fadvise(WILLNEED) on all of a window's rows first: with the files dropped
      from the page cache 71.8 -> 83.9 tok/s (2K benchy ids), warm 86.0 / 86.1. NS_QW_PLE_PREFETCH=0 off. (Not the
      IOMMU, not the GPU: an ns_touch of every expert at load was tried and removed)
- [x] qwen4exp's VRAM on one card: 6.2 GiB free after the weights load, 1.2 GiB once the sessions (two, 128K + 32K),
      the draft layer and the prompt path's buffers are made and a 40K prompt has run - the planner's 1.5 GiB guard.
      Nothing left to give the experts (the Coder's 2.5 GiB in host memory are those buffers)
- [x] qwen4exp on both cards (every expert in VRAM; the split now leaves each stage its prompt buffers, and the head
      and draft layer a card that takes every layer): slower than the B70 alone - Coder warm 2K / 8K / 40K 70.8 /
      69.6 / 70.7 tok/s (B70 first) and 58.2 / 54.7 / 53.5 (B65 first) vs 77.5 / 75.9 / 77.2; IQ2_XS 70.6 / 68.5 /
      66.8 vs 83.0 / 81.3 / 75.9. One card stays the default
- [x] The GLM-only kernels out of the shared part: glm.h, engines/glm5next's ffi.rs and ops.rs

## 256K context (plan: docs/256k-context.md, 2026-10-07)

- [x] 1. Per-slot context (`--ctx 262144,32768`: a session each; a request goes to the smallest free one it fits,
        else waits; a checkpoint restores into any session as long; its tokens end at its session's context). 256K
        served: 253,308 tokens read in 271 s (933 tok/s, 29.6 Wh), decode at that depth 14.5-15.6 tok/s, a short
        request in the 32K session at 21 tok/s; the attention reserve 3.8 GiB (B65 1.58, B70 2.21), ~320 experts
        fewer in VRAM, 0 on the file; the checkpoint 3.5 GiB; a follow-up on the document in 4.4 s (reused from it)
  - [x] 128K in generate: the prompt at 998 tok/s (126 s), the answer right, stages ~3.9 s a chunk to the end, 0
        experts on the file. Decode at that depth was 13.0 tok/s (21-22 short): per layer and pass the indexer's
        top-k 330 us a row (one histogram's counters took every add; the selection written with four collectives
        a tile) and MLA's attention 1,047 us (a work-group walking 2,051 cells a load at a time). Now 32 histogram
        copies and a one-pass selection (45 us, the same selection), and a decode-width attention kernel (a
        sub-group a cell, 16-byte loads, 4 cells a step: 444 us): 17.1 tok/s at 128K, exact (spec-check,
        batch-check, the same text)
  - [ ] Decode at depth, what is left a layer: the indexer's projections (~300 us), attention 444 us (each of the
        64 heads' work-groups reads the same 2 MB of cells)
- [x] 2. A needle check: `nextsycl bench --needle` - 9 of 9 found at 10 / 50 / 90% of 32K, 130K and 249K
        (docs/benchy/needle-2026-10-07-f16.md; 249K prompts read in ~267 s). Indices: positions are int32 cells,
        every size and product in the kernels int64 - no limit below 2^31 tokens
- [x] 2b. Chunk sizes: the 12K prompt read in chunks of 2048 gives the same text as 4096; 3072 differs at one
        word ten tokens in (oneMKL tiles by the row count: the sums' order moves, a near tie flips)
- [x] 3. NS_KV=q8: the latents as [16 fp16 scales][512 int8] a row (544 bytes vs 1,024), written by ns_to_q8row,
        read by the decode kernel (a lane's 32 values one block) and gathered to fp16 for the prompt's GEMMs. Exact
        within itself (spec-check, batch-check). Against llama.cpp at 3K: final logits cosine 0.99521 vs fp16's
        0.99640, the same top 5. 12K prompt 852 tok/s (= fp16); 128K: 1,019 tok/s, decode 17.2 at depth (fp16
        17.1), the attention reserve 0.95 GiB vs 1.63. The needle on q8: below
- [ ] 3b. The indexer's pooled keys in fp16 (128 -> 64 bytes a token and layer); a 4-bit latent form
- [ ] 4. The indexer fused (XMX scores, the heads' sum and the top-k in one kernel; no T x H x pools scores)
- [x] 5. A disk tier for the prompt cache: checkpoints pushed out of memory written to NS_CACHE_DIR (32 GiB),
        mounted from there when they are the best prefix; emptied at start (a checkpoint fits only its process's
        sessions)
- [ ] 6. Serve it: NS_CTX per slot, the HTTP limit, the tokenizer on ~1 MB, the client's context setting

## Decode, what is left (2026-10-07: 18-19 tok/s, MTP on)

Per token: routed experts 27.7 ms (the kernel ~0.3 ms a layer-pass of the ~1.2: the rest waits on PCIe copies of the
misses), KDA 10.9 (its products at ~613 GB/s), MLA 4.7, the draft block 3.2, the shared expert 2.1, hc 1.5.

- [x] An arriving expert's gate/up launched once its gate | up bytes are in, its down once the rest is (two copies up,
      moe_grouped in two phases) - +1% (most misses are prefetched now; little demand wait is left)
- [ ] The card swap (below) - the misses' copies at x16

## 3D + HunyuanImage speed (paused 2026-10-16, branches not merged)

Four worktree branches, each tuned in its own silo, parity re-checked at the port's levels; none merged or
deployed. To resume: merge each, then workspace clippy -D warnings + cargo test, clean timings (B70 and B65, no
profiling), README speed lines and cards' vram_gib, deploy.
- [ ] `worktree-agent-aaf0b95e0fbb9cdd5` TRELLIS.2/Pixal3D (WIP c7918ca): helmet 1024 79.8 -> ~61.5 s (silo GEMMs with
      fused epilogues + layer norm, as-stored weight upload, mesh work on a CPU thread beside the texture flow).
      Before merging: re-run ~/src/t2check.sh (the reorder, as-stored loads and nmap reuse are not re-checked; shape
      sampler 6.96e-3 a little above ~5e-3), measure `--opt-sage` and fix its help text (quotes unmeasured
      numbers), document NS_M3D_T2_SAGE, B65/512/Pixal3D timings. Blotches = inward-facing small patches after
      cluster/decimate (`tools::orient` signed volume); fix orientation or set doubleSided for this engine.
      `--opt-fov` is refused by `model3d gen` at load though the README shows it.
- [ ] `worktree-agent-a7f572630a67e3cb5` Hunyuan3D (c77c69b, d7dffd0): 2mini 4.2 -> 2.4 s, 2.1 textured 48.2 -> 36.9 s
      (B70); flash self-attention default, zero-context cross-attention = bias, threaded grid, silo norms/GEGLU,
      opt-in NS_M3D_HY_INT8. Left: B65 re-bench with the silo, clean B70 run, parallel bake grow/back-projection.
- [ ] `worktree-agent-a6710f7a3d93bd3be` HunyuanImage 2.1 (2e0671c, 4083027, WIP 833fb7c): distilled 1024 3.9 -> 2.5 s,
      base 32.1 -> 20.2 s (Q8_0 read as int8 by oneDNN, fused GELU/gate, CFG batch, VAE group norm). The int8 mode
      (NS_HI_INT8) is approximate (PSNR 23.5 dB): fix or drop it. Full cargo test not run.
- [ ] `worktree-agent-aef5d2f5a8e0caf76` rigging (2c4dfdb, e9bb061, 43273a4, WIP b5d27c9): fox AnimateAnyMesh 12.7 ->
      ~8-9 s, UniRig 12.5 -> 6.8 s, RigNet 2.4 -> 0.7 s. Left: time after the WIP commit on both meshes.
      RigNet joint count varies run to run (19-26): `crates/mesh` decimate builds its queue from HashMap keys -
      sort them.
- [ ] The front door can't plan for GPU processes it doesn't manage (an agent's TRELLIS run goes 0 -> 23 GB in
      seconds): hold /tmp/ds2run.lock or keep tests off cards the front door uses.

- [x] Audio servers leaked card memory per request - fixed 2026-10-17: conv.cpp's oneDNN convolutions each kept
      a library-mode scratchpad (sized by the signal: GBs at 24 kHz) and a primitive was made per clip length. Now one
      shared user scratchpad + at most 256 shapes; a Breeze clip went from +6.3 GB to +0.5 GB, flat over clips. The
      retire guard stays (it no longer fires). nsd.cpp's per-row caches measured 2026-10-17: ~2 MiB a new shape
      (kernels, not scratchpads); now kept to 512 shapes a map (bound(): the queue drained, the map emptied).

- [ ] Review `docs/proposals/speech-batching.md`: several speech requests in one engine's decode step (Breeze
      first; two servers a card measured a loss, 1.54x -> 0.65x).
- [ ] Voxtral TTS cloning without its encoder, on the GPU: `docs/proposals/voxtral-encoderless-clone.md` (phase 2
      of the port; shipped only if it beats the nearest preset on speaker likeness).
- [ ] Drive moves miss an engine's sidecar files (2026-10-17: deepseek-v4-flash's `deepseek-v4-flash-mtp.gguf` and the
      `00046-of-00046.safetensors` it is made from sit beside the first shard, found by convention, not named in the
      registry - moved by hand). A move should take the files an engine looks for beside its own (an `ArchFiles`
      list from the engine, or every file in a folder only that model uses).

## To try

- [ ] Swap the cards' slots: the B70 to the x16 slot, the B65 to Gen4 x4 - then NS_SPLIT=15 (the B65's 12 MoE layers
      all resident, no swaps over its slow link; the B70's swaps on x16). Simulated (reference/expert-cache/splits.py)
      copy time a pass 5.9 ms vs 8.8 at today's best; with today's even split it would be 18.6 (worse). Measure with
      `nextsycl bench` after.
- [x] Several requests at once (branch `batching`): forward_batch + an engine thread with NS_PARALLEL sessions -
      bit-exact; 2 clients 18.1 -> 20.3 tok/s in all, the second's first token 10.4 -> 2.0 s
- [x] Batch: MLA's projections once for all rows (mla_batch) - +3% (24.1 -> 24.9 tok/s for 2): the batch is bound by
      its experts - two conversations want ~15 distinct experts a layer, not 8 (49 ms a 2-row pass of 90)
- [x] Batch: a prompt read in groups between rounds - 4 chunks (16K tokens, ~17 s) while others decode or wait, 8
      alone (a request arriving meanwhile waits one group); the GPUs shared by time while others decode (after a
      group of t seconds they decode for t). A 256K prompt read at once held every other request for 4.5 minutes;
      one decode step a group gave a chat 0.23 tok/s. Measured: a chat sent 20 s after a 253K prompt answered in
      55 s (it waited one group, 19 s; then 2.9 tok/s), the long prompt 304 s vs 271 alone. Checkpoints at the stops
      as before
- [x] The chat's decode beside a prompt read was 2.9 tok/s: a short prompt read after a long group reset the
      decode share to its own second (now the round's reading in all). Now 17.9 tok/s beside a 253K read, the chat
      done 35 s after it was sent (19 of them waiting for the group in progress). The big arena also stays with the
      prompt while one is read (`hold_arena`: no lending back and forth at each switch)
- [x] A request arriving mid-group waited for the group: a prompt read alone now goes in one pipelined read that
      stops at a chunk's end once a request waits (`feed_until`; groups of 8 alone had cost 8%: 294 vs 273 s at
      253K); the shortest read goes first and a request that starts decoding gets a group's time before the next
      group. A chat sent 20 s into a 253K read: answered in 9.8 s (was 258 s that morning), 18.4 tok/s; the long
      prompt 280 s vs 273 alone; the window holds back long reads only (it had made a second short request wait 11 s for
      its first token)
- [x] The disk tier, measured: a 256K prompt's checkpoint pushed out by a 128K one, its follow-up mounted from the
      file - 4.5 s, the right answer
- [x] The disk tier outlives the server: a subdirectory per fingerprint (the model file and size, the cache's form,
      MTP), the tokens beside each file, a stop writing the checkpoints still in memory; unused for 24 h (or past
      32 GiB, least recently used first) removed. A 12K checkpoint from the 64K mode mounted by the 256K mode
- [x] Decode, from Strata's lessons (2026-10-07): the GPUs are busy ~all of a decode (summed device time = the wall
      time) - routing on the device or graph capture would save little; the misses' copies are the cost (~16
      swaps a token). The q8 latent cache by default (~100 more experts in VRAM in the 2 x 64K server: benchy the
      same or a little faster - docs/benchy/v1-2026-10-07-q8.md). Pinning experts by a usage profile LOST in
      simulation (reference/expert-cache/pinning.py, the other topic's profile: 25% pinned +12% misses, 90% +140%);
      filling VRAM by the profile at load won the first answer: decode's requests counted, saved at a stop
      (NS_EXPERT_PROFILE, ~/.cache/nextsycl/prompts/expert-profile.txt, older halved each save) - a new topic's first
      256 tokens 3,951 -> 3,561 swaps, 23.2-23.5 -> 24.0-24.6 tok/s
- [x] Decode: missed experts on the CPU (reference/cpu-expert: ggml's AVX2 IQ2_XXS / Q2_K dots in Rust, the token
      quantized to int8 per 256, cosine 0.99997 to float). A 9950X, 8 threads of a spinning pool, the expert cold
      from DRAM: 138 us an expert-token (a copy up ~270 us), 227 / 341 us for a 2 / 3-row verify pass. But the
      ceiling is small: with every miss free (NS_FREE_MISSES=1, a measurement - wrong output) decode without MTP
      goes 18.8-19.0 -> 21.3-21.6 tok/s, +13%: prefetch and the async swaps already hide most of the copies. A CPU
      share would win a part of that (CPU-computed experts never come up, 8 cores spinning through decode) - not
      built. The card swap has the same ceiling
- [x] Decode's Q8_0 products (the KDA projections): Strata's wide32 kernel already has the aligned loads (load16_a2).
      Measured alone (reference/mmvq-bw.cpp, 8192 x 4096, random weights, cold): B70 488 / 551 / 538 GB/s at 1 / 2 /
      3 rows - 80-90% of its ~608; B65 374 / 384 / 356 (~62%: its fewer units' decode). Lifting the B65 to the
      B70's share would save ~1-2% of decode: not pursued. (The ~330 GB/s seen in the profile was both cards and
      all six projections, the small ones included.) Lesson: a constant fill is compressed by the GPU's memory -
      bandwidth tests need random data; and ns_copy_to is queued - its host buffer must outlive it (a bench that
      freed it faulted the B70, engine reset 4, recovered)
- [x] Sampling at a temperature sorted the whole vocabulary (154,880) for its top 256 a token (~2.5 ms): now a linear
      selection, then the 256 sorted (the same order, the same tokens - the drafts accepted matched exactly). Decode
      at temperature 0.7 21.3-21.6 -> 22.7-23.0 tok/s, at 1.0 20.4-20.9 -> 21.6-22.2 (greedy 23.0-23.8)
- [x] Prompt-lookup drafts (NS_NGRAM=K, off by default): the up to K tokens that followed the last 3 where they
      occurred before, verified in one pass. Exact, and ~90% accepted on a copy-heavy answer (adding comments to a
      file: 902 of 979 at K=4) - but slower at every K (17.46 tok/s without, 16.85 / 17.13 / 16.87 at K = 2 / 3 / 4):
      a 5-row pass took ~280 ms against a 2-row one's ~110 (2.5x for 2.4x the tokens) - each row brings its own 8
      experts (swaps +11-15%), the pass's cost grows almost with its rows. The draft block's 2-row passes (93%
      accepted on that answer) are the better trade on an MoE
- [x] A real bug on the way: verify passes of 3+ rows drifted at long context (spec-check --rows 3 at 3K: 3.2e-2).
      The indexer's ring of the last 4 tokens' keys (slot pos % 4) - a 3-row pass's rejected rows overwrote slots
      of positions the next pool still needed. Now 8 slots, every row of a pass written: 2 / 3 / 5-row passes exact
      at short and long context. NS_DRAFTS=2 was affected too. Disk checkpoints of the old layout: fingerprint nsck2.
      spec-check: --rows R (2..5), --layers --at N --row k, tensors matched by name
- [x] Speculative sampling at a temperature (on; NS_SPEC_SAMPLING=0 for the argmax drafts): the draft sampled from
      the draft block's distribution (the request's temperature and top-p), kept with min(1, p/q), else a token
      from max(0, p - q) - what is committed is distributed exactly as plain sampling; greedy is unchanged (the
      same text). Three prompts x temperature 0.7 / 1.0 x 384 tokens (docs/benchy/spec-sampling-2026-10-08.txt):
      acceptance 61.6% -> 65.0%, 20.37 -> 20.59 tok/s on average; the free-running story most (54% -> 66% at 1.0),
      a short poem at 0.7 lost (noisy). A sharper draft distribution (NS_SPEC_DRAFT_TEMP 0.5 / 0.25: 65.8% / 64.1%)
      the same within the noise. The sampler is a trait now (ns-runtime's Sampler: sample, dist, uniform, record)
- [ ] Decode is spread out now (per token: experts' kernels, KDA 10.6 ms, MLA 4.9, the draft 2.5, the shared expert
      2.2): no single kernel holds a big share. Levers left: more VRAM (fewer misses: <= 13%), MTP acceptance
- [ ] Batch: the draft block in batches; per-request energy (concurrent requests share the counters - each counts
      both)

## LogProbChain (an API option)

A request option `logprob_chain` (beside `logprobs` / `top_logprobs`): logprobs corrected for what the model is
only echoing from earlier in its own turn. The thinking tokens skew the answer's logprobs: a token the thinking
already wrote comes out near-certain because the model copies it, not because it is sure of it.

- [x] v1 (2026-10-06): `logprob_chain: true`; the attention = the mean over heads and MLA layers of a one-token
      pass's softmax (Glm::capture_attention); chained = logprob + sum over equal turn tokens of attention x their
      own logprob; `chain` on each entry (with the top 3 echoes) and `chained_logprob` on each alternative
- [ ] The mean dilutes: an echoed token gets 1-3% of the attention while the turn gets 20-30% - try the max over
      heads, the heads that attend most to the turn, the last layers only
- [ ] For each output token X, one attention vector over the context: combine the heads of the attention layers -
      experiment: all MLA layers averaged, the most informative layers only (by entropy or by how peaked they are),
      the last layers, weighted by head; MLA's absorbed scores (q~ . c) give per-position weights cheaply; KDA layers
      have no attention matrix (only a state) - leave them out or approximate
- [ ] For X's candidates (its top logprobs), any candidate that equals a token at a position of this turn (thinking
      or answer generated so far) that X attends to: skew its logprob in proportion to THAT earlier token's own
      logprob times the attention weight on it (an echo of a confident earlier token is discounted; of an uncertain
      one, kept low) - the exact formula is part of the experiment
- [ ] Keep each generated token's own logprob (already computed for `logprobs`) so the chain can look it up
- [ ] Return the chained logprobs beside the raw ones (e.g. `chained_logprob` on each entry), and say which earlier
      positions dominated
- [ ] Validate: questions with known answers, with and without thinking; does the chained confidence of the final
      answer track correctness better than the raw one (calibration)

## Speed, later

- [x] Prompt chunks read host-slot experts in place over PCIe (no swaps); decode still swaps (faster there: 12.5 vs
      11.2 tok/s with NS_DECODE_DIRECT=1)
- [ ] Expert swaps at decode: 32 ms/token with MTP (2-row passes touch more experts). Strata's answer (its 2.6 -> 40.9 tok/s on
      the B70): the GPU reads missed experts straight from pinned host memory in the expert kernel (the grouped
      kernel already takes a pointer per expert - pass the host slot's address), a share of the misses (pcie_frac
      ~0.55) and LRU admission for the rest. Pinned memory belongs to the context that allocated it: each part reads
      only its own mirror (Strata #1054 hung two B70s on a cross-context fill)
- [x] Deeper drafts: NS_DRAFTS=2 chains the draft block on its own output, a 3-row verify - exact (the same greedy
      output), 2.36 tokens a pass vs 1.83 (the 2nd draft accepted 71%), but a 3-row pass costs 33% more (3 tokens'
      experts, the block run twice): 18.4 vs 19.1 tok/s. One draft stays the default
- [ ] Launch overhead: SYCL graph replay for the decode step
- [ ] Prefill speed

## Later

- [ ] IQ3 variants of GLM (NOTES.md)

- [ ] Maybe (2026-11-22, the user: on hold): **embed the silos and their variants in the binary.** It is a
  convenience for people who install a single file. It changes nothing for a contributor who writes code (they
  build anyway), so it is not needed for the variant workflow. Today 38 files, 170 MB in `dist/silo/` (about 14 MB
  compressed, against a 698 MB binary).
  - Build: `build.sh` packs each `libnextsycl-<arch>[@<variant>].so` plus its `variant.yml` into a compressed archive
    inside the binary, with an index (arch, variant, match, settings). This is the same mechanism that already embeds
    the kind libraries and the wfe pages.
  - Load: choosing a variant reads only the index. Only the silo an engine actually loads, plus its matching variant,
    is unpacked into a memfd and dlopened (`crates/sys` already does this for the kind libraries).
  - Override: files in `dist/silo/` beside the binary win over the embedded ones (`NS_SILO_FROM_DISK=1` forces disk),
    so a new variant can be tried without a rebuild.

- ACE-Step base checkpoint (acestep-1.5-base: lego, base text-to-music) makes noise on SYCL; turbo is fine (2026-10-24).
  - Symptom: 50 steps, any guidance (1, 3, 7): rms 0.6 (turbo 0.13), Whisper hears no speech. Lego is the base model with a source, so it fails too.
  - Ruled out: guidance / the null pass (cfg 1 is noise too); the latents' scale (final rms 1.055 base vs 1.031 turbo, velocities 1.1-1.6 throughout); the planner
    (turbo with it off still sings); the instruction text (built per task, as on CUDA); the two ported kernels (the turbo path runs them every step); buffer
    aliasing between the conditional and null passes (`cond` allocates per layer); the schedule (1.0 -> 0.058 -> 0).
  - Suspects, in order: the base checkpoint's config / tensors handled differently from turbo (the `turbo` flag branches in few places); something only the 50-step
    sampler exercises (bf16 rounding over many steps); a latent bug in the turbo path 8 steps hide.
  - Next: produce the reference's per-step dumps (`reference/acestep/ref.py` needs PyTorch + the ACE-Step package, not on hardac1) and compare layer by layer with
    `nextsycl audio check <dump dir> --model acestep-1.5-base --stages guided`; the first diverging layer of the first step is the bug.
  - Until then: cover, repaint and edit (turbo) are checked on the B70; lego and the base model are not (model-cards/guides/acestep.md says so).
