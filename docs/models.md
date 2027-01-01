# Supported models

[← nextsycl](../README.md)

What `nextsycl models search` lists and `nextsycl models pull <id>` installs: a model card each
(`model-cards/<kind>/<id>.yml` - direct links, sizes and SHA-256, the registry settings, the prompt guide; read at
run time, not built in: [model-cards/README.md](../model-cards/README.md)). **Checked**: compared stage by stage with a reference run on the same files. **Served**:
running in daily use here, with its speed measured. **Listed**: in the catalog, not yet run on this machine.

**Language** (`nextsycl llm`)

| id | model | engine | size | status |
|---|---|---|---|---|
| `glm-5.3-flash-uncensored`, `-128k`, `-256k` | GLM-5.3-Flash uncensored IQ2, 64K / 128K / 256K context, tool calls (its `<tool_call>` form) | `glm5next` | 89.9 GiB | checked (llama.cpp), served on both cards |
| `glm-5.3-flash-reap50-iq3m`, `-iq3m-256k`, `-iq3m-512k`, `-iq3m-1m`; `-q3km`, `-iq4xs`, `-q4km` | GLM-5.3-Flash REAP-50 (144 of 288 routed experts kept; patrickbdevaney's fork layout), 64K / 256K / 512K / 1M (needles found at 248K and 1,018K), tool calls; [docs/ports/glm53-reap50.md](ports/glm53-reap50.md) | `glm5next` | 67.2 / 73.4 / 82.0 / 92.5 GiB | IQ3_M served on both cards (spec-check exact); the others listed |
| `deepseek-r1-iq1s` | DeepSeek-R1 671B UD-IQ1_S, 32K: experts in VRAM, pinned RAM (on the CPU) and the NVMe | `deepseek2` | 130.6 GiB | checked (llama.cpp), served on both cards |
| `deepseek-v4-flash-iq2m`, `-256k` | DeepSeek-V4-Flash 284B UD-IQ2_M, 128K / 256K + 32K: sliding window + compressed attention (CSA / HCA, the lightning indexer), mHC, experts in VRAM and pinned RAM, MTP drafts (the original checkpoint's draft block, converted after the pull); a needle found at 35K, 140K, 261K and 1,071,766 tokens | `deepseek4` | 88.3 GiB | checked (llama.cpp), served on both cards |
| `deepseek-v4.1-flash-iq2xxs`, `-fast` | DeepSeek-V4.1-Flash-1017 (Unsloth UD-IQ2_XXS), 128K: V4's attention with the indexer at ratio 1/2 and shared compressed keys, mHC, the Engram (n-gram rows from the table inside the file), experts in IQ1_S-Q2_K by layer on the std kernels (bit-exact against ggml), pictures through the vision sidecar; `-fast`: cold low-weight experts left out and attention in q4_K (tg ~25 against ~14 tok/s sustained, perplexity +3-5%); [docs/ports/deepseek41-unsloth.md](ports/deepseek41-unsloth.md) | `deepseek41` | 146 GiB of experts + 126 GiB Engram | checked (ggml's dequantize_row_*), served on both cards |
| `deepseek-v4.1-flash-q2kxl`, `-fast`; `deepseek-v4.1-flash-iq1m`, `-fast`; `deepseek-v4.1-flash-q3kxl` | other quants of the same model (secondary; [docs/ports/deepseek41-unsloth.md](ports/deepseek41-unsloth.md#other-quants)): UD-Q2_K_XL steadier on long answers, tg 4.5-4.7 exact / 16.7-17.0 `-fast` (2026-10-23, the novel prompt; 8.8 / 19.2 on 2026-10-22 with the files just written to the QLC drive, which reads aged data slower); UD-IQ1_M experimental (perplexity +9%, repeats from ~5,000 words, as in llama.cpp), tg 16.2 / 25.8; UD-Q3_K_XL near the original, tg ~4.4 | `deepseek41` | 178 / ~122 / 253 GiB of experts + the Engram (126 GiB Q5_K / 103 GiB IQ4_NL / 189 GB MXFP8) | checked (IQ3_S split-Q8 against float32); served on both cards |
| `deepseek-v4.1-flash-xq`, `-fast` | DeepSeek-V4.1-Flash-1017 XQ v3, uncensored (IndrasMirror; routed experts each Q3_K / Q2_0 / PTQ1_0, 2.09 bits a weight), 128K, tg 10.7 exact / ~22 `-fast`, pp 162-410 (2.5K-10K); on long multi-turn chats `-fast` looped and exact lost the thread where UD-IQ2_XXS did not: files deleted 2026-10-23, cards kept; [docs/ports/deepseek41-xq.md](ports/deepseek41-xq.md) | `deepseek41` | 142 GiB of experts + DeepSeek's Engram (2 x 101.5 GB) | checked (each type against the host); retired |
| `deepseek-v4.1-flash-vq` | the earlier VQ GGUF (1.6-bit experts; repeated itself past ~2K tokens): file removed, card kept; [docs/ports/deepseek41.md](ports/deepseek41.md) | `deepseek41` | 105.8 GiB + 203 GB Engram | retired |
| `ling-3.1-flash-1019-iq1m` | Ling-3.1-flash-1019 (inclusionAI, MIT; bartowski's IQ1_M: 72 layers, Kimi Delta Attention 7:1 gated MLA, 512 experts top 8 in groups), both GPUs, the experts beyond ~45 GiB of VRAM in 44 GiB of pinned RAM, an 8 GiB warm tier and the SSD (the next layer's likely experts read ahead); thinking on / off and tool calls (Bailing V3); tg 11.5-16, pp 190-305 (2K-38K); [port notes](ports/ling3.md) | `ling3` | 145 GB | checked (llama.cpp: teacher-forced logits 0.99998, greedy the same to the reference's near tie), card only (not in the front door's registry) |
| `mistral-large-4-iq1m` | Mistral-Large-4-1T-A52B (Mistral, Mistral Ecosystem Open-Weight licence: a hosted-service business needs a commercial licence; unsloth's UD-IQ1_M: 72 layers MLA with NoPE layers and the DSA indexer, 128 experts top 4), both GPUs, the experts beyond the cards in pinned RAM, a warm tier and the SSD; [port notes](ports/mistral-large-4.md) | `mistrallarge4` | 260 GB | **not run yet** (engine compiles and passes its tests; no GPU pass, no parity), card only |
| `minimax-m3.1-flash-iq1m` | MiniMax-M3.1-Flash UD-IQ1_M (60 layers, 128 experts, MiniMax Sparse Attention), both GPUs, the experts beyond ~47 GiB of VRAM in pinned RAM and the SSD; [port notes](ports/minimax-m31.md) | `minimaxm3` | 129 GB | checked (llama.cpp, teacher-forced), card only (not in the front door's registry) |
| `minimax-m3.1-flash-iq2xxs` | MiniMax-M3.1-Flash UD-IQ2_XXS (IQ2_XXS / IQ2_S expert gate and up, else as UD-IQ1_M), both GPUs as IQ1_M; held-out perplexity 8-11% below IQ1_M's, tg ~20% lower; [port notes, round 9](ports/minimax-m31.md) | `minimaxm3` | 135 GB | IQ2_S checked against a host dequantization; card only |
| `minimax-m3.1-flash-iq1m-code`, `-iq2xxs-code` | the two cards with VRAM / pinned memory filled by a code profile (`NS_MM31_PLACEMENT=code`): no measured gain on code, 4-8% slower on prose; [round 9](ports/minimax-m31.md) | `minimaxm3` | as above | cards only |
| `minimax-m3.1-flash-iq1m-draft`, `-iq2xxs-draft`, `-iq1m-vision-draft` | the IQ1_M, IQ2_XXS and IQ1_M vision cards with the DSpark drafter as a q4_K copy made on the machine (`nextsycl llm requant-draft`, 1.2 GB): through a server tg +9-20% on code, prose and documents, -3 to -4.5% on free prose, pp -3 to -9%; the same text; [round 10](ports/minimax-m31.md) | `minimaxm3` | as above + 1.2 GB | iq1m-draft registered (with the Q8_0 drafter); the others cards only |
| `nemotron-3.5-super-q2kxl` | NVIDIA Nemotron 3.5 Super 120B-A12B UD-Q2_K_XL (40 Mamba-2, 40 latent-MoE, 8 attention layers; 512 experts, 22 a token), 32K, MTP drafts; text only (the vision tower not yet) | `nemotronh` | 56 GiB | checked (llama.cpp), served |
| `nemotron-3.5-super-iq1m` | the same, UD-IQ1_M, on both GPUs | `nemotronh` | 43 GiB | checked (llama.cpp), served |
| `nemotron-3.5-super-iq1m-b70` | the same on the B70 alone, the experts that do not fit in pinned host memory (the B65 left free) | `nemotronh` | 43 GiB | served |
| `qwen3.8-flash-next-iq2_xs` | Qwen3.8-Flash-Next IQ2_XS | `qwen4exp` | 63.4 GiB | served (verify passes and batches exact) |
| `qwen3.8-flash-next-iq2_xs-uncensored` | the same with the refusal projection (a control vector) | `qwen4exp` | 63.4 GiB | served |
| `qwen3.8-flash-next-coder-iq1_m`, `-uncensored` | Qwen3.8-Flash-Next Coder IQ1_M | `qwen4exp` | 54.4 GiB | served |
| `swift-1.5-iq2_xs` | Swift 1.5 IQ2_XS (short thinking) | `qwen4exp` | 63.5 GiB | served |
| `swift-1.5-iq3_xxs` | Swift 1.5 IQ3_XXS (short thinking; UkisAI's standard GGUF, both GPUs: pp 612 / 929 at 2K / 8K, tg 53-58 with MTP; the B70 alone 538 / 836, 43-44) | `qwen4exp` | 82.0 GiB | served |
| `qwen3.8-27b-q8` | Qwen3.8-27B Q8_0 (dense: gated DeltaNet + gated full attention), either card, 32K + 8K with a q8_0 attention cache, MTP drafts, pictures (its mmproj) | `qwen35` | 28.4 GiB | checked (llama.cpp), served (verify passes exact) |
| `qwen3.8-27b-q4` | Qwen3.8-27B UD-Q4_K_M, 128K + 32K, MTP drafts, pictures (its mmproj) | `qwen35` | 16.6 GiB | checked (llama.cpp), served (verify passes exact) |
| `qwen3.8-27b-q3` | Qwen3.8-27B UD-Q3_K_XL, 128K + 32K, MTP drafts | `qwen35` | 13.5 GiB | served |
| `qwen3.8-27b-q4-describe` | Qwen3.8-27B UD-Q4_K_M with its vision tower, 16K + 8K, MTP drafts: the describer of `image.describe` (a picture to the prompt that would draw it; [docs/api/image-describe.md](api/image-describe.md)) - the q4 card's files, nothing new downloaded, 19.6 GiB on either card | `qwen35` | 16.6 GiB | checked on hardac1 (a card, not registered) |
| `qwen3.8-27b-q4-dspine` | Qwen3.8-27B UD-Q4_K_M with Tencent's DSpine-b16 drafter (7 drafts, q4_K at load, tables in host memory), either card, 256K + 32K with a q8_0 attention cache; for code: tg 69.9 vs MTP 57.8, prose 49.5 vs 53.3 (B70, server) | `qwen35` | 28.8 GiB | served (registered by hand) |
| `qwen3.8-27b-q8-dspine` | Qwen3.8-27B Q8_0 with the DSpine drafter (5 drafts) on one card, 32K + 8K, prompt chunks of 512; for code: tg 53.5 vs MTP 41.1, prose 38.4 vs 40.3 (B70, server) | `qwen35` | 30.2 GiB | measured, not registered |
| `qwen3.8-27b-q8-256k` | Qwen3.8-27B Q8_0 on both GPUs, 256K + 32K, MTP drafts | `qwen35` | 28.4 GiB | served (verify passes exact) |
| `qwen3.8-27b-q4-256k` | Qwen3.8-27B UD-Q4_K_M on both GPUs, 256K + 32K, MTP drafts | `qwen35` | 16.6 GiB | served (verify passes exact) |
| `muse-glimmer-30b-q8` | Muse Glimmer 30B Abliterated Q8_0 (dense gated attention: 39 sliding-window layers of 2,048, 13 full; post norms, soft-capped logits), 128K + 32K; its DFlash drafter (15 drafts a step, verify rows exact: the same text as without); its reasoning as `reasoning_content` | `muse-glimmer` | 29.1 GiB | checked (llama.cpp, 6K tokens), served |
| `muse-glimmer-30b-q8-b70`, `muse-glimmer-30b-q8-b65` | the same on the B70 or the B65 alone, no drafter (the engine drops it anyway when it does not fit), 128K + 32K | `muse-glimmer` | 26.2 GiB | served |
| `muse-glimmer-30b-q8-b70-draft`, `muse-glimmer-30b-q8-b65-draft` | the same on the B70 or the B65 alone with its DFlash drafter (kept in its own Q4_K / Q6_K blocks), 64K + 16K, prompt chunks of 512; tg prose 78 / 63 vs 18.6 / 16.6 plain, verify exact ([notes](ports/museglimmer.md)) | `muse-glimmer` | 27.7 GiB (30.0 in use) | measured, not registered |
| `muse-glimmer-30b-q4`, `muse-glimmer-30b-q6` | Muse Glimmer 30B Q4_K_M / Q6_K on either card alone (the B70 preferred) with its DFlash drafter (the silo's K-quant products on XMX, verify exact), 128K + 32K | `muse-glimmer` | 15.8 / 21.3 GiB + 1.5 | checked (spec-check 0), served |
| `ripple-65b-ad-q4km` | Ripple-65B-Preview AD-Q4_K_M (Ricursive's dense 65B: 64 sliding-window layers of 1,024, 16 global without positions; gated attention, value residual), both GPUs, 32K; 10.5 tok/s tg, 531 / 409 tok/s pp at 2K / 31K | `ricursive` | 37.7 GiB | checked (CPU reference), not served |

**3D** (`nextsycl model3d`: a mesh from a picture)

| id | model | engine | size | status |
|---|---|---|---|---|
| `hunyuan3d-2mini-turbo` | Hunyuan3D-2mini-turbo: the 0.6B Flux-style DiT, DINOv2-giant, the FlashVDM turbo decoder; shape only | `hunyuan3d` | 3.9 GiB | checked |
| `hunyuan3d-2.1` | Hunyuan3D 2.1: the 3.0B MoE DiT (shape) and the paint model (PBR textures) | `hunyuan3d` | 15.0 GiB | checked |

**Image** (`nextsycl image`; sizes with the text encoder, VAE and tokenizer)

| id | model | engine | size | status |
|---|---|---|---|---|
| `qwen-image-2.1-q8` | Qwen-Image 2.1 Q8_0: text to image (RGBA), edits and compositions of up to 8 pictures | `qwenimage21` | 16.4 GiB | checked, served |
| `hunyuanimage-2.1-distilled-q8` | HunyuanImage 2.1 Distilled (MeanFlow, guidance embedded): text to image at 2K, 8 steps | `hunyuanimage-2.1` | 24.4 GiB (25.3 GiB at 2048x2048) | checked |
| `hunyuanimage-2.1-q8` | HunyuanImage 2.1 Q8_0: 50 steps, a negative prompt's guidance (APG) | `hunyuanimage-2.1` | 24.3 GiB | checked |
| `unlimited-ocr-q8`, `unlimited-ocr-q4` | Unlimited-OCR (Baidu, the DeepSeek-OCR architecture): pages to Markdown, tables as HTML, boxes with `<|grounding|>`; long pages in fixed memory | `unlimited-ocr` | 6.5 GiB (decoder in half) | checked (PIL, deepencoder.py, llama.cpp), served |
| `paddleocr-vl-1.6` | PaddleOCR-VL 1.6 (PaddlePaddle): SigLIP NaViT at the page's size + ERNIE-4.5 0.3B; text, tables, formulas, charts, seals, spotting | `paddleocr-vl` | ~3 GiB (vision float32, decoder half) | checked (transformers), served |
| `olmocr-2-7b-q8` | olmOCR-2-7B-1025 (Ai2, a Qwen2.5-VL-7B fine-tune): pages to Markdown in reading order | `olmocr2` | ~11 GiB (decoder Q8_0, vision float32) | checked (llama.cpp), served |
| `qwen3-vl-8b-instruct` | Qwen-Image 2.1's text encoder (Qwen3-VL-8B-Instruct, int8 ConvRot) writing: image.describe `describer: native` for every qwen-image-2.1 model ([docs/api/image-describe.md](api/image-describe.md)); its files are Qwen-Image 2.1's | `qwen3vl-describe` | 8.6-13.5 GiB | run on hardac1 (a card, not registered) |
| `qwen3-vl-4b-instruct` | P-H3-Image's text encoder (Qwen3-VL-4B, int8 ConvRot, head tied to the embedding) writing: `describer: native` for p-h3-image; its files are P-H3-Image's | `qwen3vl-describe` | 4.9-10.1 GiB | run on hardac1 (a card, not registered) |
| `moss-image-sft-q4kxl` | MOSS-Image-SFT UD-Q4_K_XL (OpenMOSS, Apache-2.0): 5.1B DiT + Qwen3.5-9B text encoder + FLUX.2 VAE; sentences, tags or a JSON layout | `moss-image` | 14.0 GiB | checked, served |
| `moss-image-sft-q8`, `-q6kxl`, `-q5kxl`, `-q4km`, `-bf16` | the same DiT in Q8_0 / UD-Q6_K_XL / UD-Q5_K_XL / Q4_K_M / BF16 (a forward 0.46 s at 1024 whichever: the matrices are expanded to half at load) | `moss-image` | 17 / 16 / 15.5 / 14 / 21.5 GiB | loaded, pictures checked by eye (the reference is the Q4_K_XL file's) |
| `birefnet` | BiRefNet (ZhengPeng7, MIT, Swin-L): `image.remove_background` - the RGBA cut-out and its mask; the 3D engines' remover | `rembg` | 0.4 GiB file, ~3 GiB working | checked (its own code; docs/ports/remove-background.md) |
| `isnet-general-use` | IS-Net general-use as rembg runs it (Apache-2.0 weights, rembg's ONNX file): `image.remove_background` | `rembg` | 0.2 GiB file, ~2 GiB working | checked (rembg 2.0.67) |
| `qwen-image-2.1-turbo` | Official eight-step BF16 shards, research license. Also used for Direct3D normal and clay guides | `qwenimage21` | 30.2 GiB | edit integration |
| `qwen-image-2.1-turbo-q8` | Qwen-Image 2.1 Turbo (Viggle v0.3 merged): 6 steps | `qwenimage21` | 16.5 GiB | checked |
| `qwen-image-2.1-q6k`, `-uncensored-q8` | Qwen-Image 2.1 Q6_K; the uncensored model in Q8_0 | `qwenimage21` | 14.8 / 16.4 GiB | listed |
| `p-h3-image` | P-H3-Image (Pruna AI, MiniMax H3 Community License): MiniMax H3's 50-block denoiser on one latent frame (Pruna's int8 ConvRot file), Qwen3-VL-4B + text connector, the transformer VAE decoder in int8; text to image at 8 MP and edits with up to 8 pictures, 8 steps, no guidance; prompts rendered as written | `p-h3-image` | 26.5 GiB | checked, served (image server) |
| `p-h3-image-q8`, `-lora` | the denoiser as AtomicChat's Q8_0 GGUF (the closest to bf16, 1.6x slower), or MiniMax H3's FL2VA int8 file with Pruna's LoRA on the side path (no second large download, 11 % slower) | `p-h3-image` | 25.5 / 25.5 GiB | checked |
| `minimax-h3-image` (also `-q5`, `-q8`, `-q3`, `-int8`, `-pdmd2`: int8 + the pDMD 2-step LoRA, 2 steps) | MiniMax-H3-Image (MiniMax, MiniMax-H3-Image Community License: hosted service needs MiniMax's written authorization): H3's 50-block denoiser on one latent frame with a six-head output bank, 6 steps, cfg 1; H3's Qwen3-VL 32B text encoder; its 2D transformer VAE decoder; text to image and edits, 1 - 16 MP; Hearthscale's GGUFs (Q3_K read as Q6_K) or Comfy-Org's int8 ConvRot file; [docs/ports/minimax-h3-image.md](ports/minimax-h3-image.md) | `minimax-h3-image` | 15.0 (Q4_K_M) - 23.5 (Q8_0) GiB at 16 MP | checked (ComfyUI written out in torch) |
| `moss-image-sft-q3kxl` (not offered) | UD-Q3_K_XL: its Q3_K matrices are not read yet | `moss-image` | 2.6 GiB | needs Q3_K in the dequant |
| `qwen-image-2.1-q4km`, `-uncensored-q4km` | Q4_K_M | `qwenimage21` | 13.6 GiB | listed (needs Q5_K in the dequant) |
| `qwen-image-layered-q8` | Qwen-Image-Layered Q8_0: one RGBA picture into 3-8 RGBA layers, background first (`image.layers`; auto-caption by Qwen2.5-VL) | `qwenimagelayered` | 25.7-27.9 GiB | checked, served on a build copy |
| `qwen-image-layered-q4km` | Qwen-Image-Layered Q4_K_M | `qwenimagelayered` | see card | listed |

**LoRAs** for Qwen-Image 2.1 (`--lora NAME[:SCALE]`, merged at load)

| id | what | status |
|---|---|---|
| `qwen-image-2.1-uncensored-lora` | the uncensored change, rank 16 | checked |
| `qwen-image-2.1-turbo-lora` | Viggle's 6-step turbo, rank 128 (brings its sigmas) | served |
| `moss-image-turbo-sft-4step-lora`, `-sft-8step-`, `-base-8step-`, `-dmd2-8step-lora` | MOSS-Image turbo LoRAs (akhaliq's 4 steps, lodestones' 8-step DMD for SFT and Base, the DMD2 refinement), rank 128, cfg 1 (bring their steps) | checked |
| `qwen-image-2.1-pruna-8step-lora` | Pruna's 8-step distill (brings its sigmas) | checked |
| `qwen-image-2.1-pruna-5step-lora` | Pruna's 5-step distill | listed |

**Video** (`nextsycl video`: text, pictures, a voice and other clips to video with sound)

| id | model | engine | size | status |
|---|---|---|---|---|
| `minimax-h3` | MiniMax H3: the 50-block FL2VA DiT in int8 ConvRot (the fastest), the Qwen3-VL 32B text encoder (Q4_K_M), video and audio VAEs, the latent upscaler | `video/h3` | 42.6 GiB | served (H3's own engine moved in; checked against it) |
| `minimax-h3-q6k`, `-q4km` | the denoiser as a Q6_K / Q4_K_M GGUF: less of the card, longer clips | `video/h3` | 38.5 / 33.6 GiB | served by H3 |
| `minimax-h3-q8` | the denoiser as a Q8_0 GGUF (a reference form) | `video/h3` | 43.0 GiB | listed |
| `minimax-h3-realism-lora`, `-ref2v-turbo-lora`, `-lms-lora` | LoRAs: realism (people), ref2v in 4 steps, LMS | | | listed (realism: served by H3) |

**Audio** (`nextsycl audio`: songs from lyrics and a description; speech from text)

| id | model | engine | size | status |
|---|---|---|---|---|
| `minimax-music3` | MiniMax Music 3: the 8B semantic language model and RVQ depth decoder (half on the card), the 2.4B flow transformer, the Flow-VAE decoder; up to 6 minutes, 44.1 kHz stereo | `minimaxmusic3` | 26.6 GiB | checked, served |
| `minimax-music3-int8` | the same files, the language model and depth decoder in int8 at load: half the VRAM, 1.7x the frames a second | `minimaxmusic3` | 26.6 GiB | checked, served |
| `yue2-3b-q8` | YuE2-3B Q8_0 (non-commercial, CC BY-NC 4.0): songs with vocals from a style and lyrics, English and Mandarin, a melody / chords score first (sung again with new words over the same score), covers by SheetSage2, up to 6 minutes, 48 kHz stereo | `yue2` | 5.5 GiB | checked on the B65: [ports/yue2.md](ports/yue2.md) |
| `qwen3-tts-custom` | Qwen3-TTS 12 Hz 1.7B CustomVoice: nine built-in voices, styled by an instruction; 10 languages, 24 kHz | `qwen3tts` | 4.5 GiB | checked, served |
| `qwen3-tts-design` | Qwen3-TTS VoiceDesign: a voice made up from a description | `qwen3tts` | 4.5 GiB | checked, served |
| `qwen3-tts-base` | Qwen3-TTS Base: a voice cloned from a recording (its x-vector; with its transcript, in context) | `qwen3tts` | 4.5 GiB | checked, served |
| `libra-tts` | Libra-TTS 0.3B (Apache-2.0): Qwen3-TTS CustomVoice distilled to a low-rank 14-layer talker - eight voices, 16 languages, 12 styles, vocal tags; the same 12 Hz codec; clones experimental | `qwen3tts` (`libra-tts`) | 0.6 GB + codec | checked ([ports/libra-tts.md](ports/libra-tts.md)) |
| `ming3-tts` | Ming-3.0-tts 0.5B (MIT): speech in 7 languages at 44.1 kHz - cloned from a recording and its transcript, designed from a description, 36 built-in voices, emotion / speed / pitch / volume, inline sounds; Qwen2 LM + flow-matching DiT head + AudioVAE | `ming3` | 2.6 GiB | checked, served ([ports/ming3-tts.md](ports/ming3-tts.md)) |
| `ming3-tts-int8` | Ming-3.0-tts 0.5B with the flow transformer's weights in int8 on the matrix engines (a precision option: clone likeness -0.004; B70 132 / B65 103 frames/s against 88 / 58) | `ming3` | 2.5 GiB | checked ([ports/ming3-tts.md](ports/ming3-tts.md)) |
| `voxcpm2` | VoxCPM2 2B: speech in 30 languages at 48 kHz - plain, designed from a description, cloned (with a transcript: continued); MiniCPM4 language models, a local flow-matching DiT, AudioVAE V2 | `voxcpm2` | 4.6 GiB | checked, served |
| `fireredtts3` | FireRedTTS3 Base: speech cloned from a recording and its transcript, 24 languages and 21 Chinese dialects at 24 kHz; Qwen3-1.7B backbone, flow-matching head, RedAE codec, CAM++ speaker embedding (Apache-2.0) | `fireredtts3` | 5.5 GiB | checked, served |
| `gepard` | Gepard 1.1: quick speech in English, Spanish, Portuguese and Dutch at 22.05 kHz, 42 preset voices or a voice cloned from a recording (no transcript); a 0.5B Qwen3.5 backbone drawing a whole NanoCodec frame a step (Apache-2.0; the codec NVIDIA Open Model License) | `gepard` | 2.0 GiB | checked |
| `dots-tts` | dots.tts SOAR 2B (Apache-2.0): 48 kHz cloning from a recording, with its transcript (continued) or without (its speaker vector); Qwen2.5-1.5B over continuous AudioVAE patches, a KV-cached flow-matching head (10 steps, guidance 1.2), CAM++ | `dotstts` | 8.5 GiB | checked: [ports/dots-tts.md](ports/dots-tts.md) |
| `dots-tts-mf` | dots.tts MeanFlow: SOAR distilled to 4 flow steps, guidance in the weights (one branch); the same likeness, ~2x SOAR's patches a second | `dotstts` | 6.0 GiB | scored: [ports/dots-tts.md](ports/dots-tts.md) |
| `dots-tts-mf-1step` | dots.tts one-step: a patch from one flow evaluation, no guidance - the fastest dots.tts (~14x real time on a B65) | `dotstts` | 5.5 GiB | scored |
| `dots-tts-mf-2steps` | dots.tts two-step sCM (TrigFlow denoise / re-noise, tau 1.3) | `dotstts` | 5.7 GiB | scored |
| `auk` | AuK 1.5B (Tencent Hunyuan, MIT; text encoder Qwen2.5-Omni-3B, Qwen Research License - non-commercial): zero-shot cloning from a recording in one pass, or a voice from a description; 24 kHz; flow-matching DiT + BigVGAN VAE; B70 3.8 x real time, B65 2.6 (warm); `auk-int8` card 4.2 / 2.8 | `auk` | 11.8 GB + Thinker 10 GB | checked: [ports/auk.md](ports/auk.md) |
| `voxcpm2-int8` | the same files, the language models in int8 at load | `voxcpm2` | 4.6 GiB | checked, served |
| `breeze-tts-2` | Breeze TTS 2 (~3B, Q8_0 GGUF): English and Chinese at 24 kHz - voices designed, cloned (recording + transcript) or directed (a clone + an instruction), vocal events; weights and outputs non-commercial (BreezeBlue license) | `breezetts2` | 3.4 GB + codec | checked |
| `vibevoice-1.5b` | VibeVoice-1.5B (Q8_0 GGUF): long-form speech of up to four speakers in English and Chinese at 24 kHz, each voice cloned from a recording (no transcript); MIT, with Microsoft's responsible-use terms | `vibevoice` | 3.9 GiB | checked |
| `breeze-tts-2-q4` | the same model from the Q4_K GGUF (a 2.2 GB download; the same memory on the card; the 4-bit text encoder is 1e-1 from upstream - a word can slip) | `breezetts2` | 2.2 GB + codec | checked |
| `s2-pro` | Fish Audio S2 Pro (~4.6B Dual-AR, Q8_0 GGUF with its codec): ~80 languages at 44.1 kHz - voices cloned (recording + transcript), free-form inline tags (`[whisper]`, `[laughing]` ...; `instructions` become one), several speakers in one text; no voice design; weights and outputs non-commercial (Fish Audio Research License) | `s2pro` | 5.6 GB | checked |
| `voxtral-4b-tts` | Voxtral 4B TTS 2603 (Mistral, Q8_0 GGUF): nine languages at 24 kHz in 20 preset voices; no cloning from a recording, design or instructions (the open weights have no audio encoder); saved voices enrolled for it (experimental); weights, voices and outputs non-commercial (CC BY-NC 4.0) | `voxtraltts` | 4.3 GB | checked |
| `cosyvoice3-vc` | Fun-CosyVoice3-0.5B voice conversion (Apache-2.0): `audio.styletransfer` - a recording re-spoken in another voice (a recording or a saved voice), 24 kHz | `cosyvoice` | 2.4 GB files | checked (the model's own code; docs/ports/cosyvoice3-vc.md) |
| `seed-vc-sing` | Seed-VC singing voice conversion (GPL-3.0): `audio.styletransfer` - a vocal recording re-sung in another voice (a recording or a saved voice), melody kept, 44.1 kHz; opt-in beside `cosyvoice3-vc` | `seedvc` | 2.5 GB files | checked (against its own code; docs/ports/seedvc.md) |
| `voice-isolator` | Inworld Voice Isolator (64.0M, Apache-2.0): `audio.isolate` - a recording's voice and background at 48 kHz, float WAVs at its rate and level; 8 s chunks, 2 s crossfades | `voiceisolator` | 0.26 GB file, 2.2 GiB working | checked (the package itself; docs/ports/voice-isolator.md) |
| `voice-isolator-realtime` | the causal checkpoint (58.2M): the recording rendered as its live stream would be, look-ahead 0 / 20 / 40 ms | `voiceisolator` | 0.23 GB file, 2.2 GiB working | checked (the package's stream) |

**3D** (`nextsycl model3d`: mesh generation, refinement, rigging and animation)

| id | model | engine | size | status |
|---|---|---|---|---|
| [direct3d-v3-1.1](direct3d/README.md) | VecShape, image-guided 512, 1024 and 1536 geometry, optional 1024 albedo | `direct3d-v3` | 43.8 GiB | B70 synthetic stage comparisons and mesh runs |
| `direct3d-v3-1.1-qwen` | 1.1 with optional Qwen-Image 2.1 Turbo normal or clay generation, research only | `direct3d-v3` | 74.0 GiB | Shares geometry and editor weights |
| `direct3d-v3` | Original 17-block geometry and VecShape | `direct3d-v3` | 34.9 GiB | B70 512 smoke test |
| `animateanymesh` | AnimateAnyMesh: a mesh set in motion by a sentence - DyMeshVAE (neighbour attention over the mesh's edges), a rectified-flow MMDiT on SD 1.5's CLIP-L; 16 frames as glTF morph targets (Apache-2.0) | `animateanymesh` | 0.9 GiB | checked |
| `unimate` | UniMate: a rigged mesh's skeleton set in motion by a sentence - flan-T5, a graph spatio-temporal flow transformer, adaptive Dormand-Prince sampling; 60 frames at 30 fps as glTF skeletal animation (code MIT, **weights CC BY-NC 4.0**) | `unimate` | 2.0 GiB | checked |
| `unirig` | UniRig: a skeleton (an OPT-350m-shaped decoder over a Michelangelo shape encoding, 15 sampled beams) and skin weights (Point Transformer V3, bone attention, a voxel geodesic prior) for any mesh (MIT) | `unirig` | 5.4 GiB | checked |
| `skintokens` | SkinTokens / TokenRig: a skeleton and its skin weights written as one token sequence - a Qwen3-shaped decoder (28 layers) over a Michelangelo shape encoding, 10 sampled beams, an FSQ-CVAE skin decoder (MIT) | `skintokens` | 4.5 GiB | checked |
| `rignet` | RigNet: a skeleton (GMEdgeNet joints, RootNet, BoneNet's tree) and skin weights (SkinNet over volumetric geodesics) for a character mesh; **GPLv3**, its own crate | `rignet` | 0.2 GiB | checked |
**3D** (`nextsycl model3d`: a picture to a textured mesh, GLB)

| id | model | engine | size | status |
|---|---|---|---|---|
| `trellis2` | TRELLIS.2 4B Q8_0: DINOv3, four 1.3B flows (structure, shape 512 + 1024, texture 1024), the sparse decoders; the 1024 cascade, PBR textures; BiRefNet cuts opaque pictures out | `trellis2` | 8.8 GiB (9.1 GiB peak on the card) | checked |
| `trellis2-512` | the same, the 512 path only (the 512 shape and texture flows) | `trellis2` | 7.4 GiB (2.9 GiB peak) | checked |
| `pixal3d` | Pixal3D Q8_0: TRELLIS.2 with pixel-aligned DINOv3 features (manual field of view; options: NAF, MoGe-2's field of view, the multi-view flows, the 1536 cascade - their files optional) | `pixal3d` | 8.9 GiB (4.5 GiB peak; 10.1 GiB at 1536) | checked |
