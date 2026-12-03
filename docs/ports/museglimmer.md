# Muse Glimmer 30B: port notes

The engine is `llm/museglimmer`, its silo `kernels/llm/museglimmer/silo`. The model and the two-card layout are in
architecture.md ("muse-glimmer"). Cards: `muse-glimmer-30b-q8` (both cards), `-q8-b70` / `-q8-b65` (one card,
128K + 32K, no drafter), `-q8-b70-draft` / `-q8-b65-draft` (one card, 64K + 16K, with the drafter), `-q4` / `-q6`.

## Q8_0 on one card with its DFlash drafter (2026-12-03)

Before this, the one-card Q8_0 cards ran without the DFlash drafter: the model and the drafter did not fit one 32 GB
card together. Two changes make them fit:

- **The drafter in its own blocks.** When the silo's products take them, the drafter's matrices stay in their own
  Q4_K / Q6_K blocks on the GPU (repacked), and its Q8_0 ones stay packed. Before, every drafter matrix was requantized
  to Q8 at load. `NS_MG_DRAFT_Q8=1` brings back the Q8 requant. Speed is the same: two-card prose tg 69.0 with the
  requant, 69.1 without.
- **The drafter's fc widened a slice of rows at a time.** The half buffer was sized for the drafter's fc, which is
  wider than any target matrix. It is now sized for the target's largest matrix, and the fc is expanded in slices.
  `NS_MG_DRAFT_FC_WHOLE=1` brings back the whole-fc buffer.

`nextsycl llm requant-draft <dflash.gguf> <out> --type q4_k|q3_k|q2_k` also makes a smaller DFlash file
(`llm/museglimmer/src/requant.rs`). Its q3_K / q2_K quantizers are ggml's reference ones, in `crates/gguf/src/quant.rs`.

### Speed (hardac1, one card alone, 300-token answers; the 8K document 200)

The setup is the build copy's `llm serve`, two sessions, and the prompt cache cleared before each request
(`~/src/mgdr`: `srv.sh`, `dr.py`). The prompts are code (567 tokens, greedy), prose (564, greedy), sampled prose (556,
temperature 1.0, seed 7) and an 8K document summarized (8,371, greedy). pp is the prompt read in tok/s. tg is the
generation in tok/s.

**B70** (Arc Pro B70):

| run | ctx | prompt chunks | tg code | tg prose | tg sampled | tg 8K doc | pp 564 | pp 8,371 |
|---|---|---|---|---|---|---|---|---|
| plain (the `-q8-b70` card) | 128K + 32K | 2048 | 18.6 | 18.6 | 18.2 | 17.9 | 595 | 1,390 |
| plain, matched to the drafted run | 48K + 16K | 512 | 18.5 | 18.6 | 18.1 | 17.9 | 452 | 909 |
| **drafted (the `-q8-b70-draft` card)** | 64K + 16K | 512 | 46.2 | **78.0** | 29.4 | 42.3 | 446 | 897 |
| drafted, chunks forced to 1024 | 32K + 16K | 1024 | 63.7 | 74.2 | 30.1 | 42.3 | 592 | 1,187 |

**B65** (Arc Pro B65):

| run | ctx | prompt chunks | tg code | tg prose | tg sampled | tg 8K doc | pp 564 | pp 8,371 |
|---|---|---|---|---|---|---|---|---|
| plain (the `-q8-b65` card) | 128K + 32K | 2048 | 16.6 | 16.6 | 16.3 | 15.7 | 509 | 982 |
| plain, matched to the drafted run | 48K + 16K | 512 | 16.6 | 16.6 | 16.3 | 15.7 | 399 | 683 |
| **drafted (the `-q8-b65-draft` card)** | 64K + 16K | 512 | 55.3 | **63.3** | 25.6 | 35.8 | 394 | 675 |

Drafted at 48K + 16K gave the same numbers as at 64K + 16K, within 1%. The B70's 48K run: tg 77.3 prose, 46.1 code;
the B65's: 62.9 prose, 55.0 code.

Acceptance was 241 / 297 drafts on prose, 138 / 203 on the 8K document and about 149 / 299 sampled. B70 code at chunks
of 512 accepted 205 / 301; every other run accepted 233 / 302. At chunks of 512 the B70's greedy code answer is a
different text (see below), and that answer drafts worse. The 46 against 64 is that text, not the chunk size.

pp is lower because of the chunk size, not the drafter. Plain at 512 reads 452 / 909, drafted at 512 reads 446 / 897.
At 1024 the drafted run reads 592 / 1,187.

### Exactness

The verify is exact: greedy drafted text equals plain text byte for byte when both use the same prompt chunk size.
dr.py's hash covers the reasoning plus the answer:

| card | chunks | code | prose | sampled (temp 1.0, seed 7) | 8K doc |
|---|---|---|---|---|---|
| B70 plain / drafted | 512 | 988605fe8a / 988605fe8a | c64cbff7ad / c64cbff7ad | 339250785b / 339250785b | 7c1d85448c / 7c1d85448c |
| B70 plain / drafted | 2048 / 1024 | 5d6a929f3a / 5d6a929f3a | f9a6e5843d / f9a6e5843d | 6c7c06907f / 6c7c06907f | 7c1d85448c / 7c1d85448c |
| B65 plain / drafted | 2048, 512 / 512 | 5d6a929f3a / 5d6a929f3a | e7652061ed / e7652061ed | 78799a32ef / 78799a32ef | 7c1d85448c / 7c1d85448c |
| B65 + B70 plain / drafted (layer 0 on the B65) | 2048 | 5d6a929f3a / 5d6a929f3a | c044a803fc / c044a803fc | a9b62203fd / a9b62203fd | 7c1d85448c / 7c1d85448c |

The earlier mismatch (B70 prose c64cbff7ad drafted against f9a6e5843d plain) came from the chunk size. The plain run
read its prompt in chunks of 2048 and the drafted run in chunks of 512. A prompt read in other chunks rounds
differently, so the greedy answer can take another path. That is also why each card and each layout has its own
hashes. With the chunks matched, drafted equals plain everywhere, sampled prose too.

### VRAM budget (one card, 32 GB; `plan` in engine.rs)

- Target weights: 26.2 GiB (Q8_0, repacked). The drafter adds 1.5 GiB in its own blocks, 27.7 GiB in all.
- KV: 13 KiB a token for the 13 full layers (2 KV heads x 128 x K and V x fp16). The 39 windowed layers keep a ring of
  2,048 + chunk - 1 slots each, per session.
- Prompt chunk work: the arena and the drafter's target features. Going from chunks of 512 to 1024 costs about
  0.3 GiB of room, and 2048 costs more again.
- Kept free: the 1.5 GiB margin plus 0.5 GiB. This is the VRAM-spill guard, and it is not cut. The runs peaked at
  30.0 GiB used (30,577-30,698 MiB) of 31.8, about 2 GiB free.

The planner tries chunks of 2048, then 1024, then 512, with the drafter, and drops the drafter only when 512 does not
fit. Its own messages give the limits on the B70, with the drafter:

| ctx (sessions' sum) | chunks | the layers need | room left | |
|---|---|---|---|---|
| 48K + 16K (65,544) | 1024 | 25.8 GiB | 25.7 | no drafter |
| 32K + 16K | 1024 | - | - | fits |
| 64K + 16K (81,928) | 512 | - | 26.0 | fits (the card) |
| 96K + 16K (114,696) | 512 | 26.4 GiB | 26.0 | no drafter |
| 128K + 16K (147,464) | 512 | 26.8 GiB | 26.0 | no drafter |
| 128K + 32K (163,848) | 512 | 27.0 GiB | 26.0 | no drafter |

That puts the most context beside the drafter at about 80K tokens over both sessions at chunks of 512. 64K + 16K is
the largest round setting that fits. The B65 has the same room: 56K + 16K and 64K + 16K both fit. The cards take
64K + 16K for the context. The other choice is `NS_MG_CHUNK=1024` with `ctx: 32768,16384`, which gives pp +33%
(592 / 1,187 against 446 / 897) at half the context. 40K + 16K at 1024 is within 0.1 GiB of the edge and was not
tried.

### What lost

Smaller drafter files, made with `llm requant-draft`. Two cards, Q8_0 (layer 0 and the drafter on the B65, the rest on
the B70), chunks of 2048, against the shipped Q4_K_M drafter:

| drafter | size | tg code | tg prose | tg sampled | tg 8K doc | prose acceptance |
|---|---|---|---|---|---|---|
| Q4_K_M (shipped) | 1.6 GB | 59.2 | 69.1 | 26.4 | 39.3 | 242 / 301 |
| Q3_K | 1.1 GB | 59.5 | 68.1 | 26.6 | 37.9 | 241 / 302 |
| Q2_K | 0.85 GB | 52.8 | 57.1 | 25.5 | 34.4 | 229 / 303 |

Q3_K saves 0.4 GiB and loses a little. Q2_K loses about 17% on prose. Once the Q4_K_M drafter fit, neither was needed,
and they are not carried further. The test files are deleted.
