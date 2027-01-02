## RMBG-3.0 (Bria) on nextsycl

Bria's background remover of November 2026 (briaai/RMBG-3.0; **non-commercial**, CC BY-NC 4.0). Not a segmentation net
like IS-Net or BiRefNet: it is Fibo 2.0, a few-step picture editor, trained to draw one edit - the alpha matte of the
picture it is given. `image.remove_background` with `"model": "rmbg-3.0"`, and only with it: a call that names no model
never gets it. Engine `image/rmbg3`, kernels `kernels/image/rmbg3` and its silo, card `rmbg-3.0`. After nextcuda's
port of the same day (its image/rmbg3: the stages, the reference and the choices below are the same).

### What runs

```text
picture --(Lanczos to the working size: about 1 megapixel, sides multiples of 16)--> FLUX.2 VAE --> clean tokens
        --(at most 768 a side)--> Qwen3-VL-4B with a fixed instruction, 15 of its layers tapped --> perceiver --> gist tokens
noise (seed 0) --> 4 Euler steps of the transformer over [gist | noisy | clean] --> FLUX.2 VAE --> grey --> Lanczos back
```

- **Transformer** (`dit.rs`): 44 Z-Image blocks of 3584 (28 heads), 2 refiners, a 2-layer perceiver; cross-attention to
  the encoder's states at blocks 6, 14, 22, 30 and 38. Some 8,500 rows at a megapixel; the clean rows are given timestep
  0, so each pass takes two modulations and the noisy rows' range. No guidance.
- **Encoder** (`encoder.rs`): Qwen3-VL-4B, `crates/qwen3vl` with its vision tower (P-H3-Image's text encoder is the same
  network). It sees the picture, so nothing of it can be kept between pictures. Layer 36 never runs.
- **VAE** (`vae.rs`): FLUX.2's, both ways, in half.
- **Schedule**: sigmas 1, .75, .5, .25 shifted exponentially; 256 tokens -> 0.5, 4096 -> 1.15 (diffusers' defaults).

### The weights

briaai/RMBG-3.0-Comfy @ 63880aa0 (Bria's own repack, open): the transformer (8.4 GB) and the encoder (4.9 GB) in ComfyUI's
`int8_convrot`, FLUX.2's VAE (336 MB, BFL's names); the tokenizer.json is Qwen/Qwen3-VL-4B-Instruct's @ ebb281ec. An
int8_convrot matrix is int8 rows with a scale each, their 256-input groups turned by the normalized regular Hadamard
matrix; an input is turned the same way, brought to int8 a row (its largest value / 127), multiplied in integers and
scaled back: `nsd_int8_linear`, which Z-Image-Turbo's int8 card and the Qwen3-VL encoders run on.

The gated briaai/RMBG-3.0 and Fibo-2.0-edit-turbo are not needed. (The model page calls the licence `bria-fibo` and links
CC BY-NC 4.0; the repack says cc-by-nc-4.0. Commercial use needs an agreement with Bria.)

### Checked

`nextsycl image remove-background --model rmbg-3.0 --check DIR --out DIR2`, against diffusers' own pipeline code in
float32 with the int8 files' products done exactly (`reference/rmbg3/ref.py --int8`, run by nextcuda on its box), Bria's
example picture (a dog in a kitchen, 1024 x 1024). Each stage is given the reference's own input; relative differences
(L2):

| stage | B70 | B65 | nextcuda (RTX 5070 + 3060) |
|---|---|---|---|
| picture, patches | 0, 5.3e-8 | the same | 0, 5.3e-8 |
| token ids (635) | equal | equal | equal |
| sigmas, noise | 3.7e-8, 3.2e-8 | the same | the same |
| encoder, tapped layers 5 / 20 / 35 | 9.1e-3 / 3.4e-2 / 9.3e-2 | 9.1e-3 / 3.4e-2 / 9.3e-2 | 9.1e-3 / 3.0e-2 / 8.6e-2 |
| VAE encoder | 6.1e-4 | 6.1e-4 | 7.6e-4 |
| perceiver (gist) | 2.5e-3 | 2.5e-3 | 2.6e-3 |
| refiner, blocks 0 / 5 / 6 / 14 / 30 / 43 | 2.3e-3, 2.6e-3 / 2.0e-3 / 2.0e-3 / 2.6e-3 / 6.7e-3 / 1.4e-2 | the same | 2.5e-3, 2.6e-3 / 2.0e-3 / 2.0e-3 / 2.7e-3 / 6.7e-3 / 1.5e-2 |
| velocity, steps 1 to 4 | 3.0e-3, 3.2e-3, 3.7e-3, 5.0e-3 | the same | 3.1e-3, 3.2e-3, 3.7e-3, 5.0e-3 |
| latents after the 4 steps | 4.2e-3 | 3.9e-3 | 5.3e-3 |
| VAE decoder | 2.8e-4 | 2.8e-4 | 3.0e-4 |
| **the matte, the whole way** | mean 0.011 of 255, 0.0048% of pixels more than 8 apart, at most 18 | 0.011, 0.0052%, at most 22 | 0.010, 0.0006%, at most 12 |

Nothing is clearly worse than nextcuda's. Two rows move from build to build and from card to card:

- **The encoder's deep layers**: a rounding to int8 that falls the other way early is carried on. Layer 35 was 8.2e-2 and
  9.7e-2 with one build on the two cards, 9.3e-2 with the silo's attention; the reference's own int8 and bf16 differ by
  8.1e-2 there. The stages after it do not show it.
- **The matte's tail** (pixels more than 8 levels apart): 0.0003% to 0.011% of them, at most 9 to 40, over the builds on
  the way here, each with the same stage errors; the reference's int8 and bf16 mattes are 0.027% and 41 apart.

One picture was checked this way; the others were looked at (below). The bounds in `check.rs` catch a mistake, not a drift.

### Time and memory

hardac1, 2027-01-02, with the silo. A picture's work is always about a megapixel, whatever its size.

| | B70 | B65 |
|---|---|---|
| load, files in the page cache | 2.1 to 2.6 s | 2.2 to 2.9 s |
| load, from the drive (the 4 TB NVMe, none of it cached) | 8.9 s | 8.3 s |
| a picture, 1024 x 1024 (warm) | **4.7 s** | **7.2 s** |
| - 4 steps | 4.07 (1.02 each) | 6.33 (1.58 each) |
| - vision tower, encoder | 0.12, 0.08 | 0.20, 0.11 |
| - VAE in, out | 0.13, 0.22 | 0.18, 0.31 |
| a picture, 1536 x 2048 (worked at 864 x 1152) | 4.4 s | 6.7 s |
| the first after a load | 5.4 to 5.9 s | 7.9 to 8.5 s |
| the first at a new working size (oneDNN's primitives for the VAE) | 0.6 to 1.3 s more | 0.5 to 1.1 s more |
| most memory on the card (loaded: 13.2) | 15.4 GiB | 15.4 GiB |
| the machine's memory: MemAvailable at the least | 54 GiB, 2 below its start | 53 GiB, 3 below its start |

nextcuda's two cards take 12.1 s. BiRefNet takes 0.63 s and 2.9 GiB on the B65, where RMBG-3.0 is 11 times slower. The
odd shapes work (1700 x 240, 120 x 700, 48 x 40, 4500 x 6000, grey, a picture with an alpha of its own, which is
replaced). Through the image server the answer is the same; two requests at once wait for each other.

### Speed: what was done

The first port was exact at once and took 1.12 s a step on the B70, 1.68 on the B65 (8.5 s a picture there). Then, a step
or stage before -> after:

| | B70 | B65 |
|---|---|---|
| the silo's int8 products: the pass before each (norm, residual, gated activation) rotates and quantizes the row it has in registers, no half copy written and read; the products into a norm come back half without their rows' scales (the norm is blind to them) | step 1.12 -> 1.02 s | 1.68 -> 1.58 s |
| the encoder's causal attention as two float32 products (the silo's `text.cpp`, through a hook `crates/qwen3vl` now has) - it was a reduction a query and key | 0.33 -> 0.08 s | 0.56 -> 0.11 s |
| a picture's 576 placeholder tokens: one row looked up and turned back, then copied (`crates/qwen3vl`, the same bits; every prompt with a picture gains) | 0.13 s | 0.13 s |
| the VAE's group norm (HunyuanImage's silo's, copied) | 0.63 -> 0.35 s | 0.83 -> 0.49 s |
| the load: a matrix read by 8 threads into pinned memory, the encoder and the transformer at the same time | 2.1 s warm | 11.7 -> 2.2 s warm |

**What was exact and what was not**: no step was approximated, the roundings are not the same. The silo's int8 inputs come
from float32 values where the plain path's (`NS_SILO=0`) were rounded to half first; its products into a norm are half
where the plain path's are float32; sums run in another order. The stage errors of the two are within a few per cent of
each other (block 43: 1.4e-2 with the silo, 1.5e-2 without).

**Tried and dropped: q and k in int8** (SageAttention, the shared `nsd_attention`'s form from 8,192 rows on, which H3 and
Qwen-Image-Layered run on). It ruins this model: 16% off after the two refiner blocks, 54% at the first velocity, no
matte left. So the attention stays in half, and the engine calls `nsd_attention_qk`, which never takes that form.

Where a step goes now (B70 / B65, ms, each part waited for): attention 412 / 656, w1 | w3 202 / 316, q | k | v 114 / 177,
w2 98 / 154, norms and gates 68 / 93, out 51 / 77, the gated activation 39 / 54, q k norm and rotation 23 / 31, the text's
cross-attention 16 / 23.

**Left**: the attention (40% of a step) runs at 116 TFLOPS on the B70 and 73 on the B65, 63% and 74% of their half
peaks - what every engine here gets from the flash kernel; the products at 265 and 172 TOPS are at 72% and 87% of the
int8 peaks. Rotating on the matrix engine inside the silo's passes might save 3% (an estimate, not tried). A picture at a
new size pays for the VAE's primitives once.

### Choices

- The whole picture is scaled to the working size and back. Upstream crops to the nearest aspect (up to a few per cent of
  the edges lost) and stretches the matte over the whole; here the matte lies on the picture to its edges.
- The noise is always seed 0: the same picture gives the same cut-out.
- The colours are the picture's own, the matte straight alpha. Hair half see-through keeps a little of the old
  background's colour: no foreground colour is estimated (upstream does not either).
- One card. nextcuda splits it over two of 12 GB.
- Never for a call that names no model, not even when it is the only remover enabled (409 then): it is non-commercial.
  (nextcuda uses it when it is the only one.)
- **3D**: TRELLIS.2, Pixal3D and the other 3D engines carry BiRefNet inside (`crates/remover`) and may not depend on an
  image engine, nor have 15 GiB to spare beside their own models. So the front door does it: `model3d.generate
  {"remover": "rmbg-3.0"}` cuts the request's picture or views out first (image.remove_background, its model's own
  server) and hands the 3D model the cut-outs, whose transparency is the object's outline.

### How it looks

Sixteen pictures beside BiRefNet (stock and museum photographs nextcuda used, and eight made by Z-Image-Turbo for this:
no private person in any):

- Better: single flying hairs (BiRefNet breaks the finest into dark fragments), a dandelion's seed hairs, whiskers, a
  bicycle's spokes before bricks (BiRefNet keeps bits of wall between them), a chain-link fence (BiRefNet loses it), a
  statuette's round marble base (BiRefNet drops it).
- The same: a bird cage, a fern, pale porcelain on white, a white rabbit on white, a grey statue on books and a plinth.
- No better: see-through things. A wine glass and a sheer veil are drawn solid; a vase came out partly clear, in patches
  rather than evenly. What is behind them stays in the cut-out.
- Worse: lettering on a photograph's black film edge was kept as part of the object.
- **The inside of an object is mostly 250 to 254, not 255**, in the reference's matte as in ours (BiRefNet's too): not
  seen, but no test for exactly opaque holds; compare with a threshold, or ask for `post_process_mask`.
