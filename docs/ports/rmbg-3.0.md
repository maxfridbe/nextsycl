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

TABLE

### Time and memory

TIMES

### Speed: what was done

SPEED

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

LOOKS
