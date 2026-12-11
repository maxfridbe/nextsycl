# Qwen-Image-Layered

`image.layers` takes one picture apart into RGBA layers: a background, the objects on it, the text - each a transparent
PNG you can edit, move, recolour or drop on its own, and stack again to get the picture back. The model is Qwen's
Qwen-Image-Layered (Apache-2.0, commercial use allowed): a Qwen-Image DiT that draws all the layers at once, a
Qwen2.5-VL 7B text encoder and an RGBA VAE. It does not draw from a prompt: `image.generate` and `image.edit` refuse
it, and `image.layers` refuses every other model.

| model | | |
|---|---|---|
| `qwen-image-layered-q8` | Q8_0 (unsloth's GGUF), 22.4 GB of weights | the full-quality card |
| `qwen-image-layered-q4km` | Q4_K_M, 12.8 GB of weights | about half the memory, a little less fidelity |

```json
{"image": "blob:3a0e5c0b9d1f4a7e8b2c6d4f1a3e5b70", "layers": 4, "resolution": 640, "label": "poster-layers"}
```

- `image`: the picture - PNG, JPEG or WebP as base64, a data: URL, `upload:<name>` or `blob:<id>` (POST /rpc/blob.upload).
  Transparency in it is kept.
- `layers` (2 to 10, default 4): how many layers besides the composite. The model was trained on 3 to 8; ask for fewer
  for a simple picture, more for a busy one. Every layer holds something: asking for more than the picture has splits
  objects into parts.
- `prompt`: the caption - what the picture shows. A good caption helps the split (name the objects). Left out, the
  model's own text encoder writes one (the answer's `caption`, `captioned: true`), in English (`use_en_prompt: false`:
  Chinese). `negative_prompt` (default a space): what not to show.
- `resolution` (640 or 1024, default 640): the picture is scaled to about that many pixels square, its aspect kept; the
  layers come back at that size. 640 is what the model is best trained at and takes a fraction of the time; 1024 keeps
  more detail in small objects and text.
- `steps` (50), `cfg` (4: true guidance, 1 = off), `cfg_normalize` (true), `seed`: as the model's own pipeline. Fewer
  steps (25 to 30) are faster and a little rougher at the edges.
- The answer's `data[]` has one item per layer - the composite first, then the layers, bottom to top - each with its blob
  `id`: `POST /rpc/blob.download {"id": ...}` is the RGBA PNG (straight alpha).

**Recursive decomposition**: a layer's `id` is a valid `image`. Send one back in (`{"image": "blob:<id>", "layers": 3}`)
to split a layer that still holds several things - a layer with a whole scene of objects becomes a background and its
parts. Do it with a caption of that layer, not the picture's.

On the command line: `nextsycl image layers poster.png --layers 4 --out DIR` writes `DIR/layer-<i>.png` and
`DIR/caption.txt`.

Licence: Apache-2.0 for the model (Qwen/Qwen-Image-Layered) and unsloth's quantizations; commercial use allowed. A
decomposition is as good as the picture is separable: photographs with soft overlaps (smoke, hair, glass) leave
semi-transparent edges, flat graphics and posters split cleanly.
