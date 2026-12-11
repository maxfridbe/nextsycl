# image.layers: a picture taken apart into RGBA layers

[← nextsycl](../../README.md) · [images](../images.md) · [models](../models.md) · [blobs](blob.md)

`POST /rpc/image.layers` takes one picture and answers it as transparent layers (background, objects, text ...), each an
RGBA PNG that can be edited, moved or recomposed on its own. The model is Qwen-Image-Layered (Apache-2.0: a Qwen-Image
DiT with a layer-aware 3D rotary embedding and an RGBA VAE; diffusers' `QwenImageLayeredPipeline`). This page is the
whole contract; docs/ports/qwen-image-layered.md has the engine's checks.

## Design

- **A new method, not a mode of image.edit**: the answer is several pictures that belong together (an ordered stack of layers), the model takes a layer count and a caption instead of an instruction, and only a model
  that decomposes can run it. `image.generate` / `image.edit` refuse such a model, `image.layers` refuses every other.
- **A job in the image queue**, like `image.upscale` / `image.remove_background`: `label`, `reentrant_id`, `wait`,
  `image.status`, `image.cancel`, priority and holds. Progress is the denoising step (`image.progress`: `at` of `of`).
- **The layers are blobs** ([blob.md](blob.md)): every item of `data[]` has an `id`; `POST /rpc/blob.download {id}` is the
  PNG. No base64 unless `response_format` asks for it.
- **Recursive decomposition**: a layer's `id` is a valid `image` (`blob:<id>`): send a layer back in to split it further.
- **Defaults come from the model's card** (`controls`: steps, cfg, `layers`, `resolution`; model-cards/README.md).

## Request

`POST /rpc/image.layers`, `Authorization: Bearer <token>`, a JSON object:

| field | type | default | what |
|---|---|---|---|
| `image` | string, **required** | | the picture: PNG, JPEG or WebP as base64, a `data:` URL, `upload:<name>`, or **`blob:<id>`** (a bare blob id too; `blob.upload`, or a layer an earlier answer made). Transparency is kept (an RGB picture is opaque); at most 40 MP |
| `model` | string | the loaded one, else the first enabled | an image model that decomposes (`qwen-image-layered-q8`, `qwen-image-layered-q4km`). Another model: `invalid_params` 400 `"<id> does not decompose pictures into layers (qwen-image-layered-q8 does)"` |
| `prompt` | string | none | what the picture shows (the caption). Empty or absent: the model's own text encoder describes the picture (the answer's `caption`, `captioned: true`) |
| `negative_prompt` | string | `" "` (one space) | what not to show |
| `layers` | integer 2-10 | 4 | the layers to make (the model was trained on 3 to 8: outside that it is less sure) |
| `steps` | integer 10-100 | 50 | denoising steps |
| `cfg` | number 1-20 | 4.0 | true guidance against the negative prompt: 1 = off (one pass a step), above 1 two passes a step |
| `resolution` | integer, 640 or 1024 | 640 | the working size's bucket: the picture is scaled to about `resolution` x `resolution` pixels (its aspect kept); the layers come back at that size. 640 is what it was trained at |
| `seed` | integer >= 0 | 0 | the noise's seed: the same picture and settings give the same layers |
| `cfg_normalize` | boolean | true | rescale the guided prediction to the conditional one's norm (the pipeline's own) |
| `use_en_prompt` | boolean | true | an automatic caption is written in English (false: Chinese); only when no `prompt` is given |
| `response_format` | `blob` \| `url` \| `b64_json` | `blob` | `blob`: each item's `id` (and, deprecated, its `url`); `url`: the same; `b64_json`: the PNG inline too (deprecated) |
| `label`, `title`, `reentrant_id`, `wait`, `priority`, `held`, `queue`, `project`, `batch`, `rsvp_s`, `max_willing_to_wait_s` | | | as every image job (`image.generate`): `wait: false` answers the job at once, `image.status {label}` later |

Refused when the job is submitted (`wait: false` too): `layers` outside 2..10, `resolution` not 640 or 1024, `steps`
outside 10..100, `cfg` outside 1..20, a model that does not decompose (`invalid_params`), a picture that does not decode
(`invalid_params`, field `image`), a blob that is not here (`not_found`, field `image`).

## Answer

`{"ok": true, "result": {...}}` (HTTP 200), `result`:

```json
{
  "created": 1796000000,
  "model": "qwen-image-layered-q8",
  "data": [
    {"index": 0, "id": "3a0e5c0b9d1f4a7e8b2c6d4f1a3e5b70", "width": 832, "height": 576, "url": "/v1/images/files/..-0.png"},
    {"index": 1, "id": "91c4...", "width": 832, "height": 576, "url": "..."},
    {"index": 2, "id": "7d20...", "width": 832, "height": 576, "url": "..."},
    {"index": 3, "id": "b6f1...", "width": 832, "height": 576, "url": "..."},
    {"index": 4, "id": "05ad...", "width": 832, "height": 576, "url": "..."}
  ],
  "caption": "A poster of a red barn on a green field under a blue sky ...",
  "captioned": true,
  "layers": 4,
  "width": 832, "height": 576,
  "steps": 50, "cfg": 4.0, "resolution": 640, "seed": 0,
  "run": {"seconds": 71.3, "wh": 9.2, "steps": 50, "seed": 0},
  "job": {"id": "image-1796000000-3", "label": "poster-layers", "state": "done", "...": "image.status's view"}
}
```

- `data[]` - **`layers` items**: the layers, **the bottom one first** (item 0 is the background, the last item the topmost).
  The model's own read-back of the picture (its frame 0, which the diffusers pipeline drops too) is not returned: the
  picture you sent is the composite, and alpha-over of the layers bottom to top gives it back. Each is an RGBA PNG
  (straight alpha, not premultiplied) at the working size, `width` x `height` (the same for all).
- `data[].id` - the layer's blob id: `POST /rpc/blob.download {id}` is the PNG; `blob:<id>` is a valid `image` for
  `image.layers` again (recursive decomposition), `image.edit`, `image.remove_background`, ...
- `data[].url` - the server's link (`/v1/images/files/<name>.png`, GET with the token): **deprecated**, kept beside `id`
  as every made file is (docs/api/blob.md, Answers). `data[].b64_json` only with `response_format: b64_json`.
- `caption` - what the layers were made under: the request's `prompt`, or the one the model wrote (`captioned`).
- `width` / `height` - the working size; `run.seconds` - the run (the caption included), `run.wh` the card's energy (null
  when the card has no energy sensor), `run.steps` and `run.seed` as run. (`run` is what every /rpc job answer calls its
  run details; the image server's own route, which the front door calls, names the same block `nextsycl`.)
- `rsvp_granted_s` when the request asked for `rsvp_s`.

`wait: false` answers the job (`{"id", "label", "state": "queued", ...}`); `image.status {"label"}` gives it with the
`result` above once `state` is `done`.

## Capability and info

`system.models` rows of a model that decomposes carry the capability `layers` (tag `layers`) and the method
`image.layers`; its `controls` has the usual steps / cfg / negative / seed and two more keys:

```yaml
controls:
  layers: {min: 2, max: 10, default: 4}        # the layers a request may ask for
  resolution: {values: [640, 1024], default: 640}   # the working size's buckets
```

`image.info` (the loaded server's own) says `layers: true`, like `remove_background: true` for a remover.

## Example

```
curl -s $D/rpc/blob.upload -H "Authorization: Bearer $T" -H 'Content-Type: image/png' --data-binary @poster.png -i   # X-Blob-Id: 3a0e...
curl -s $D/rpc/image.layers -H "Authorization: Bearer $T" -d '{"image": "blob:3a0e...", "layers": 4, "label": "poster-layers"}'
curl -s $D/rpc/blob.download -H "Authorization: Bearer $T" -d '{"id": "91c4..."}' -o layer-1.png
```

From the command line, on a box with the model: `nextsycl image layers poster.png --layers 4 --out DIR` writes
`layer-0.png` ... and `caption.txt`.
