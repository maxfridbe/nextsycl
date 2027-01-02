# Background removal

`image.remove_background` keeps a picture's object and makes its background transparent: an RGBA PNG at the
picture's size (its own colours, the mask as straight alpha) and, with `"mask": true`, the 8-bit mask on its own.
A job like the other image methods (wait, reentrant_id, label, image.status).

| model | | |
|---|---|---|
| `birefnet` | BiRefNet (Swin-L), MIT | the quick one with good edges; what a call that names none gets where it is on |
| `isnet-general-use` | IS-Net general-use, rembg's default model | what rembg gives today |
| `rmbg-3.0` | Bria's RMBG-3.0 (a diffusion transformer that draws the matte), **non-commercial** (CC BY-NC 4.0) | the finest: single hairs, spokes, the holes in a fence, in a soft mask; seconds a picture, 18 GiB of a card. Only when it is named |

```json
{"image": "upload:up_1792400000_chair.png", "model": "birefnet", "mask": true, "post_process_mask": true, "response_format": "url"}
```

- `image`: PNG, JPEG or WebP as base64, a data: URL or `upload:<name>` (image.upload).
- `model`: left out, the loaded remover, else the first one enabled - never `rmbg-3.0`.
- `post_process_mask`: rembg's post-processing - an opening, a blur and a threshold at 127: a hard 0 / 255 mask
  without specks or soft edges. Any model; leave it out with `rmbg-3.0`, whose greys are what it is for.
- `response_format`: `b64_json` (default) or `url`.
- The answer's `data[0]`: `b64_json` or `url` (the RGBA picture), `width`, `height`, `model`, and with `mask`
  `mask_b64_json` or `mask_url`.
- rembg's own cut-out multiplies the colours by the mask; here they are kept (multiply RGB by A / 255 for rembg's
  bytes, and only once: a soft edge multiplied before it is pasted comes out dark).
- A picture for a 3D model: `model3d.generate` takes `"remover": "rmbg-3.0"` and cuts its pictures out with it first.
- `rmbg-3.0` draws what it takes for the subject: glass comes out solid, and what is seen through it stays. The inside
  of an object is now and then 252 or 253 rather than 255: compare with a threshold, not with 255.
