# Jeveration

Jeveration answers a prompt with a whole 512 x 512 picture in **one forward pass**: a frozen Qwen3.5-4B (with
Jeveration's LoRAs) reads the prompt and decides all 128 of the picture's codes together; TA-TiTok's decoder turns
them into pixels. There are no denoising steps and no guidance, so it is quick - made for small pictures such as cover
art for a song or a reading.

```json
{"model": "jeveration", "prompt": "A lone pine tree on a small island in a calm lake at dawn.", "seed": 7}
```

- **One size:** 512 x 512. `steps` is 1; `cfg`, a negative prompt, LoRAs and pictures to edit are refused.
- **Prompts:** English, one or two plain sentences describing the picture (subject, setting, light, style). The
  prompt is cut at 128 tokens for the backbone and at 77 for the decoder's CLIP text.
- **Seeds:** another seed is another picture of the same prompt (`n` up to 8: seeds seed, seed + 1, ...).
- It draws scenes, objects, animals and styles well; small text and exact counts are beyond it.
