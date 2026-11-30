# Janus-Pro-7B

DeepSeek's unified multimodal model, here its text-to-image path: the 7B language model writes 576 picture tokens (a
24 x 24 grid) one at a time, steered by guidance against the same prompt with its text padded out, and LlamaGen's
VQ-16 decoder turns the grid into a 384 x 384 picture.

## Prompts

- **Describe the picture in a sentence or two**, in English: subject, setting, light, style. The model was trained on
  short captions; very long prompts help little.
- **384 x 384 only.** Other sizes are refused: the grid it was trained on is 24 x 24.
- **No negative prompt:** guidance (cfg 5) runs against an emptied prompt. Raise cfg for closer prompt following,
  lower it for variety.
- **temperature** (engine option, default 1) is the sampling temperature of the picture tokens.
- **Seeds matter:** every picture is a different draw; change the seed to explore.
- Text to image only: it does not read pictures here.

Licence: DeepSeek Model License (weights), MIT (code).
