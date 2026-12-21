# Cosmos3-Nano (text to video with sound)

NVIDIA's 16B omni world model: a clip and its sound (48 kHz stereo) from a prompt - 5 s at 832 x 480 by default.

- **Describe the scene and its sound**: the subject and what it does, the setting, light and camera, and what is
  heard ("rain on a tin roof, a dog barking in the distance"). NVIDIA's own examples upsample a prompt to a long JSON
  description (subject, action, cinematography, audio); plain prose works, a richer description works better. With a
  JSON prompt, turn the templates off (`templates: off`): the JSON carries the duration and size itself.
- **Size**: sides multiples of 32 (832 x 480, 480 x 832, 640 x 640, up to 1280 x 720); frames 4k + 1 at 24 fps
  (5 s: 121). Longer clips and larger pictures cost more than linearly (attention over every frame at once).
- **Steps and guidance**: the model card's 35 steps at guidance 6 (two passes a step: the prompt and the negative
  prompt, empty by default). `negative` takes NVIDIA's recommended negative prompt (its `assets/negative_prompt.json`)
  for cleaner pictures at the cost of a longer prompt pass.
- **Sound**: on by default; `sound: off` makes a silent clip a little faster.
- Not here yet: image to video and video to video (the VAE's encoder), actions, the reasoner (text out), the
  guardrail.
