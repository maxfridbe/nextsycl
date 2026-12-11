# Ideogram-4.6-dev

Ideogram AI's 4.6 dev model (Ideogram 4.6 Non-Commercial License: research and personal use, not commercial). It is
strongest at pictures with lettering in them - posters, covers, signs, packaging - and takes reference pictures for
edits. It reads the prompt through Qwen3-VL-8B (the 13 hidden states every third layer), so full descriptive sentences
work better than tag lists.

## Prompts

- **Describe the picture in sentences:** the subject, the setting, the light and the kind of picture ("a screen-printed
  concert poster", "a product photo on a marble counter").
- **Text in the picture:** put each piece in quotes and say where it goes and how it is set ("the title 'NIGHT MARKET'
  in tall condensed white letters across the top third").
- **No negative prompt and no guidance:** the dev model is distilled to run without them (12 steps, one pass each); a
  negative prompt or a cfg other than 1 is refused. Say what you want rather than what you do not.
- **The magic prompt** (a LoRA on the text encoder that rewrites a short prompt into the long form the model was trained
  on) is not part of this port: write the longer prompt yourself.

## Edits

Give one or more pictures as references with the instruction as the prompt ("make the jacket red", "put the same
dog on a beach"). The picture's size sets the canvas (its sides floored to a multiple of 32) unless you give a size.
The references go through the VAE and ride in the model's sequence; there are no masks and no strength: the result is
a new picture guided by them.

## Sizes and steps

Sides are multiples of 16, from 256 to 4096, at most 4,194,304 pixels; 1024 x 1024 is the default. The model is made
for about one megapixel at ratios from 1:6 to 6:1; the schedule shifts with the pixel count. 12 steps is the setting it
was distilled for.
