# Prompting dots.tts SOAR (speech, 48 kHz)

A cloning model: no built-in voices and no instructions. It speaks in the voice of a recording.

| what you send | what you get |
|---|---|
| `ref_audio` + `ref_text` (or a saved voice that has its transcript) | the text continuing the recording: its voice and manner, the closest likeness |
| `ref_audio` alone | the text in the recording's voice from its speaker vector (a little less alike) |
| `input` alone, or `voice` | an error: the model has no voice of its own |

`ref_text` must be what the recording says, word for word: the model reads it as the start of what it is saying, so a
wrong transcript shows in the first words. About 10 s of clean speech is best; longer is no better (the speaker vector
reads the first 10 s). The recording's silence at either end is trimmed.

## The text
Plain text, one generation for all of it: up to 80 s of speech counting the recording. The model was trained on many
languages (Chinese, English and 22 more); `language` adds its language tag (`English` -> `[EN]`, `Chinese` -> `[ZH]`,
`Cantonese` ...), which helps with mixed or ambiguous text; without it there is no tag (the reference's default).

Write numbers, dates and symbols as words: the reference's normalizer for them is not part of this engine. To force a
Chinese reading, write the character's tone-marked pinyin in its place (`我生平不hào此道`).

## Settings
`steps` (10 flow steps a patch), `cfg` (1.2), `seed` (another seed: another rhythm and intonation), `seconds` (the most
it may say; it stops on its own before). `options`: `eos` (0.8: the stop head's threshold), `speaker-scale` (1.5: the
speaker vector's weight).
