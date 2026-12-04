# Prompting FireRedTTS3 Base (speech, 24 kHz)

A cloning model: no built-in voices and no instructions. It continues a recording.

| what you send | what you get |
|---|---|
| `ref_audio` + `ref_text` (or a saved voice that has its transcript) | the text in that recording's voice and manner |
| `input` alone, or `voice` | an error: the model has no voice of its own |

`ref_text` must be what the recording says, word for word: the model reads it as the start of what it is saying, so a
wrong transcript shows in the first words. 5-15 s of clean speech is plenty; the recording's style (pace, energy)
carries over.

## The text
Plain text in one of 24 languages (Chinese, English, Cantonese, Japanese, Korean, Spanish, French, Russian, Arabic,
Turkish, Indonesian, Portuguese, Italian, Dutch, Vietnamese, German, Ukrainian, Thai, Polish, Romanian, Greek, Czech,
Finnish, Hindi) or a Chinese dialect (`language`: `ZH_Sichuan`, `ZH_Shanghai` ...). Without `language` the script decides
(Han Chinese, kana Japanese, Hangul Korean ... else English). A long text is split into sentences of 60-80 tokens, each
generated on its own and joined; the recording's voice carries across them.

Write numbers, dates and symbols as words: the reference's normalizer for them is not part of this engine.

## Settings
`steps` (10 flow steps a patch), `cfg` (2.0), `seed`. `options`: `stop` (0.5: the stop head's threshold),
`cross-fade-ms` (50), `split` (0: the whole text in one generation).
