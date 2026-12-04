# Prompting Ming-3.0-tts (speech, 44.1 kHz)

Seven languages: Chinese and English as they are, Japanese, Korean, German, French and Spanish with `language` set
(`ja ko de fr es`; it adds the target-language line the checkpoint was trained with). Two dialects by option. `input` is the
text; punctuation sets the pauses, long text is cut at its punctuation into fragments of about 24 words (`options.split`)
and each is spoken on its own.

| what you send | what you get |
|---|---|
| `ref_audio` + `ref_text` (the exact transcript) | that recording's voice, cloned: its speaker embedding and its latents in the prompt |
| `ref_audio` + `options.emotion` / `speed`+`pitch`+`volume` / `dialect` | the recording's timbre, the delivery asked for (no transcript needed) |
| `instructions` alone | a voice made up from the description: `沉稳的中年男声` or `A calm, warm woman in her thirties` |
| `options.task = freeform` + `instructions` | a delivery instruction, no voice: `Sound like an encouraging sports coach, energetic and firm` |
| `voice` | a built-in voice: `US_Emma`, `UK_George`, `UK_Charlotte`, `灵小柔`, `灵楷` ... |

The clone needs the transcript: a recording without it is refused (the checkpoint learned the voice from audio and words
together). Keep the recording short (up to about 15 s: the prompt, its transcript, the text and the speech share 512
positions; a longer one is refused with the numbers).

## Inline sounds
`[Breathing] [Cough] [Sigh] [Laughter] [Uhm] [Surprise-ah] [Surprise-oh] [Dissatisfaction-hnn] [Confirmation-en]
[Question-ei] [Question-ah] [Question-en] [Question-oh] [Question-huh]` anywhere in the text, brackets and case as written.

## Controls (options)
`task` (tts, design, freeform, ip, basic, emotion, dialect: by default from what the request carries), `emotion`
(高兴 悲伤 愤怒 恐惧 厌恶 惊讶 中性), `speed` (慢速 中速 快速), `pitch` and `volume` (低 中 高; with speed, all three),
`dialect` (`cantonese`, `chuanyu dialect`), `split` (24), `trim` (1: the silence the model leaves after a fragment cut to
0.3 s). Settings: `steps` (10), `cfg` (2.0), `seed`.

## Left out
The reference's text normalizer (numbers, dates and units spelled out) is not ported: write numbers as words when the
reading matters ("twenty twenty-six", "二零二六年").
