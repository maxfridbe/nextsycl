# Prompting Libra-TTS (speech)

`libra-tts` (`audio.speak`, or `/v1/audio/speech`); `input` is the text to say.

## The text
- Ordinary written text: numbers, dates, times, units and currencies are read as written ("3:45 pm", "May 5th").
  English names, brands and abbreviations in the model's lexicon get pronunciation hints on their own.
- `language`: an ISO code or name - `en zh ja ko de fr es it pt ru ar hi pa bn ur id` - or `auto` (the default:
  each sentence in the language of its script, so one text can mix languages; Latin script is read as English, so
  name `de`, `fr`, `es`, `it`, `pt` or `id` for those).
- Long text is read in utterances of up to ~20 s (cut at sentence ends), joined by 0.3 s of silence.
- Japanese is read as written (kanji are not turned into kana first, as the reference can with OpenJTalk): give kana
  where a reading matters.
- Inline vocal tags, each a word of its own: `<laugh>`, `<chuckle>`, `<giggle>`, `<snicker>`, `<sigh>`, `<gasp>`,
  `<breath>`, `<heavy breath>`, `<exhales>`, `<phew>`, `<short pause>`, `<long pause>`, `<cough>`,
  `<throat-clearing>`, `<sneeze>`, `<yawn>`, `<sob>`, `<cry>`, `<whimper>`, `<groan>`, `<tsk>`, `<shout>`.

## Voices
`nina` (the default), `sofia`, `aliya`, `maya` (female); `omar`, `jon`, `bob`, `sam` (male). Every voice speaks every
language.

## Styles
`instructions` names a style: `warm`, `cheerful`, `excited`, `sad`, `frightened`, `calm`, `serious`, `wry`,
`tender`, `whispering`, `dramatic`, `documentary` (or one of the phrasings it was trained on, e.g. `soft and kind`,
`hushed, almost whispering`). `options.pace`: `slow` or `fast`, with a style. Free-form instructions are refused with
the list: the model knows only these.

## Cloned voices
`ref_audio` (3-15 s of one speaker) takes the place of a built-in voice by its x-vector (Qwen3-TTS Base's speaker
encoder; the card's optional `speaker` file, `nextsycl models pull libra-tts --optional`). A saved voice enrolled
for Libra (`<voice>/enrolled/libra-tts.npy`, reference/libratts/enroll.py) is spoken by name. Clone only your own
voice or one you have permission to use.

## Settings
`seed` repeats a read exactly (the reference's seeded draws). `options`: `temperature` (0.5), `top-k` (50), `greedy`
(1: always the likeliest code), `pace`, `clone-scale`.
