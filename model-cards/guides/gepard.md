# Prompting Gepard 1.1 (speech, 22.05 kHz)

A quick speech model for English (US, UK accents), Spanish (Mexico), Portuguese (Brazil) and Dutch. It speaks in a preset
voice or in a voice cloned from a recording.

| what you send | what you get |
|---|---|
| `input` alone | the text in the default voice (`tara_bay_area_f`) |
| `input` + `voice` | the text in a preset voice: its key (`matt_boston_m`) or its first name when only one voice has it (`matt`) |
| `input` + `ref_audio` (or a saved voice) | the text in that recording's voice; no transcript needed, its first 15 s are used |

The presets (gepard-inference's platform voices): en-US Boston, New York and Bay Area voices (`matt_boston_m`,
`katie_boston_f`, `james_ny_m`, `jessica_ny_f`, `tara_bay_area_f`, `jason_bay_area_m` ...), en-GB London ones (`john_london_m`,
`priya_london_f`, `emily_posh_london_f` ...), es-MX (`diego_mexico_city_m`, `ximena_mexico_city_f` ...), pt-BR
(`theo_brazil_m`, `laura_brazil_f` ...), nl-NL (`sem_amsterdam_m`, `sophie_amsterdam_f` ...) and three demo clips
(`nurisa_en`, `audio_en`, `ulan_emo`). The voice carries its accent: an English text in a Dutch voice is English with a
Dutch accent. Cloning likeness is the model's weak point (its own report: a voice similarity well under the big cloning
models'); the presets sound best.

## The text
Plain text, read as written: no tags, no instructions, no language tag (`language` is only checked against the four). Write
numbers, dates and symbols as words. A long text is split into groups of sentences of about 30 words, each said on its own
and joined by 120 ms of silence; very short texts are repeated inside the prompt as the model was trained (that is
automatic, not audible).

## Settings
`seed`; `cfg` (1.0: off; 2-3 adds a text-free second pass that sharpens the words, twice the work). `options`:
`temperature` (0.3), `top-k` (0), `stop` (0.5: the stop head's threshold), `repetition-penalty` (1.0), `cfg-frames` (0: guide
every frame), `split` (0: the whole text as one utterance), `gap-ms` (120).
