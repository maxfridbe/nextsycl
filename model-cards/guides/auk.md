# Prompting AuK (speech, 24 kHz; non-commercial)

No built-in voices: `input` is the text (English or Chinese), and the voice comes from one of two places.

| what you send | what you get |
|---|---|
| `ref_audio` (or a saved `voice`) | that recording's voice, cloned in one pass: 3 to 30 s of clean speech works best (longer is cut at 30 s) |
| `ref_audio` + `ref_text` | the same clone; the transcript only sets the length of what is said (its seconds a byte of text) |
| `instructions` | a voice made up from the description: `A calm middle-aged man, deep voice, slow` |
| `input` alone | a voice the model picks |

A recording and a description do not mix: send one.

## Length
AuK makes the whole utterance at once over a fixed number of latents (50 a second), so the length is decided up front:
send `seconds` for the exact length, or leave it out and it is guessed from the transcript (if sent) or the text
(about 14 characters a second). Too short a length rushes the text; too long adds silence. Up to 60 s.

## Settings
`steps` (32; more: finer, slower), `cfg` (2.0; higher follows the text and the voice more tightly), `seed`.
`options`: `sway` (-1: the sampling times bent toward the start, as the release; 0 an even grid), `speed` (1.0: divides a
guessed length).

## Licence
AuK is MIT, but its text encoder is Qwen2.5-Omni-3B (Qwen Research License): research and non-commercial use only.
