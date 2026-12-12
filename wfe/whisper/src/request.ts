/** Whisper's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/whisper/src/lib.rs, glue/serve/src/audio.rs `transcribe`, model-cards/guides/whisper.md):
 *  the recording (`audio`), `language` (a code or a name; none: the first 30 s decide), `translate` (English whatever is
 *  spoken), `words` (each word timed), `prompt` (text leading the first window), `gap_s` (the spoken stretches, split at
 *  pauses), and its options condition / no-speech / fallback. It makes no sound: no seed, no voice, no steps. */
import type { Info } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form {
  /** the recording (a data: URL; not kept across reloads) and its label */
  audio: string;
  name: string;
  /** "" auto */
  language: string;
  /** write English whatever is spoken */
  translate: boolean;
  /** time each word */
  words: boolean;
  prompt: string;
  /** the spoken stretches: split at pauses of at least this many seconds; null: not asked */
  gap: number | null;
  /** the engine's own request options, by name (empty: not sent) */
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ audio: "", name: "", language: "", translate: false, words: true, prompt: "", gap: null, options: {} });

export const canGo = (info: Info | null, f: Form): boolean => !!info?.recogniser && !!f.audio;

/** The body of POST internal_api/v1/audio/transcriptions: only what the recogniser can do is ever sent */
export function body(info: Info, f: Form): Record<string, unknown> {
  const r = info.recogniser;
  const b: Record<string, unknown> = { audio: f.audio, words: !!r?.words && f.words };
  if (f.language.trim()) b.language = f.language.trim();
  if (r?.translate && f.translate) b.translate = true;
  if (f.prompt.trim()) b.prompt = f.prompt.trim();
  if (f.gap !== null && f.gap > 0) b.gap_s = f.gap;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
