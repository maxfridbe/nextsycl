/** FireRedTTS3 Base's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/fireredtts3/src/lib.rs `generate` + `sentences`, model-cards/audio/fireredtts3.yml, guides/fireredtts3.md):
 *  it only clones, from a recording AND its transcript - both are required (`ref_audio` + `ref_text`, or a saved voice that has its
 *  words); no instructions, no inline tags, no built-in voices. The text is cleaned and split into sentences of 60-80 tokens, each its
 *  own generation (option split). `language`: 24 languages and 21 Chinese dialects (empty: detected); `seconds` the most for each
 *  sentence's patches (60 default, 64 s at most); the flow head's `steps` (10) and `cfg` (2.0), `seed`; request options stop,
 *  cross-fade-ms and split. */
import type { Info, SavedVoice } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form {
  text: string;
  /** a saved voice ("" a recording) */
  voice: string;
  /** the recording (a data: URL; not kept across reloads), its label and what it says (required) */
  refAudio: string;
  refName: string;
  refText: string;
  /** "" detected */
  language: string;
  seconds: number;
  seed: number | null;
  /** null: the model's own */
  steps: number | null;
  cfg: number | null;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", voice: "", refAudio: "", refName: "", refText: "", language: "", seconds: 60, seed: null, steps: null, cfg: null, options: {} });

export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.voice);

/** A saved voice can be spoken only with the words its sample says (the model continues the recording) */
export const usable = (v: SavedVoice): boolean => !!v.text?.trim();

export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  if (!info?.speech || !f.text.trim()) return false;
  const v = savedVoice(f, voices);
  if (v) return usable(v);
  return !!f.refAudio && !!f.refText.trim();
}

/** The request body: only what FireRedTTS3 takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const sp = info.speech;
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  if (!sp) return b;
  if (f.language && sp.languages.length) b.language = f.language;
  if (savedVoice(f, voices)) b.voice = f.voice;
  else {
    b.ref_audio = f.refAudio;
    b.ref_text = f.refText.trim();
  }
  if (f.seed !== null) b.seed = f.seed;
  if (f.steps !== null) b.steps = f.steps;
  if (f.cfg !== null) b.cfg = f.cfg;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
