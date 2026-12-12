/** S2 Pro's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/s2pro/src/lib.rs spec()/drawing(), model-cards/audio/s2-pro.yml):
 *    the text with free-form [bracket] tags and <|speaker:N|> turns, `instructions` (becomes such a tag: a direction for a cloned
 *    voice or the model's own), a recording and ITS EXACT TRANSCRIPT (`ref_audio` + `ref_text`, or a saved voice that has its text;
 *    up to 30 s), `seconds`, `seed`, and its options (temperature, top-p, top-k, greedy). No voice design (info.design is false),
 *    no built-in voices, no language field (it reads the script), no steps, no guidance. */
import type { Info, SavedVoice } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

/** own: the model's own voice (it varies with the seed); clone: from a recording */
export type Source = "own" | "clone";

export interface Form {
  text: string;
  source: Source;
  /** a direction for the voice (optional): it becomes an inline tag */
  instructions: string;
  /** clone: a saved voice ("" a recording) */
  voice: string;
  seconds: number;
  seed: number | null;
  refAudio: string;
  refName: string;
  refText: string;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", source: "own", instructions: "", voice: "", seconds: 60, seed: null, refAudio: "", refName: "", refText: "", options: {} });

/** A saved voice this model can clone from: it has to carry what its sample says */
export const usableVoice = (v: SavedVoice): boolean => !!v.text && v.kind === "clone";

export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.voice && usableVoice(v));

export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  if (!info?.speech || !f.text.trim()) return false;
  if (f.source === "own") return true;
  return !!savedVoice(f, voices) || (!!f.refAudio && !!f.refText.trim());
}

/** The request body: only what S2 Pro takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  const ins = f.instructions.trim();
  if (ins) b.instructions = ins;
  if (f.source === "clone") {
    if (savedVoice(f, voices)) b.voice = f.voice;
    else {
      b.ref_audio = f.refAudio;
      b.ref_text = f.refText.trim();
    }
  }
  if (f.seed !== null) b.seed = f.seed;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
