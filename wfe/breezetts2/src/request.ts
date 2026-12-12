/** Breeze TTS 2's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/breezetts2/src/lib.rs spec()/drawing(), model-cards/audio/breeze-tts-2.yml):
 *    the text (with its vocal events), `instructions` (a voice description when there is no recording: design; a direction when
 *    there is one), a recording and ITS EXACT TRANSCRIPT (`ref_audio` + `ref_text`, required together; or a saved voice that has
 *    its text), `cfg` (the guidance, used only with instructions), `seconds`, `seed`, and its options (temperature, top-k,
 *    greedy). No built-in voices, no language field (it reads the text), no steps. */
import type { Info, SavedVoice } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

/** design: the voice is made from a description (or the model's own with none); clone: from a recording (+ direction) */
export type Source = "design" | "clone";

export interface Form {
  text: string;
  source: Source;
  /** design: the voice to make up; clone: how to steer the cloned voice (direction) */
  instructions: string;
  /** clone: a saved voice ("" a recording) */
  voice: string;
  seconds: number;
  seed: number | null;
  /** the guidance with instructions (null: the model's own) */
  cfg: number | null;
  /** clone: the recording (a data: URL; not kept across reloads), its label and its exact transcript */
  refAudio: string;
  refName: string;
  refText: string;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", source: "design", instructions: "", voice: "", seconds: 60, seed: null, cfg: null, refAudio: "", refName: "", refText: "", options: {} });

/** A saved voice this model can clone from: it has to carry what its sample says */
export const usableVoice = (v: SavedVoice): boolean => !!v.text && v.kind === "clone";

export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.voice && usableVoice(v));

/** Whether the form can go */
export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  if (!info?.speech || !f.text.trim()) return false;
  if (f.source === "design") return true;
  return !!savedVoice(f, voices) || (!!f.refAudio && !!f.refText.trim());
}

/** The request body: only what Breeze TTS 2 takes */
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
  // the guidance steers the instruction branch: without instructions the model ignores it
  if (ins && f.cfg !== null) b.cfg = f.cfg;
  if (f.seed !== null) b.seed = f.seed;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
