/** AuK's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/auk/src/lib.rs `plan` + `generate_once`, model-cards/guides/auk.md): the text (English or Chinese;
 *  no language field, no inline tags), the voice from ONE of three places - a description (`instructions`), a recording
 *  (`ref_audio`, or a saved voice by `voice`; its transcript `ref_text` only sets the length) or none (the model picks) - and
 *  `seconds`, the EXACT length of the speech (left out, it is guessed from the text), the flow stage's `steps` (32) and `cfg` (2.0), `seed`,
 *  and its request options sway and speed. A recording and a description do not mix (the engine refuses both), no built-in voices. */
import type { Info, SavedVoice, Speech } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export type Source = "design" | "clone" | "auto";

export interface Form {
  text: string;
  source: Source;
  /** design: the voice to make up */
  instructions: string;
  /** clone: a saved voice ("" a recording) */
  voice: string;
  /** clone: the recording (a data: URL; not kept across reloads), its label and what it says */
  refAudio: string;
  refName: string;
  refText: string;
  /** null: guessed from the text */
  seconds: number | null;
  seed: number | null;
  /** null: the model's own */
  steps: number | null;
  cfg: number | null;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", source: "clone", instructions: "", voice: "", refAudio: "", refName: "", refText: "", seconds: null, seed: null, steps: null, cfg: null, options: {} });

/** Where the voice can come from, by what info.speech says */
export function sourcesOf(sp: Speech | null | undefined): Source[] {
  if (!sp) return [];
  const s: Source[] = [];
  if (sp.clone) s.push("clone");
  if (sp.design) s.push("design");
  if (!sp.requires) s.push("auto");
  return s;
}

/** The source in force: the chosen one if the model has it, else its first */
export function sourceOf(sp: Speech | null | undefined, f: Form): Source {
  const all = sourcesOf(sp);
  return all.includes(f.source) ? f.source : all[0] ?? "auto";
}

export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.voice);

export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  const sp = info?.speech;
  if (!sp || !f.text.trim()) return false;
  switch (sourceOf(sp, f)) {
    case "design": return !!f.instructions.trim();
    case "clone": return !!f.refAudio || !!savedVoice(f, voices);
    default: return true;
  }
}

/** The request body: only what AuK takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const sp = info.speech;
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), response_format: "url" };
  if (!sp) return b;
  if (f.seconds !== null) b.seconds = f.seconds;
  const src = sourceOf(sp, f);
  if (src === "design") b.instructions = f.instructions.trim();
  if (src === "clone") {
    if (savedVoice(f, voices)) b.voice = f.voice;
    else {
      b.ref_audio = f.refAudio;
      if (f.refText.trim() && sp.clone_takes_text) b.ref_text = f.refText.trim();
    }
  }
  if (f.seed !== null) b.seed = f.seed;
  if (f.steps !== null) b.steps = f.steps;
  if (f.cfg !== null) b.cfg = f.cfg;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
