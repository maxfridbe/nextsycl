/** VoxCPM2's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/voxcpm2/src/lib.rs `spec` + `generate`, model-cards/guides/voxcpm2.md): the text (30 languages, read
 *  from the script - no language field; no inline tags: parentheses in the text become pauses), the voice from a description
 *  (`instructions`, put in parentheses before the text), from a recording (`ref_audio` or a saved `voice`; `instructions` then
 *  steers its style), or neither (the model picks); `seconds` (the most), the flow stage's `steps` (10) and `cfg` (2.0), `seed`, and
 *  its one request option, max-ratio. Its other options (int8, continue) are load-time: not on the page. A recording's transcript
 *  is read only when the model was loaded with `continue` (a load-time option), so the page does not ask for it. No built-in voices. */
import type { Info, SavedVoice, Speech } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export type Source = "design" | "clone" | "auto";

export interface Form {
  text: string;
  source: Source;
  /** design: the voice to make up; clone: how to say it (optional) */
  instructions: string;
  /** clone: a saved voice ("" a recording) */
  voice: string;
  /** clone: the recording (a data: URL; not kept across reloads) and its label */
  refAudio: string;
  refName: string;
  seconds: number;
  seed: number | null;
  /** null: the model's own */
  steps: number | null;
  cfg: number | null;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", source: "design", instructions: "", voice: "", refAudio: "", refName: "", seconds: 60, seed: null, steps: null, cfg: null, options: {} });

/** Where the voice can come from, by what info.speech says */
export function sourcesOf(sp: Speech | null | undefined): Source[] {
  if (!sp) return [];
  const s: Source[] = [];
  if (sp.design) s.push("design");
  if (sp.clone) s.push("clone");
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

/** The request body: only what VoxCPM2 takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const sp = info.speech;
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  if (!sp) return b;
  const src = sourceOf(sp, f);
  if (src !== "auto" && f.instructions.trim()) b.instructions = f.instructions.trim();
  if (src === "clone") {
    if (savedVoice(f, voices)) b.voice = f.voice;
    else b.ref_audio = f.refAudio;
  }
  if (f.seed !== null) b.seed = f.seed;
  if (f.steps !== null) b.steps = f.steps;
  if (f.cfg !== null) b.cfg = f.cfg;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
