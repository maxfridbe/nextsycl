/** Qwen3-TTS's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  Three checkpoints share the arch and differ in what they take; the loaded one's info.speech says which (never its id):
 *    custom  (requires "voice")        one of its nine built-in voices (`voice`), styled by `instructions`
 *    design  (requires "instructions") the voice is made up from `instructions`
 *    clone   (requires "reference")    the voice is cloned from a recording (`ref_audio`, + `ref_text`) or a saved voice; no instructions
 *  What the engine reads (audio/qwen3tts/src/lib.rs, model-cards/guides/qwen3-tts.md): the text, language, seed, seconds, and
 *  its options temperature / top-k / greedy / streaming. No inline tags, no steps, no cfg. */
import type { Info, SavedVoice, Speech } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export type Mode = "custom" | "design" | "clone" | "unknown";

export interface Form {
  text: string;
  /** custom: how to say it; design: the voice to make up */
  instructions: string;
  /** custom: a built-in voice; clone: a saved voice ("" a recording) */
  voice: string;
  /** "" auto */
  language: string;
  seconds: number;
  seed: number | null;
  /** clone: the recording (a data: URL; not kept across reloads), its label and what it says */
  refAudio: string;
  refName: string;
  refText: string;
  /** the engine's own request options, by name (empty: not sent) */
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", instructions: "", voice: "", language: "", seconds: 60, seed: null, refAudio: "", refName: "", refText: "", options: {} });

/** Which checkpoint is loaded: from what its info says it takes */
export function modeOf(sp: Speech | null | undefined): Mode {
  if (!sp) return "unknown";
  if (sp.requires === "voice") return "custom";
  if (sp.requires === "instructions") return "design";
  if (sp.requires === "reference") return "clone";
  if (sp.clone) return "clone";
  if (sp.design) return "design";
  if (sp.voices.length) return "custom";
  return "unknown";
}

/** The saved voice chosen, if it is one */
export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.voice);

/** What a clone will be: an in-context clone continues the recording (it needs what the recording says), else its x-vector
 *  (timbre only). A saved voice with a transcript is in-context. */
export function cloneKind(sp: Speech, f: Form, voices: SavedVoice[]): "in-context" | "x-vector" {
  const v = savedVoice(f, voices);
  const said = v ? !!v.text : !!f.refText.trim();
  return said && sp.clone_takes_text ? "in-context" : "x-vector";
}

/** Whether the form can go */
export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  const sp = info?.speech;
  if (!sp || !f.text.trim()) return false;
  switch (modeOf(sp)) {
    case "custom": return !!f.voice;
    case "design": return !!f.instructions.trim();
    case "clone": return !!f.refAudio || !!savedVoice(f, voices);
    default: return false;
  }
}

/** The request body: only what this checkpoint takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const sp = info.speech;
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  if (!sp) return b;
  if (f.language && sp.languages.length) b.language = f.language;
  const mode = modeOf(sp);
  if (mode === "custom") {
    b.voice = f.voice;
    if (f.instructions.trim()) b.instructions = f.instructions.trim();
  } else if (mode === "design") {
    b.instructions = f.instructions.trim();
  } else if (mode === "clone") {
    if (savedVoice(f, voices)) b.voice = f.voice;
    else {
      b.ref_audio = f.refAudio;
      if (f.refText.trim() && sp.clone_takes_text) b.ref_text = f.refText.trim();
    }
  }
  if (f.seed !== null) b.seed = f.seed;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
