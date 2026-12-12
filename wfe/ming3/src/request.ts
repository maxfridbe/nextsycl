/** Ming-3.0-tts's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/ming3/src/lib.rs `plan`, model-cards/guides/ming3-tts.md): the text, `language`, `seconds`, `seed`, the
 *  flow head's `steps` (10) and `cfg` (2.0), `voice` / `instructions` / a recording (`ref_audio` + `ref_text`), and its options task,
 *  emotion, speed, pitch, volume, dialect, split, trim. Five things it can be asked, each a `task`:
 *    voice     a built-in voice (task ip): `voice`
 *    design    a voice made up from a description (task design): `instructions`
 *    clone     a recording and its exact transcript (task tts), or a saved voice that has one: `ref_audio` + `ref_text` / `voice`
 *    delivery  a delivery instruction, no voice (task freeform): `instructions`
 *    controls  emotion | speed+pitch+volume | dialect over a recording's timbre (the recording is optional, no transcript): tasks emotion, basic, dialect
 *  The task is always sent (never inferred), so what the page shows is what the engine does. */
import type { EngineOpt, Info, SavedVoice } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export type Mode = "voice" | "design" | "clone" | "delivery" | "controls";
export type Control = "emotion" | "basic" | "dialect";

export interface Form {
  mode: Mode;
  text: string;
  /** voice: the built-in voice */
  voice: string;
  /** clone / controls: a saved voice ("" a recording) */
  saved: string;
  /** design: the voice's description; delivery: the delivery instruction */
  instructions: string;
  /** "" auto */
  language: string;
  seconds: number;
  seed: number | null;
  /** the recording (a data: URL; not kept across reloads), its label and its exact transcript */
  refAudio: string;
  refName: string;
  refText: string;
  /** controls: which of the three */
  control: Control;
  emotion: string;
  speed: string;
  pitch: string;
  volume: string;
  dialect: string;
  /** the flow head's steps and guidance: null the model's own */
  steps: number | null;
  cfg: number | null;
  /** the options without a control of their own (split, trim), by name */
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({
  mode: "voice", text: "", voice: "", saved: "", instructions: "", language: "", seconds: 30, seed: null, refAudio: "", refName: "", refText: "",
  control: "emotion", emotion: "", speed: "", pitch: "", volume: "", dialect: "", steps: null, cfg: null, options: {},
});

/** The options that have their own control on the page (the rest go through the generic fields) */
export const OWN_OPTIONS = ["task", "emotion", "speed", "pitch", "volume", "dialect"];

/** An option's choices ("a|b|c" in its example value), as the engine states them */
export function choices(opts: EngineOpt[] | undefined, name: string): string[] {
  const o = (opts ?? []).find((x) => x.name === name);
  return o && o.value.includes("|") ? o.value.split("|") : [];
}

export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.saved);

/** Whether the form can go */
export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  if (!info?.speech || !f.text.trim()) return false;
  const sv = savedVoice(f, voices);
  switch (f.mode) {
    case "voice": return !!f.voice;
    case "design":
    case "delivery": return !!f.instructions.trim();
    // the clone needs the transcript: a recording without it is refused by the engine
    case "clone": return sv ? !!sv.text?.trim() : !!f.refAudio && !!f.refText.trim();
    case "controls":
      if (f.control === "emotion") return !!f.emotion;
      if (f.control === "dialect") return !!f.dialect;
      return !!f.speed && !!f.pitch && !!f.volume;
  }
}

/** The request body: only what this mode takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  const o: Record<string, string> = {};
  const sv = savedVoice(f, voices);
  const recording = (): void => {
    if (sv) b.voice = sv.name;
    else if (f.refAudio) b.ref_audio = f.refAudio;
  };
  switch (f.mode) {
    case "voice": o.task = "ip"; b.voice = f.voice; break;
    case "design": o.task = "design"; b.instructions = f.instructions.trim(); break;
    case "delivery": o.task = "freeform"; b.instructions = f.instructions.trim(); break;
    case "clone":
      o.task = "tts";
      recording();
      if (!sv && f.refText.trim()) b.ref_text = f.refText.trim();
      break;
    case "controls":
      o.task = f.control;
      recording();
      if (f.control === "emotion") o.emotion = f.emotion;
      else if (f.control === "dialect") o.dialect = f.dialect;
      else { o.speed = f.speed; o.pitch = f.pitch; o.volume = f.volume; }
      break;
  }
  // the language line is not sent for a dialect (the engine drops it)
  if (f.language && info.speech?.languages.length && !(f.mode === "controls" && f.control === "dialect")) b.language = f.language;
  if (f.seed !== null) b.seed = f.seed;
  const d = info.defaults;
  if (f.steps !== null && f.steps !== d?.steps) b.steps = f.steps;
  if (f.cfg !== null && f.cfg !== d?.cfg) b.cfg = f.cfg;
  const extra = chosenOptions(Object.fromEntries(Object.entries(f.options).filter(([k]) => !OWN_OPTIONS.includes(k))), info.options);
  b.options = { ...extra, ...o };
  return b;
}
