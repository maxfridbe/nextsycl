/** OmniVoice's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/omnivoice/src/lib.rs spec()/options(), text.rs resolve_instruct, model-cards/audio/omnivoice.yml):
 *    the text (with its 13 non-verbal tags), a language (one of 646, or auto), `instructions` = VOICE ATTRIBUTES only (comma-
 *    separated, at most one a kind: gender, age, pitch, whisper, an English accent, a Chinese dialect; anything else is refused),
 *    a recording and ITS TRANSCRIPT (`ref_audio` + `ref_text`, or a saved voice that has its text; up to 30 s), `steps` (1-128, 32),
 *    `cfg` (0-10, 2), `seconds` (a cap), `seed`, and its options (speed, duration, sigh-seconds, min-seconds, t-shift,
 *    layer-penalty, position-temperature, denoise, postprocess). No built-in voices. */
import type { Info, SavedVoice } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

/** design: the voice from attributes (or the model's own with none); clone: from a recording (+ attributes as direction) */
export type Source = "design" | "clone";

/** The voice attributes by kind (text.rs): a kind's items exclude each other; accents are for English text, dialects for Chinese */
export const GENDER = ["male", "female"];
export const AGE = ["child", "teenager", "young adult", "middle-aged", "elderly"];
export const PITCH = ["very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"];
export const ACCENTS = ["american accent", "british accent", "australian accent", "canadian accent", "indian accent", "chinese accent", "korean accent", "japanese accent", "portuguese accent", "russian accent"];
export const DIALECTS = ["河南话", "陕西话", "四川话", "贵州话", "云南话", "桂林话", "济南话", "石家庄话", "甘肃话", "宁夏话", "青岛话", "东北话"];

export interface Form {
  text: string;
  source: Source;
  gender: string;
  age: string;
  pitch: string;
  whisper: boolean;
  accent: string;
  dialect: string;
  /** clone: a saved voice ("" a recording) */
  voice: string;
  /** "" auto */
  language: string;
  seconds: number;
  seed: number | null;
  steps: number | null;
  cfg: number | null;
  refAudio: string;
  refName: string;
  refText: string;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", source: "design", gender: "", age: "", pitch: "", whisper: false, accent: "", dialect: "", voice: "", language: "", seconds: 15, seed: null,
                                        steps: null, cfg: null, refAudio: "", refName: "", refText: "", options: {} });

/** The attributes chosen, as the `instructions` string ("" none). A dialect is Chinese-only and an accent English-only: the form never has both. */
export function attributes(f: Form): string {
  return [f.gender, f.age, f.pitch, f.whisper ? "whisper" : "", f.accent, f.dialect].filter((x) => x).join(", ");
}

/** A saved voice this model can clone from: it has to carry what its sample says */
export const usableVoice = (v: SavedVoice): boolean => !!v.text && v.kind === "clone";

export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.voice && usableVoice(v));

export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  if (!info?.speech || !f.text.trim()) return false;
  if (f.source === "design") return true;
  return !!savedVoice(f, voices) || (!!f.refAudio && !!f.refText.trim());
}

/** The request body: only what OmniVoice takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  const ins = attributes(f);
  if (ins) b.instructions = ins;
  if (f.language && info.speech?.languages.includes(f.language)) b.language = f.language;
  if (f.source === "clone") {
    if (savedVoice(f, voices)) b.voice = f.voice;
    else {
      b.ref_audio = f.refAudio;
      b.ref_text = f.refText.trim();
    }
  }
  if (f.steps !== null) b.steps = f.steps;
  if (f.cfg !== null) b.cfg = f.cfg;
  if (f.seed !== null) b.seed = f.seed;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
