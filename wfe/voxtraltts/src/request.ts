/** Voxtral 4B TTS's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/voxtraltts/src/lib.rs spec(), model-cards/guides/voxtral-4b-tts.md): the text (plain: no tags,
 *  no instructions - it refuses `instructions`), one of its 20 preset voices (`voice`) or a saved voice enrolled for it, `language`
 *  (only when no voice is named: it picks that language's preset), `seconds`, `seed`, the flow's `steps` (1-64; upstream 7) and
 *  guidance `cfg` (0-10; upstream 1.2). No cloning from a recording (the open weights have no audio encoder): a saved voice is
 *  spoken only once it is enrolled (fitted on a GPU through the front door). Its `enrolled` option is a file path the server
 *  reads (refused in a request) and its `steps` option is the steps field: neither is offered as an option. */
import type { Info, SavedVoice } from "../../kit/types.js";

export interface Form {
  text: string;
  /** a preset's key, or an enrolled saved voice's name; "" none (the language's voice, else neutral_female) */
  voice: string;
  /** "" auto */
  language: string;
  seconds: number;
  seed: number | null;
  /** the flow's Euler steps a frame and guidance: null the model's own */
  steps: number | null;
  cfg: number | null;
}

export const emptyForm = (): Form => ({ text: "", voice: "", language: "", seconds: 60, seed: null, steps: null, cfg: null });

/** The language a preset speaks, from its key (casual_/cheerful_/neutral_ are English; else the two-letter prefix) */
const PREFIX: Record<string, string> = { fr: "french", de: "german", es: "spanish", it: "italian", pt: "portuguese", nl: "dutch", ar: "arabic", hi: "hindi" };
export function languageOf(key: string): string {
  const p = key.split("_")[0] ?? "";
  return PREFIX[p] ?? "english";
}

/** The presets by language, in the order the languages are listed (English first), empty ones left out */
export function grouped(voices: string[], languages: string[]): [string, string[]][] {
  const order = ["english", ...languages.filter((l) => l !== "english")];
  return order.map((l): [string, string[]] => [l, voices.filter((v) => languageOf(v) === l)]).filter(([, v]) => v.length > 0);
}

/** Whether a saved voice is enrolled for this model's architecture */
export const enrolledFor = (v: SavedVoice, arch: string | undefined): boolean => !!arch && !!v.enrolled?.includes(arch);

/** The saved voice the form names, if it is one */
export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.voice);

/** Whether the form can go: a text, and a saved voice only when it is enrolled */
export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  if (!info?.speech || !f.text.trim()) return false;
  const v = savedVoice(f, voices);
  return !v || enrolledFor(v, info.arch);
}

/** The request body. The language only when no voice is named (the engine uses it to choose the voice, nothing else);
 *  steps and guidance only when they differ from the model's own */
export function body(info: Info, f: Form): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  if (f.voice) b.voice = f.voice;
  else if (f.language && info.speech?.languages.length) b.language = f.language;
  if (f.seed !== null) b.seed = f.seed;
  const d = info.defaults;
  if (f.steps !== null && f.steps !== d?.steps) b.steps = f.steps;
  if (f.cfg !== null && f.cfg !== d?.cfg) b.cfg = f.cfg;
  return b;
}
