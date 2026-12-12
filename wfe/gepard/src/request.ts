/** Gepard's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/gepard/src/lib.rs speak/voice/sampling, model-cards/guides/gepard.md): the text (plain: no tags,
 *  no instructions - the voice and its manner come from the preset or the recording), a preset voice (`voice`; 42 of them) or a
 *  recording to clone (`ref_audio`, no transcript; or a saved voice by name), `seconds`, `seed`, the guidance `cfg` (1: off;
 *  there is no flow stage, so no steps), and its options temperature, top-k, stop, repetition-penalty, cfg-frames, split, gap-ms,
 *  stream-first, stream-every. `language` is only checked against the four it speaks (it changes nothing), so it is not offered. */
import type { Info, SavedVoice } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form {
  text: string;
  /** a preset's key or a saved voice's name; "" the default preset (or the recording) */
  voice: string;
  seconds: number;
  seed: number | null;
  /** the guidance: null the model's own (1, off) */
  cfg: number | null;
  /** the voice to clone: a recording (a data: URL; not kept across reloads) and its label */
  refAudio: string;
  refName: string;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", voice: "", seconds: 60, seed: null, cfg: null, refAudio: "", refName: "", options: {} });

/** The preset voices' groups, by what the key says (the platform voices): their language and accent */
export type Group = "English (US)" | "English (UK)" | "Spanish (Mexico)" | "Portuguese (Brazil)" | "Dutch" | "demo clips";
export const GROUPS: Group[] = ["English (US)", "English (UK)", "Spanish (Mexico)", "Portuguese (Brazil)", "Dutch", "demo clips"];

export function groupOf(key: string): Group {
  if (/_(posh_)?london_/.test(key)) return "English (UK)";
  if (key.includes("_mexico_")) return "Spanish (Mexico)";
  if (key.includes("_brazil_")) return "Portuguese (Brazil)";
  if (key.includes("_amsterdam_")) return "Dutch";
  if (/_(boston|ny|bay_area)_/.test(key)) return "English (US)";
  return "demo clips";
}

/** A preset's gender from its key's last part (_m / _f), "" when it says none */
export function genderOf(key: string): "male" | "female" | "" {
  return key.endsWith("_m") ? "male" : key.endsWith("_f") ? "female" : "";
}

/** The presets by group, in the order of GROUPS (an empty group left out) */
export function grouped(voices: string[]): [Group, string[]][] {
  return GROUPS.map((g): [Group, string[]] => [g, voices.filter((v) => groupOf(v) === g)]).filter(([, v]) => v.length > 0);
}

/** Whether the voice named is a saved one (not a preset) */
export const isSaved = (f: Form, voices: SavedVoice[]): boolean => voices.some((v) => v.name === f.voice);

export const canGo = (info: Info | null, f: Form): boolean => !!info?.speech && !!f.text.trim();

/** The request body: a voice by name (preset or saved) wins over a recording; the guidance only when it differs from the model's own */
export function body(info: Info, f: Form): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  if (f.voice) b.voice = f.voice;
  else if (f.refAudio) b.ref_audio = f.refAudio;
  if (f.seed !== null) b.seed = f.seed;
  if (f.cfg !== null && f.cfg !== info.defaults?.cfg) b.cfg = f.cfg;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
