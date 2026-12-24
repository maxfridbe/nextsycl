/** MOSS-SoundEffect's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/mosssfx/src/lib.rs, model-cards/guides/moss-soundeffect.md): the description of the sound
 *  (sent as `instructions`: required), its length (`seconds`, 0.1 to defaults.max_seconds: 30, to a tenth of a second),
 *  the flow's `steps` and guidance `cfg`, the `seed`, and its request options (negative, shift, duration-suffix,
 *  decode-margin: info.options). No lyrics, no voices, no language, no recording. */
import type { Info } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form {
  /** the sound: its source, the place, how it moves */
  prompt: string;
  seconds: number;
  /** null: the model's own (info.defaults) */
  steps: number | null;
  cfg: number | null;
  seed: number | null;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ prompt: "", seconds: 10, steps: null, cfg: null, seed: null, options: {} });

/** Length presets, seconds */
export const LENGTHS: [string, number][] = [["1 s", 1], ["3 s", 3], ["5 s", 5], ["10 s", 10], ["20 s", 20], ["30 s", 30]];

/** Example descriptions (the model card's kinds: nature, city, creatures, human actions, short musical clips) */
export const EXAMPLES: string[] = [
  "A dog barking loudly in a park.",
  "Heavy rain on a tin roof, distant thunder rolling.",
  "The crisp, rhythmic click-clack of fast typing on a mechanical keyboard.",
  "A busy city street: car horns, a passing bus, footsteps on wet pavement.",
  "A single leather boot steps firmly onto a damp stone floor.",
  "A crackling campfire with wood popping in the night, crickets around.",
];

export const canGo = (info: Info | null, f: Form): boolean => !!info?.defaults && !!f.prompt.trim() && f.seconds > 0;

/** The length as the pipeline takes it: to a tenth of a second, within the model's range */
export const tenth = (s: number, max: number): number => Math.min(max, Math.max(0.1, Math.round(s * 10) / 10));

/** The request body: steps and guidance only when they differ from the model's own */
export function body(info: Info, f: Form): Record<string, unknown> {
  const d = info.defaults;
  const b: Record<string, unknown> = { model: info.model, instructions: f.prompt.trim(), seconds: tenth(f.seconds, d?.max_seconds ?? 30), response_format: "url" };
  if (f.seed !== null) b.seed = f.seed;
  if (f.steps !== null && f.steps !== d?.steps) b.steps = f.steps;
  if (f.cfg !== null && f.cfg !== d?.cfg) b.cfg = f.cfg;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
