/** MiniMax Music 3's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/minimaxmusic3/src/lib.rs, model-cards/guides/minimax-music3.md): the description (sent as
 *  `instructions`: required), the lyrics (`input`; empty = an instrumental, the engine writes "[instrumental]"), the length
 *  (`seconds`, up to defaults.max_seconds: 6 minutes), the flow stage's `steps` and guidance `cfg`, and the `seed`. Its
 *  own options (int8, dit-int8) are load-time: none is a request's. No language, no voices, no reference recording. */
import type { Info } from "../../kit/types.js";
import type { TagSpec } from "../../kit/TagText.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form {
  /** genre, mood, tempo, instruments, the voice, the production */
  prompt: string;
  lyrics: string;
  seconds: number;
  /** null: the model's own (info.defaults) */
  steps: number | null;
  cfg: number | null;
  seed: number | null;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ prompt: "", lyrics: "", seconds: 60, steps: null, cfg: null, seed: null, options: {} });

/** The structure tags the model knows, each on a line of its own; text after a tag on its line is dropped */
export const LYRIC_TAGS: TagSpec[] = ["intro", "verse", "pre-chorus", "chorus", "bridge", "instrumental", "solo", "outro"]
  .map((t) => ({ tag: `[${t}]`, line: true, hint: `${t}: on a line of its own` }));

/** Length presets, seconds */
export const LENGTHS: [string, number][] = [["0:30", 30], ["1:00", 60], ["2:00", 120], ["3:00", 180], ["4:00", 240], ["6:00", 360]];

export const canGo = (info: Info | null, f: Form): boolean => !!info?.defaults && !!f.prompt.trim();

/** The request body: steps and guidance only when they differ from the model's own */
export function body(info: Info, f: Form): Record<string, unknown> {
  const d = info.defaults;
  const b: Record<string, unknown> = { model: info.model, instructions: f.prompt.trim(), input: f.lyrics.trim(), seconds: f.seconds, response_format: "url" };
  if (f.seed !== null) b.seed = f.seed;
  if (f.steps !== null && f.steps !== d?.steps) b.steps = f.steps;
  if (f.cfg !== null && f.cfg !== d?.cfg) b.cfg = f.cfg;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
