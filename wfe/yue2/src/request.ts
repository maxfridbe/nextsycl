/** YuE2's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/yue2/src/lib.rs `song()`, OPTIONS, model-cards/guides/yue2.md): the style (`instructions`: required,
 *  also for a cover), the lyrics (`input`; section tags on lines of their own), `seconds` (the most: 1 to 600, 360 unless asked;
 *  the model ends the song), the flow's `steps` (32) and the codes' guidance `cfg`, `seed`, a recording (`audio`, only when the engine
 *  has SheetSage2: `info.sources`) for a cover, and its options: cot (full | melody | off), abc (a score to sing over), sing-lead,
 *  instrumental, score-only (these three need the recording) and score-tokens. The answer carries the score the song was sung over. */
import type { Info } from "../../kit/types.js";
import type { TagSpec } from "../../kit/TagText.js";
import { chosenOptions } from "../../kit/options.js";

export type Cot = "" | "full" | "melody" | "off";

export interface Form {
  /** the style: genre, mood, tempo feel, the voice, the instruments, the production */
  prompt: string;
  lyrics: string;
  seconds: number;
  /** null: the model's own */
  steps: number | null;
  cfg: number | null;
  seed: number | null;
  /** "": the engine's default (full; melody for a cover) */
  cot: Cot;
  /** a score (ABC) to sing over instead of one drawn */
  abc: string;
  /** a cover's recording: a data: URL ("" none) and its name; never kept across reloads */
  source: string;
  sourceName: string;
  /** a cover played, not sung */
  instrumental: boolean;
  /** "": the default (the Ins lead moved to the sung voice); "0": the score as transcribed */
  singLead: "" | "0";
  /** the recording's score alone, no song */
  scoreOnly: boolean;
  scoreTokens: number | null;
}

export const emptyForm = (): Form => ({ prompt: "", lyrics: "", seconds: 360, steps: null, cfg: null, seed: null, cot: "", abc: "", source: "", sourceName: "",
  instrumental: false, singLead: "", scoreOnly: false, scoreTokens: null });

/** The section tags the guide names (model-cards/guides/yue2.md, "The lyrics"), each on a line of its own */
export const LYRIC_TAGS: TagSpec[] = [
  { tag: "[Intro]", line: true, hint: "an empty [Intro] to start with (then a blank line) keeps the first verse from running into the intro; with words it is sung" },
  { tag: "[Verse]", line: true, hint: "Verse: on a line of its own" },
  { tag: "[Pre-Chorus]", line: true, hint: "Pre-Chorus: on a line of its own" },
  { tag: "[Chorus]", line: true, hint: "Chorus: repeat it in full where it comes back" },
  { tag: "[Bridge]", line: true, hint: "Bridge: on a line of its own" },
  { tag: "[Interlude]", line: true, hint: "empty: an instrumental passage" },
  { tag: "[Outro]", line: true, hint: "Outro: on a line of its own" },
];

/** Length presets (the most; the song may end sooner), seconds */
export const LENGTHS: [string, number][] = [["1:00", 60], ["2:00", 120], ["3:00", 180], ["4:00", 240], ["6:00", 360], ["10:00", 600]];

export const SCORE_TOKENS: [number, number] = [32, 12288];

export const hasOption = (info: Info | null, name: string): boolean => !!info?.options?.some((o) => o.name === name);

/** The engine can make a cover (SheetSage2 loaded: the report says so, `sources` is the engine's own answer) */
export const canCover = (info: Info | null): boolean => !!info?.sources;

/** A recording is in the form and this engine takes one */
export const covering = (info: Info | null, f: Form): boolean => canCover(info) && f.source !== "";

/** The cot the request carries: with a recording `off` is refused by the engine (a cover sings over the recording's score), so it is never sent */
export function cotOf(info: Info | null, f: Form): Cot {
  return covering(info, f) && f.cot === "off" ? "" : f.cot;
}

export function canGo(info: Info | null, f: Form): boolean {
  if (!info?.defaults || !f.prompt.trim()) return false;
  // a score to sing over and a recording's own transcription: one or the other; no score with cot off
  if (covering(info, f) && f.abc.trim()) return false;
  if (f.abc.trim() && f.cot === "off") return false;
  // an instrumental cover is played, not sung: it contradicts sing-lead 1 only, and needs the recording
  return true;
}

/** The request body: steps, guidance and the options only when set; the cover's options only with a recording */
export function body(info: Info, f: Form): Record<string, unknown> {
  const d = info.defaults;
  const cover = covering(info, f);
  const instrumental = cover && f.instrumental;
  const b: Record<string, unknown> = { model: info.model, instructions: f.prompt.trim(), seconds: f.seconds, response_format: "url" };
  // an instrumental cover has no words to sing: the engine writes the score's sections itself
  if (!instrumental) b.input = f.lyrics.trim();
  if (cover) b.audio = f.source;
  if (f.seed !== null) b.seed = f.seed;
  if (f.steps !== null && f.steps !== d?.steps) b.steps = f.steps;
  if (f.cfg !== null && f.cfg !== d?.cfg) b.cfg = f.cfg;
  const cot = cotOf(info, f);
  const mine: Record<string, string> = {};
  if (cot) mine.cot = cot;
  if (!cover && f.abc.trim() && cot !== "off") mine.abc = f.abc.trim();
  if (cover && instrumental) mine.instrumental = "true";
  if (cover && !instrumental && f.singLead === "0") mine["sing-lead"] = "0";
  if (cover && f.scoreOnly) mine["score-only"] = "true";
  if (f.scoreTokens !== null) mine["score-tokens"] = String(f.scoreTokens);
  const o = chosenOptions(mine, info.options);
  if (o) b.options = o;
  return b;
}
