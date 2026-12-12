/** ACE-Step 1.5's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/acestep/src/lib.rs `song()` and OPTIONS, model-cards/guides/acestep.md): the caption
 *  (`instructions`), the lyrics (`input`; empty = an instrumental), `seconds` (a song from words alone: 1 to 600; from a recording
 *  the song is as long as the recording), the flow's `steps`, `seed`, a recording (`audio`) for the tasks that start from one, and
 *  the engine's request options: bpm, key, time-signature, language, task, track, source-lyrics, edit-n-min/max/avg, cover-strength,
 *  cover-noise, repaint-start/end/mode/strength, planner (+ the load-and-request ones: shift, dcw, normalize, decode-chunk,
 *  vae-sample). Two checkpoints share the engine: the turbo (text2music, cover, repaint, edit; guidance distilled in, so `cfg` is
 *  not used; the planner LM) and the base (lego, the track made in a recording's context; real guidance; no planner). Which one is
 *  loaded is read from `info.defaults` (the base's guidance is over 1), never from the card's id. */
import type { Info } from "../../kit/types.js";
import type { TagSpec } from "../../kit/TagText.js";
import { chosenOptions } from "../../kit/options.js";

export type Task = "text2music" | "cover" | "repaint" | "edit" | "lego";

export interface Form {
  /** the caption: genre, mood, instruments, the voice, the production */
  prompt: string;
  lyrics: string;
  seconds: number;
  steps: number | null;
  /** the base checkpoint's guidance (the turbo has none) */
  cfg: number | null;
  seed: number | null;
  task: Task;
  /** the recording for a task that starts from one: a data: URL ("" none) and its name; never kept across reloads */
  source: string;
  sourceName: string;
  /** the engine's own request options by name: bpm, key, time-signature, language, track, source-lyrics ... ("" = not set) */
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ prompt: "", lyrics: "", seconds: 60, steps: null, cfg: null, seed: null, task: "text2music", source: "", sourceName: "", options: {} });

/** The structure tags the guide names, each on a line of its own (model-cards/guides/acestep.md, "The lyrics") */
export const LYRIC_TAGS: TagSpec[] = ["Verse", "Pre-Chorus", "Chorus", "Bridge", "Outro", "Instrumental"]
  .map((t) => ({ tag: `[${t}]`, line: true, hint: `${t}: on a line of its own` }));

/** The lyrics' languages (audio/acestep/src/fsm.rs LANGUAGES; "unknown", none said, is the empty choice) */
export const LANGUAGES = ["ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi", "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt",
  "ms", "ne", "nl", "no", "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh"];
export const TIME_SIGNATURES = ["2", "3", "4", "6"];
export const TRACKS = ["vocals", "drums", "bass", "guitar"];
export const REPAINT_MODES = ["balanced", "conservative", "aggressive"];
export const BPM_RANGE: [number, number] = [30, 300];

/** Length presets, seconds */
export const LENGTHS: [string, number][] = [["0:30", 30], ["1:00", 60], ["2:00", 120], ["3:00", 180], ["5:00", 300], ["10:00", 600]];

/** The options the page draws as controls of their own; the rest of info.options (shift, dcw, normalize ...) go under Advanced */
export const HANDLED = ["bpm", "key", "time-signature", "language", "task", "track", "source-lyrics", "edit-n-min", "edit-n-max", "edit-n-avg", "cover-strength", "cover-noise",
  "repaint-start", "repaint-end", "repaint-mode", "repaint-strength", "planner"];

export const hasOption = (info: Info | null, name: string): boolean => !!info?.options?.some((o) => o.name === name);

/** The base checkpoint: its guidance is real (the turbo's is distilled in, 1) */
export const isBase = (info: Info | null): boolean => (info?.defaults?.cfg ?? 1) > 1;

/** The tasks this checkpoint offers (the engine must list `task` and take a recording for any but a song from words) */
export function tasksOf(info: Info | null): Task[] {
  const recording = info?.sources !== false && hasOption(info, "task");
  if (isBase(info)) return recording ? ["lego", "cover", "repaint", "edit"] : [];
  return recording ? ["text2music", "cover", "repaint", "edit"] : ["text2music"];
}

/** The task in force: the form's if this checkpoint offers it, else its first */
export function taskOf(info: Info | null, f: Form): Task {
  const t = tasksOf(info);
  return t.includes(f.task) ? f.task : (t[0] ?? "text2music");
}

export const needsRecording = (t: Task): boolean => t !== "text2music";

/** The options each task reads (the engine ignores the rest; the page does not send them) */
export function optionsFor(task: Task, base: boolean): string[] {
  const metas = ["bpm", "key", "time-signature", "language"];
  switch (task) {
    case "text2music": return [...metas, ...(base ? [] : ["planner"])];
    case "cover": return [...metas, "cover-strength", "cover-noise"];
    case "repaint": return [...metas, "repaint-start", "repaint-end", "repaint-mode", "repaint-strength", "cover-strength"];
    case "edit": return [...metas, "source-lyrics", "edit-n-min", "edit-n-max", "edit-n-avg"];
    case "lego": return [...metas, "track"];
  }
}

export function canGo(info: Info | null, f: Form): boolean {
  if (!info?.defaults || tasksOf(info).length === 0) return false;
  const t = taskOf(info, f);
  if (!needsRecording(t)) return !!f.prompt.trim();
  if (!f.source) return false;
  if (t === "edit" && !(f.options["source-lyrics"] ?? "").trim()) return false;
  if (t === "repaint") {
    const a = Number(f.options["repaint-start"] ?? "") || 0;
    const e = (f.options["repaint-end"] ?? "").trim();
    if (e !== "" && Number(e) >= 0 && Number(e) <= a) return false;
  }
  return true;
}

/** The request body. Only what this task reads goes: a recording and the options of its task, the length only for a song from
 *  words alone, steps when they differ from the model's own, guidance only for the base checkpoint. */
export function body(info: Info, f: Form): Record<string, unknown> {
  const d = info.defaults;
  const task = taskOf(info, f);
  const b: Record<string, unknown> = { model: info.model, instructions: f.prompt.trim(), input: f.lyrics.trim(), response_format: "url" };
  if (needsRecording(task)) b.audio = f.source;
  else b.seconds = f.seconds;
  if (f.seed !== null) b.seed = f.seed;
  if (f.steps !== null && f.steps !== d?.steps) b.steps = f.steps;
  if (isBase(info) && f.cfg !== null && f.cfg !== d?.cfg) b.cfg = f.cfg;
  const read = new Set(optionsFor(task, isBase(info)));
  const mine: Record<string, string> = {};
  for (const [k, v] of Object.entries(f.options)) if (read.has(k) || !HANDLED.includes(k)) mine[k] = v;
  if (task !== "text2music") mine.task = task;
  const o = chosenOptions(mine, info.options);
  if (o) b.options = o;
  return b;
}
