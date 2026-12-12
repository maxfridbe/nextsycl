/** VibeVoice-1.5B's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/vibevoice/src/lib.rs prepare/generate, prompt.rs, model-cards/guides/vibevoice.md): a script
 *  (`input`) of `Speaker N:` lines, numbered from 1, up to four (a line without a speaker continues the turn before, a text
 *  without any is speaker 1's); each speaker's voice, in order, from a recording (cloned without a transcript) or a saved
 *  voice - the request's `speakers` list, one item a speaker ({voice} a saved voice, {ref_audio} a recording); a speaker
 *  without one gets a voice of the model's own (it varies with the seed). `seconds` (the most; the model ends the speech itself),
 *  `seed`, the diffusion head's `steps` (1-100, 10) and guidance `cfg` (1.3). No built-in voices, no instructions (both refused),
 *  no options, and `language` is never read - so none of those is offered. */
import type { Info, SavedVoice } from "../../kit/types.js";
import type { TagSpec } from "../../kit/TagText.js";

/** How many speakers the engine takes (info.speech.speakers; 4) */
export const MOST = 4;

export interface Form {
  /** the script */
  text: string;
  /** speaker i's saved voice ("" none) and recording (a data: URL; not kept across reloads) with its label */
  voices: string[];
  refs: string[];
  refNames: string[];
  seconds: number;
  seed: number | null;
  steps: number | null;
  cfg: number | null;
}

const blank = (): string[] => Array.from({ length: MOST }, () => "");
export const emptyForm = (): Form => ({ text: "", voices: blank(), refs: blank(), refNames: blank(), seconds: 600, seed: null, steps: null, cfg: null });

/** "Speaker N:" insert buttons for the script box */
export const speakerTags = (n: number): TagSpec[] => Array.from({ length: n }, (_, i): TagSpec => ({ tag: `Speaker ${i + 1}:`, hint: `speaker ${i + 1}'s turn, on a line of its own`, line: true }));

/** "Speaker N:" at the start of a line: (N, the rest), any case, spaces around the number and the colon (the engine's reading) */
export function speakerOf(line: string): [number, string] | null {
  const m = /^speaker\s*(\d+)\s*:(.*)$/i.exec(line.trim());
  return m ? [Number(m[1]), m[2] ?? ""] : null;
}

/** The speakers the script uses (the engine's parse: numbers from 1 are made 0-based; a text without any is speaker 1's), in
 *  turn order: speaker numbers from 1 */
export function turns(script: string): number[] {
  const raw: number[] = [];
  for (const line of script.replace(/\\n/g, "\n").split("\n")) {
    const t = line.trim();
    if (!t) continue;
    const s = speakerOf(t);
    if (s) raw.push(s[0]);
    else if (raw.length === 0) raw.push(0);
  }
  // the engine numbers from 1 (when none is 0 they are all made 0-based); the answer is 1-based either way
  return raw.every((n) => n > 0) ? raw : raw.map((n) => n + 1);
}

/** How many speakers the script has: the highest speaker's number */
export const speakersIn = (script: string): number => turns(script).reduce((a, n) => Math.max(a, n), 0);

/** The speaker that comes next after the script's last turn: the one after it, wrapping at the highest used (or 2 at the start) */
export function nextSpeaker(script: string, most = MOST): number {
  const t = turns(script);
  const last = t[t.length - 1];
  if (last === undefined) return 1;
  const used = Math.max(speakersIn(script), 2);
  return last >= Math.min(used, most) ? 1 : last + 1;
}

/** "Speaker N: " at the start of a line (a new line when the caret is mid-line), the caret after it: the pure part of the
 *  insert buttons (the kit's palette would put the text on the line after the tag) */
export function insertSpeaker(text: string, start: number, end: number, n: number): { text: string; caret: number } {
  const a = Math.max(0, Math.min(start, text.length));
  const b = Math.max(a, Math.min(end, text.length));
  const before = text.slice(0, a);
  const lead = before === "" || before.endsWith("\n") ? "" : "\n";
  const put = `${lead}Speaker ${n}: `;
  return { text: before + put + text.slice(b), caret: (before + put).length };
}

/** The speaker i's voice, if it is one: a saved voice by name, else a recording */
export function castItem(f: Form, voices: SavedVoice[], i: number): Record<string, string> | null {
  const v = f.voices[i] ?? "";
  if (v && voices.some((x) => x.name === v)) return { voice: v };
  const r = f.refs[i] ?? "";
  return r ? { ref_audio: r } : null;
}

/** The voices cast, in speaker order, up to the first speaker without one (the engine's Nth recording is speaker N's) */
export function cast(f: Form, voices: SavedVoice[]): Record<string, string>[] {
  const out: Record<string, string>[] = [];
  for (let i = 0; i < MOST; i++) {
    const c = castItem(f, voices, i);
    if (!c) break;
    out.push(c);
  }
  return out;
}

/** Speakers whose voice is chosen but cannot be used because an earlier speaker has none (numbers from 1) */
export function orphans(f: Form, voices: SavedVoice[]): number[] {
  const n = cast(f, voices).length;
  return Array.from({ length: MOST }, (_, i) => i).filter((i) => i > n && castItem(f, voices, i) !== null).map((i) => i + 1);
}

export const canGo = (info: Info | null, f: Form): boolean => !!info?.speech && !!f.text.trim() && speakersIn(f.text) <= (info.speech.speakers ?? MOST);

/** The request body: the voices as `speakers`; steps and guidance only when they differ from the model's own */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  const c = cast(f, voices);
  if (c.length) b.speakers = c;
  if (f.seed !== null) b.seed = f.seed;
  const d = info.defaults;
  if (f.steps !== null && f.steps !== d?.steps) b.steps = f.steps;
  if (f.cfg !== null && f.cfg !== d?.cfg) b.cfg = f.cfg;
  return b;
}
