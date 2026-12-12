/** ZONOS3-Mini's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/zonos3/src/lib.rs, markup.rs, model-cards/guides/zonos3.md): the text with its markup ([pause 0.25|0.5|1|2],
 *  [start], [ipa ...], [steer ID=DOSE]...[/steer]), `voice` (one of 27 presets, or none) or a recording / saved voice (cloned by its speaker
 *  embedding: no transcript is read), `language` (the text decides when empty), `seconds`, `seed`, `cfg` (speaker guidance, 1 = off) and its
 *  options. Two requests: speaking, and editing a recording (`/internal_api/audio/edit`: the recording, what it says, what it should say). */
import type { EngineOpt, Info, SavedVoice } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export type Mode = "speak" | "edit";
export type Source = "preset" | "clone";

export interface Form {
  mode: Mode;
  text: string;
  /** speak: a preset or a recording / saved voice */
  source: Source;
  /** preset: "" the engine's own default (savannah) */
  voice: string;
  /** clone: a saved voice ("" a recording) */
  saved: string;
  refAudio: string;
  refName: string;
  /** "" the text decides */
  language: string;
  seconds: number;
  seed: number | null;
  /** speaker guidance: null the model's own (1: off) */
  cfg: number | null;
  /** the engine's own request options, by name (empty: not sent) */
  options: Record<string, string>;
  /** edit: the recording (a data: URL), its label, what it says, what it should say */
  editAudio: string;
  editName: string;
  original: string;
  target: string;
  /** the helpers' inputs (never sent): a steering id and dose, an IPA word */
  steerId: string;
  steerDose: number;
  ctlId: string;
  ctlDose: number;
  ipa: string;
}

export const emptyForm = (): Form => ({
  mode: "speak", text: "", source: "preset", voice: "", saved: "", refAudio: "", refName: "", language: "", seconds: 60, seed: null, cfg: null, options: {},
  editAudio: "", editName: "", original: "", target: "", steerId: "delivery.whisper", steerDose: 3, ctlId: "delivery.tempo", ctlDose: 2, ipa: "",
});

/** The steering directions that work over a span of words (`[steer ID=DOSE]words[/steer]`): markup.rs / the card's annotation. Doses are
 *  about -4..4 (0: none). */
export const SPAN_IDS: [string, string][] = [
  ["delivery.whisper", "whispered"], ["delivery.loud", "loud"], ["delivery.tempo", "faster (+) / slower (-)"], ["delivery.conversational", "conversational"],
  ["expressive.expressive", "more expressive"], ["disfluency.disfluent", "hesitant, with fillers"], ["emphasis_nv_nodur.emphasis", "emphasis"],
  ["emotions.happy", "happy"], ["emotions.sad", "sad"], ["emotions.angry", "angry"], ["emotions.fearful", "fearful"], ["emotions.surprised", "surprised"],
  ["emotions.serene", "serene"], ["emotions.proud", "proud"], ["emotions.disappointed", "disappointed"],
  ["mood.valence", "mood: pleasant (+) / unpleasant (-)"], ["mood.arousal", "mood: energetic (+) / calm (-)"], ["mood.dominance", "mood: dominant (+) / submissive (-)"],
  ["mood.loudness", "mood: loud"], ["mood.tempo", "mood: fast"],
];

/** The voice's own directions: they move the speaker embedding, so only the whole take (`controls`), with a recording or speaker-mode embedding */
export const VOICE_IDS: [string, string][] = [
  ["identity.gender", "gender"], ["identity.age", "age"], ["pitch.pitch", "pitch"], ["accents_en.british", "British accent"], ["accents_en.american", "American accent"],
  ["accents_en.irish", "Irish accent"], ["accents_en.indian", "Indian accent"], ["texture.husky", "husky"], ["texture.raspy", "raspy"], ["texture.deep", "deep"],
  ["texture.soft", "soft"], ["room.clean", "clean room"],
];

const dose = (d: number): string => String(Math.round(d * 100) / 100);

/** `[steer ID=DOSE]selected words[/steer]` over the selection start..end (none selected: an empty pair with the caret between) */
export function wrapSteer(text: string, start: number, end: number, id: string, d: number): { text: string; caret: number } {
  const a = Math.max(0, Math.min(start, text.length));
  const b = Math.max(a, Math.min(end, text.length));
  const open = `[steer ${id}=${dose(d)}]`;
  const wrapped = `${open}${text.slice(a, b)}[/steer]`;
  return { text: text.slice(0, a) + wrapped + text.slice(b), caret: b > a ? a + wrapped.length : a + open.length };
}

/** `[start]` is the text's first thing, once: put it first, or take it away again */
export function toggleStart(text: string): string {
  return /^\s*\[start\]/.test(text) ? text.replace(/^\s*\[start\]\s*/, "") : `[start]${text}`;
}

/** The `controls` option ("ID=DOSE, ID=DOSE") with `id` set to `d` (replaced when there, else added; a dose of 0 takes it out) */
export function setControl(controls: string, id: string, d: number): string {
  const parts = controls.split(",").map((p) => p.trim()).filter((p) => p !== "" && p.split("=")[0]?.trim() !== id);
  if (d !== 0) parts.push(`${id}=${dose(d)}`);
  return parts.join(", ");
}

/** An option's choices ("a|b" in its example value) */
export function choices(opts: EngineOpt[] | undefined, name: string): string[] {
  const o = (opts ?? []).find((x) => x.name === name);
  return o && o.value.includes("|") ? o.value.split("|") : [];
}

/** Whether the loaded model can edit (info.edits, sent by the audio server) */
export const canEdit = (info: Info | null): boolean => (info as (Info & { edits?: boolean }) | null)?.edits === true;

export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.saved);

/** Whether the form can go */
export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  if (!info?.speech) return false;
  if (f.mode === "edit") return canEdit(info) && !!f.editAudio && !!f.original.trim() && !!f.target.trim();
  if (!f.text.trim()) return false;
  return f.source === "preset" || !!f.refAudio || !!savedVoice(f, voices);
}

/** The speech request body: only what this model takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  if (f.source === "clone" && info.speech?.clone) {
    if (savedVoice(f, voices)) b.voice = f.saved;
    else b.ref_audio = f.refAudio;
  } else if (f.voice) b.voice = f.voice;
  if (f.language && info.speech?.languages.length) b.language = f.language;
  if (f.seed !== null) b.seed = f.seed;
  if (f.cfg !== null && f.cfg !== info.defaults?.cfg) b.cfg = f.cfg;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}

/** The edit request body (audio.edit): the recording, what it says, what it should say; the two options an edit reads (temperature, normalize) */
export function editBody(info: Info, f: Form): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, audio: f.editAudio, original_text: f.original.trim(), target_text: f.target.trim(), response_format: "url" };
  if (f.language && info.speech?.languages.length) b.language = f.language;
  if (f.seed !== null) b.seed = f.seed;
  const o = chosenOptions(Object.fromEntries(Object.entries(f.options).filter(([k]) => k === "temperature" || k === "normalize")), info.options);
  if (o) b.options = o;
  return b;
}
