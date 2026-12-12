/** dots.tts's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/dotstts/src/lib.rs `generate`, model-cards/audio/dots-tts*.yml, model-cards/guides/dots-tts.md): it
 *  only clones - a recording (`ref_audio`, or a saved voice by `voice`) is required; its transcript (`ref_text`) is optional and
 *  makes a continuation of the recording (the closest likeness), without it the speaker vector alone carries the voice. The text is
 *  plain (no inline tags, no instructions, no built-in voices); `language` adds the model's language tag; `seconds` is the most
 *  (60 default, 80 s at most with the recording's); `seed`. Four cards share the arch and differ in their flow stage (their own
 *  info.defaults): SOAR samples in `steps` 10 with guidance `cfg` 1.2; MeanFlow (4 steps) has guidance fused into the weights
 *  (cfg does nothing); the one-step and two-step checkpoints are fixed (the two-step refuses any other count). So the page shows
 *  steps only for a checkpoint whose own steps are above 2, and guidance only for one whose own is above 0. Request options: eos and
 *  speaker-scale (the others are load-time). */
import type { Info, SavedVoice } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form {
  text: string;
  /** a saved voice ("" a recording) */
  voice: string;
  /** the recording (a data: URL; not kept across reloads), its label and what it says */
  refAudio: string;
  refName: string;
  refText: string;
  /** "" auto */
  language: string;
  seconds: number;
  seed: number | null;
  /** null: the checkpoint's own */
  steps: number | null;
  cfg: number | null;
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", voice: "", refAudio: "", refName: "", refText: "", language: "", seconds: 60, seed: null, steps: null, cfg: null, options: {} });

/** Whether this checkpoint's steps are the user's to set (the one- and two-step checkpoints are fixed) */
export const stepsEditable = (info: Info | null): boolean => (info?.defaults?.steps ?? 0) > 2;
/** Whether this checkpoint has guidance to set (MeanFlow and the few-step ones carry it in their weights: defaults.cfg 0) */
export const cfgEditable = (info: Info | null): boolean => (info?.defaults?.cfg ?? 0) > 0;

export const savedVoice = (f: Form, voices: SavedVoice[]): SavedVoice | undefined => voices.find((v) => v.name === f.voice);

/** What the clone will be: with the recording's words, a continuation of it; without, its speaker vector */
export function cloneKind(f: Form, voices: SavedVoice[]): "continuation" | "speaker-vector" {
  const v = savedVoice(f, voices);
  return (v ? !!v.text : !!f.refText.trim()) ? "continuation" : "speaker-vector";
}

export function canGo(info: Info | null, f: Form, voices: SavedVoice[]): boolean {
  if (!info?.speech || !f.text.trim()) return false;
  return !!f.refAudio || !!savedVoice(f, voices);
}

/** The request body: only what dots.tts takes */
export function body(info: Info, f: Form, voices: SavedVoice[]): Record<string, unknown> {
  const sp = info.speech;
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  if (!sp) return b;
  if (f.language && sp.languages.length) b.language = f.language;
  if (savedVoice(f, voices)) b.voice = f.voice;
  else {
    b.ref_audio = f.refAudio;
    if (f.refText.trim() && sp.clone_takes_text) b.ref_text = f.refText.trim();
  }
  if (f.seed !== null) b.seed = f.seed;
  if (f.steps !== null && stepsEditable(info)) b.steps = f.steps;
  if (f.cfg !== null && cfgEditable(info)) b.cfg = f.cfg;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
