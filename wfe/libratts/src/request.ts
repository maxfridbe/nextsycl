/** Libra-TTS's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  What the engine reads (audio/qwen3tts/src/libra/mod.rs, model-cards/guides/libra-tts.md): the text with its inline vocal tags, `voice`
 *  (one of eight; nina when none), `language` (a code or auto: each sentence by its script), `instructions` (ONE OF TWELVE STYLES: free-form
 *  instructions are refused), `seed`, `seconds`, and its options temperature, top-k, greedy, pace (slow | fast, only with a style).
 *  Cloning is OFF on the card (user decision 2026-12-04): no recording, no saved voice, no transcript - and the engine's enrolled /
 *  in-context / clone-scale options belong to that experiment, so they are never shown or sent. No steps or guidance (no flow stage). */
import type { Info } from "../../kit/types.js";
import { chosenOptions } from "../../kit/options.js";

/** The twelve speaking styles the model was trained on (model-cards/audio/libra-tts.yml `about`, guide "Styles") */
export const STYLES = ["warm", "cheerful", "excited", "sad", "frightened", "calm", "serious", "wry", "tender", "whispering", "dramatic", "documentary"];

/** The options this page has a control for (the engine's others are the cloning experiment's) */
export const SHOWN_OPTIONS = ["temperature", "top-k", "greedy", "pace"];

export interface Form {
  text: string;
  /** "" the engine's own (nina) */
  voice: string;
  /** one of STYLES, or "" */
  style: string;
  /** "" none, else slow | fast: only with a style */
  pace: string;
  /** "" auto */
  language: string;
  seconds: number;
  seed: number | null;
  /** the sampling options, by name (empty: not sent) */
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ text: "", voice: "", style: "", pace: "", language: "", seconds: 600, seed: null, options: {} });

export const canGo = (info: Info | null, f: Form): boolean => !!info?.speech && !!f.text.trim();

/** The request body: only what this model takes */
export function body(info: Info, f: Form): Record<string, unknown> {
  const b: Record<string, unknown> = { model: info.model, input: f.text.trim(), seconds: f.seconds, response_format: "url" };
  if (f.voice) b.voice = f.voice;
  if (f.language && info.speech?.languages.length) b.language = f.language;
  if (f.style) b.instructions = f.style;
  if (f.seed !== null) b.seed = f.seed;
  const own = chosenOptions(Object.fromEntries(Object.entries(f.options).filter(([k]) => SHOWN_OPTIONS.includes(k) && k !== "pace")), info.options);
  const o: Record<string, string> = { ...own };
  // the pace is read with a style only (the engine refuses it alone)
  if (f.pace && f.style && (info.options ?? []).some((x) => x.name === "pace")) o.pace = f.pace;
  if (Object.keys(o).length) b.options = o;
  return b;
}
