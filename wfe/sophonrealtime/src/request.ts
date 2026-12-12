/** Sophon-Realtime's session, from the form: pure (no DOM, no socket), tested by test/request.test.mjs.
 *
 *  A live voice conversation over /v1/realtime: the 32B brain hears your speech itself, decides when you have finished, writes
 *  a reply and speaks it as it is written; you can cut in. What a session takes (audio/sophon/src/lib.rs, glue/serve/src/realtime.rs
 *  `apply`, model-cards/guides/sophon-realtime.md, docs/api/realtime.md):
 *    voice          chelsie / brand (info.realtime.voices), or a saved voice by name (cloned)
 *    instructions   a system prompt (empty: its own, Sophon)
 *    nextsycl.language   en zh de fr es it pt ja ru
 *    turn_detection.silence_duration_ms   the longest pause before it answers anyway (2 s by default)
 *    max_response_output_tokens, temperature, nextsycl.seed, nextsycl.options (greedy, turn-checks, turn-thresholds, clone, ...)
 *    a turn typed as text (conversation.item.create + response.create)
 *  Two cards share the arch and differ in their voice: the -tags card's own talker PERFORMS [laughter] [breath] [sigh] [cough]
 *  [quick_breath] <laughter> <strong> (its info.speech.events lists them); the plain card's Base talker would read them aloud, so it
 *  has them taken out - and its page shows none (decided from info, never the card id). */
import type { Info, SavedVoice } from "../../kit/types.js";
import { emptySession, performedTags } from "../../kit/realtime.js";
import type { SessionCfg } from "../../kit/realtime.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form {
  /** a built-in voice or a saved voice's name ("" its first built-in one) */
  voice: string;
  language: string;
  instructions: string;
  /** the longest pause (s) before it answers anyway; null: its own (2) */
  pause: number | null;
  maxTokens: number | null;
  temperature: number | null;
  seed: number | null;
  /** the engine's own session options, by name (empty: not sent) */
  options: Record<string, string>;
  /** a turn typed as text, not kept across reloads */
  say: string;
  /** a voice to save: a recording (a data: URL; not kept across reloads) and its label */
  refAudio: string;
  refName: string;
}

export const emptyForm = (): Form => ({ voice: "", language: "en", instructions: "", pause: null, maxTokens: null, temperature: null, seed: null, options: {},
                                        say: "", refAudio: "", refName: "" });

/** The sound tags this card's voice performs (info.speech.events): none on the plain card, whose voice would read them aloud */
export const tagsOf = (info: Info | null): string[] => performedTags(info?.speech?.events);

/** The tags a brain writes, as patterns: taken out of an answer shown on the plain card (its voice does not perform them) */
export const TAG_PATTERNS: RegExp[] = [/\[(?:laughter|breath|sigh|cough|quick_breath)\]/g, /<\/?(?:laughter|strong)>/g];

/** An answer's text for the page: tags kept where the voice performs them, else taken out */
export function shownText(info: Info | null, text: string): string {
  if (tagsOf(info).length) return text;
  let t = text;
  for (const r of TAG_PATTERNS) t = t.replace(r, "");
  return t.replace(/ {2,}/g, " ");
}

/** The saved voices the model can speak (it clones) */
export const speakable = (info: Info | null, voices: SavedVoice[]): SavedVoice[] =>
  info?.realtime?.clone ? voices.filter((v) => v.kind === "clone" || v.kind === "design") : [];

/** The voice that will speak: the one chosen if it is still there, else its first built-in one, else the first saved */
export function voiceOf(info: Info | null, f: Form, voices: SavedVoice[]): string {
  const built = info?.realtime?.voices ?? [];
  if (f.voice && (built.includes(f.voice) || speakable(info, voices).some((v) => v.name === f.voice))) return f.voice;
  return built[0] ?? speakable(info, voices)[0]?.name ?? "";
}

export const canStart = (info: Info | null): boolean => !!info?.realtime;

/** The session the form asks for, at the microphone's rate (kit/realtime.ts turns it into the session.update) */
export function session(info: Info | null, f: Form, voices: SavedVoice[], rate: number): SessionCfg {
  const c = emptySession();
  c.rate = rate;
  c.language = f.language;
  c.voice = voiceOf(info, f, voices);
  c.instructions = f.instructions;
  c.pause = f.pause === null ? null : Math.max(0.3, f.pause);
  c.maxTokens = f.maxTokens;
  c.temperature = f.temperature === null ? null : Math.min(2, Math.max(0, f.temperature));
  c.seed = f.seed;
  c.options = chosenOptions(f.options, info?.options) ?? {};
  return c;
}
