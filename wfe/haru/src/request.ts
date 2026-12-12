/** Haru-4B's session, from the form: pure (no DOM, no socket), tested by test/request.test.mjs.
 *
 *  Haru does not read text aloud: it holds a live, full-duplex conversation over /v1/realtime in lockstep (a 133 ms frame of
 *  the microphone in, one of its own out, silence included). What a session takes (audio/haru/src/lib.rs `settings`,
 *  glue/serve/src/realtime.rs `apply`, model-cards/guides/haru.md, docs/api/realtime.md "Lockstep models"):
 *    voice        a saved voice by name - its recording is the voice; REQUIRED (without one it stays silent: the session is refused)
 *    nextsycl.card   persona, name, gender (female/male), backchannel (low/mid/high), other_name, relationship, situation;
 *                    fields left out keep the model's own character
 *    nextsycl.language   the card's wording: en ja zh ko es fr de pt ru (info.realtime.languages)
 *    temperature, nextsycl.seed, nextsycl.options: guidance, eop-bias, speak-first, top-k, dry
 *  It takes no instructions beyond the card, no turn detection, no tools, no text turns, no built-in voices. */
import type { Info, SavedVoice } from "../../kit/types.js";
import { emptySession } from "../../kit/realtime.js";
import type { SessionCfg } from "../../kit/realtime.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form {
  /** a saved voice's name ("" the first one saved) */
  voice: string;
  language: string;
  /** the character card's fields (empty: the model's own) */
  card: Record<string, string>;
  temperature: number | null;
  seed: number | null;
  /** the engine's own session options, by name (empty: not sent) */
  options: Record<string, string>;
  /** a voice to save: a recording (a data: URL; not kept across reloads) and its label */
  refAudio: string;
  refName: string;
}

export const emptyForm = (): Form => ({ voice: "", language: "en", card: {}, temperature: null, seed: null, options: {}, refAudio: "", refName: "" });

/** the card's fields, in the order the page shows them (the server's names) */
export const CARD_FIELDS = ["persona", "name", "other_name", "gender", "backchannel", "relationship", "situation"] as const;

/** options that are for the offline request (a source recording's stereo render), not a live session */
const OFFLINE_ONLY = ["stereo"];

/** The engine's options a live session takes (info.options less the offline-only ones) */
export const sessionOptions = (info: Info | null): { name: string; value: string; help: string }[] => (info?.options ?? []).filter((o) => !OFFLINE_ONLY.includes(o.name));

/** Whether the model answers a frame a frame (it does: 133 ms) */
export const lockstep = (info: Info | null): boolean => (info?.realtime?.frame_ms ?? 0) > 0;

/** The voice that will speak: the one chosen, else the first saved (a model without voices of its own speaks a saved one) */
export function voiceOf(f: Form, voices: SavedVoice[]): string {
  const saved = voices.filter((v) => v.kind === "clone" || v.kind === "design");
  if (f.voice && saved.some((v) => v.name === f.voice)) return f.voice;
  return saved[0]?.name ?? "";
}

/** Whether a conversation can start: the model converses and a voice is there to speak with */
export const canStart = (info: Info | null, f: Form, voices: SavedVoice[]): boolean => !!info?.realtime && voiceOf(f, voices) !== "";

/** The session the form asks for, at the microphone's rate (kit/realtime.ts turns it into the session.update) */
export function session(info: Info | null, f: Form, voices: SavedVoice[], rate: number): SessionCfg {
  const c = emptySession();
  c.rate = rate;
  c.language = f.language;
  c.voice = voiceOf(f, voices);
  c.card = f.card;
  c.temperature = f.temperature === null ? null : Math.min(2, Math.max(0, f.temperature));
  c.seed = f.seed;
  c.options = chosenOptions(f.options, sessionOptions(info)) ?? {};
  return c;
}
