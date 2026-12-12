/** The voice isolator's request, from the form: pure (no DOM), tested by test/request.test.mjs.
 *
 *  Two checkpoints share the arch and differ in what a request takes; the loaded one's info.isolator says which (never its id):
 *    streaming (lookahead_ms positions)   the recording rendered as a live stream would: lookahead_ms 0 / 20 / 40
 *    offline   (chunk_seconds, ...)       8 s chunks overlapping by 2 s: chunk_seconds, overlap_seconds
 *  What the engine reads (audio/voiceisolator/src/lib.rs, glue/serve/src/audio.rs `isolate_voice`, model-cards/guides/voice-isolator.md):
 *  the recording, those two sets, the answer's `rate`, `background` (false: no background file), and its options chunks /
 *  precision / threads. No text, voice, seed or steps. */
import type { Info, Isolator } from "../../kit/types.js";
import type { IsolateValues } from "../../kit/Isolate.js";
import { chosenOptions } from "../../kit/options.js";

export interface Form extends IsolateValues {
  /** the recording (a data: URL; not kept across reloads) and its label */
  audio: string;
  name: string;
  /** the engine's own request options, by name (empty: not sent) */
  options: Record<string, string>;
}

export const emptyForm = (): Form => ({ audio: "", name: "", lookahead: null, chunk: null, overlap: null, rate: null, background: true, options: {} });

/** Which kind the loaded checkpoint is: from what its info says it takes */
export const streaming = (iso: Isolator | null | undefined): boolean => !!iso && iso.lookahead_ms.length > 0;

export const canGo = (info: Info | null, f: Form): boolean => !!info?.isolator && !!f.audio;

/** The body of POST internal_api/audio/isolate: only what the loaded checkpoint takes is ever sent */
export function body(info: Info, f: Form): Record<string, unknown> {
  const iso = info.isolator;
  const b: Record<string, unknown> = { audio: f.audio };
  if (iso && streaming(iso)) {
    // a position it has trained (the server takes 0, 20 or 40); none chosen: its own default
    if (f.lookahead !== null && iso.lookahead_ms.includes(f.lookahead)) b.lookahead_ms = f.lookahead;
  } else {
    if (f.chunk !== null && f.chunk > 0) b.chunk_seconds = f.chunk;
    if (f.overlap !== null && f.overlap >= 0) b.overlap_seconds = f.overlap;
  }
  if (f.rate !== null) b.rate = Math.round(f.rate);
  if (!f.background) b.background = false;
  const o = chosenOptions(f.options, info.options);
  if (o) b.options = o;
  return b;
}
