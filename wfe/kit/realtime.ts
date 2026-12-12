/** The live conversation's protocol, without any DOM or socket (docs/api/realtime.md): the session a page asks for, and the
 *  small pure parts of reading a transcript. kit/converse.ts runs the socket and the audio on top of these; a page's
 *  request.ts builds a SessionCfg from its form, and test/ runs them. */

/** What a page asks of a session, from its form */
export interface SessionCfg {
  /** the microphone's sample rate (Hz) */
  rate: number;
  language: string;
  /** a built-in voice or a saved voice's name; "" the model's own */
  voice: string;
  /** a system prompt ("" the model's own) */
  instructions: string;
  /** a lockstep model's character card, its filled fields (none: the model's own) */
  card: Record<string, string> | null;
  /** the words' sampling temperature; null: the model's own */
  temperature: number | null;
  /** null: a new one each time */
  seed: number | null;
  /** the longest pause (s) before it answers anyway (turn_detection.silence_duration_ms; the server holds at least 0.3 s); null: its own */
  pause: number | null;
  /** the most tokens in one answer; null: its own */
  maxTokens: number | null;
  /** the engine's own options, those set (name -> value) */
  options: Record<string, string>;
}

export const emptySession = (): SessionCfg => ({ rate: 48000, language: "en", voice: "", instructions: "", card: null, temperature: null, seed: null, pause: null,
                                                 maxTokens: null, options: {} });

/** The card's fields that are filled (trimmed); none filled: null */
export function filledCard(card: Record<string, string> | null | undefined): Record<string, string> | null {
  const out = Object.fromEntries(Object.entries(card ?? {}).map(([k, v]) => [k, v.trim()]).filter(([, v]) => v));
  return Object.keys(out).length ? out : null;
}

/** The `session` of a session.update: only what was set is sent, so the model's own stays where nothing was chosen */
export function sessionUpdate(c: SessionCfg): Record<string, unknown> {
  const ns: Record<string, unknown> = { input_sample_rate: c.rate, language: c.language };
  const card = filledCard(c.card);
  if (card) ns.card = card;
  if (c.seed !== null) ns.seed = Math.max(0, Math.floor(c.seed));
  const options = Object.fromEntries(Object.entries(c.options).filter(([, v]) => v.trim() !== ""));
  if (Object.keys(options).length) ns.options = options;
  const td: Record<string, unknown> = { type: "server_vad" };
  if (c.pause !== null) td.silence_duration_ms = Math.round(c.pause * 1000);
  const s: Record<string, unknown> = { modalities: ["audio", "text"], input_audio_format: "pcm16", output_audio_format: "pcm16", turn_detection: td, nextsycl: ns };
  if (c.voice) s.voice = c.voice;
  if (c.instructions.trim()) s.instructions = c.instructions.trim();
  if (c.temperature !== null) s.temperature = c.temperature;
  if (c.maxTokens !== null) s.max_response_output_tokens = Math.max(1, Math.floor(c.maxTokens));
  return s;
}

/** A user's turn typed as text: the two events that make the model answer it */
export function textTurn(text: string): Record<string, unknown>[] {
  return [
    { type: "conversation.item.create", item: { type: "message", role: "user", content: [{ type: "input_text", text: text.trim() }] } },
    { type: "response.create" },
  ];
}

/** An answer's text without sound tags (a model whose voice does not perform them: they would only be noise on the page).
 *  `tags`: regular expressions, each one tag's pattern */
export function withoutTags(text: string, tags: RegExp[]): string {
  let t = text;
  for (const r of tags) t = t.replace(r, "");
  return t.replace(/ {2,}/g, " ");
}

/** The tags a model performs, as the legend lists them: from info.speech.events (the card's annotations), nothing when
 *  its voice reads none (a plain card). "<laughter>...</laughter>" is shown as it is written. */
export function performedTags(events: string[] | undefined): string[] {
  return (events ?? []).filter((e) => e.trim() !== "");
}
