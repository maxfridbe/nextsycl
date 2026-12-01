/** The only module that talks to the server. */
import type { Gpu, Info, Progress } from "./types.js";

async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

export interface SvgAnswer {
  data: { svg: string; closed: boolean; truncated: boolean; repaired: boolean; tokens: number; valid: boolean; parse_error: string | null }[];
  nextsycl: { seconds: number; prompt_seconds: number; prompt_tokens: number; tokens: number; tok_s: number; pp_tok_s: number; wh: number | null };
  error?: { message: string };
}

export const api = {
  info: () => getJSON<Info>("internal_api/info"),
  progress: () => getJSON<Progress>("internal_api/progress"),
  gpu: () => getJSON<Gpu>("internal_api/gpu"),

  /** A drawing: the picture as a data URL; an error carries the server's message. */
  async svg(body: Record<string, unknown>): Promise<SvgAnswer> {
    const r = await fetch("internal_api/svg", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = (await r.json()) as SvgAnswer;
    if (!r.ok) throw new Error(j.error?.message ?? `HTTP ${r.status}`);
    return j;
  },

  /** Stop the drawing running (the image server's cancel: the page's own stop) */
  async cancel(): Promise<void> {
    await fetch("internal_api/cancel", { method: "POST", headers: { "content-type": "application/json" }, body: "{}" });
  },
};
