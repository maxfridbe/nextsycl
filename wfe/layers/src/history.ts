/** The server's history, as runs. Pure (no DOM): the server keeps one entry a layer (kind "layer", `layer` = its place,
 *  the caption as `prompt`, a url ending in <stem>-layerN.png); every layer of one decomposition shares <stem>. */

/** One entry of GET internal_api/history (the fields the page reads) */
export interface HistoryEntry {
  kind?: string;
  url?: string;
  prompt?: string;
  seed?: number;
  steps?: number;
  seconds?: number;
  wh?: number | null;
  width?: number;
  height?: number;
  layer?: number;
  created?: number;
}

export interface RunLayer {
  index: number;
  url: string;
}

/** One past decomposition */
export interface HistoryRun {
  /** the file stem shared by its layers */
  id: string;
  caption: string;
  seed: number;
  steps: number;
  seconds: number;
  created: number;
  width: number;
  height: number;
  /** the layers, bottom first (their `layer` order) */
  layers: RunLayer[];
}

const LAYER_FILE = /^(.*)-layer(\d+)\.png$/;

/** the file name a link ends in */
const nameOf = (u: string): string => (u.split("?")[0] ?? "").split("/").pop() ?? "";

/** the model's name as the server writes it into a file stem (image.rs: anything but letters, digits and dash becomes "_") */
export const modelStem = (model: string): string => model.replace(/[^A-Za-z0-9-]/g, "_");

/** Runs from the history: only layer entries, only this model's files when `model` is given, grouped by stem, newest run first,
 *  each run's layers in order. A run with a gap or a duplicate keeps what it has. */
export function groupRuns(entries: readonly HistoryEntry[] | null | undefined, model?: string): HistoryRun[] {
  const runs = new Map<string, HistoryRun>();
  const want = model ? `-${modelStem(model)}` : null;
  for (const e of entries ?? []) {
    if (e?.kind !== "layer" || typeof e.url !== "string") continue;
    const m = LAYER_FILE.exec(nameOf(e.url));
    if (!m) continue;
    const id = m[1] ?? "";
    if (want && !id.endsWith(want)) continue;
    const index = typeof e.layer === "number" ? e.layer : Number(m[2] ?? 0);
    let r = runs.get(id);
    if (!r) {
      r = { id, caption: e.prompt ?? "", seed: e.seed ?? 0, steps: e.steps ?? 0, seconds: e.seconds ?? 0, created: e.created ?? 0, width: e.width ?? 0, height: e.height ?? 0, layers: [] };
      runs.set(id, r);
    }
    if (!r.layers.some((l) => l.index === index)) r.layers.push({ index, url: e.url });
    r.created = Math.max(r.created, e.created ?? 0);
  }
  for (const r of runs.values()) r.layers.sort((a, b) => a.index - b.index);
  return [...runs.values()].sort((a, b) => b.created - a.created || (a.id < b.id ? 1 : -1));
}

/** The answer of image.layers split into the model's read-back (item 0, when the answer has one more than the layers asked
 *  for) and the layers (bottom first). The answer's `layers` says how many were asked; `askedFallback` is the request's. */
export function splitAnswer<T>(a: { data: readonly T[]; layers?: number | null }, askedFallback: number): { readback: T | null; layers: T[] } {
  const asked = a.layers ?? askedFallback;
  const has = a.data.length === asked + 1;
  return { readback: has ? (a.data[0] ?? null) : null, layers: has ? a.data.slice(1) : [...a.data] };
}

/** An error as the text the page shows: the message, never "[object Object]" and never empty */
export function errorText(e: unknown): string {
  if (e instanceof Error) return e.message || e.name;
  if (typeof e === "string") return e || "failed";
  try {
    const s = JSON.stringify(e);
    return s && s !== "{}" ? s : String(e);
  } catch {
    return String(e);
  }
}

