/** What the buttons do: build the request from the form, send it, keep the result. */
import { api } from "./api.js";
import { render, saveForm, state } from "./state.js";
import type { HistoryItem, Result, UpscaleVariant } from "./types.js";
import { clamp, readSource } from "./util.js";

/** The variant the form has chosen (the card's own list) */
export const variantOf = (): UpscaleVariant | undefined => state.info?.upscale?.find((v) => v.variant === state.form.variant);

/** A tile-based upscaler (Real-ESRGAN, waifu2x) takes a tile; the diffusion ones (SeedVR2, FlashVSR) work on the whole frame */
export const tiles = (): boolean => !state.info?.clips;

/** FlashVSR's noise seed is a request field; SeedVR2's is a load option (not offered here) */
export const takesSeed = (): boolean => state.info?.arch === "flashvsr";

/** The scale a variant opens with: 2x when it offers it, else its first */
export const defaultScale = (v: UpscaleVariant): number => (v.scales.includes(2) ? 2 : v.scales[0] ?? 2);

/** The first time the card is known (and whenever it changes): the form keeps only what the card offers. */
export function adoptDefaults(): void {
  const info = state.info;
  const list = info?.upscale ?? [];
  if (!info || !list.length) return;
  const f = state.form;
  const v = list.find((x) => x.variant === f.variant) ?? list[0];
  if (!v) return;
  f.variant = v.variant;
  if (f.scale === null || !v.scales.includes(f.scale)) f.scale = defaultScale(v);
  const levels = v.noise ?? [];
  if (!levels.length) f.noise = null;
  else if (f.noise === null || !levels.includes(f.noise)) f.noise = levels.includes(0) ? 0 : levels[0] ?? null;
  // a clip needs an engine that takes them; the clip upscalers open on a clip
  if (adopted !== info.model) {
    adopted = info.model;
    if (info.clips && (state.source === null || state.source.kind === "video")) f.mode = "clip";
  }
  if (!takesSeed()) f.seed = null;
  if (!tiles()) f.tile = null;
  // only options this card has
  const names = new Set((info.options ?? []).map((o) => o.name));
  for (const k of Object.keys(f.options)) if (!names.has(k)) delete f.options[k];
}
let adopted = "";

export function setVariant(id: string): void {
  state.form.variant = id;
  state.form.scale = null;
  adoptDefaults();
  saveForm();
  render();
}

export function setMode(m: "image" | "clip"): void {
  if (state.form.mode === m) return;
  state.form.mode = m;
  // a source of the other kind no longer fits
  if (state.source && state.source.kind !== (m === "clip" ? "video" : "image")) state.source = null;
  saveForm();
  render();
}

export function randomSeed(): void {
  state.form.seed = Math.floor(Math.random() * 1_000_000);
  saveForm();
  render();
}

/** A file the user gave: a picture for the picture mode, a clip for the clip mode (the mode follows the file) */
export async function takeFile(blob: Blob, name: string): Promise<void> {
  try {
    const s = await readSource(blob, name);
    if (s.kind === "video" && !state.info?.upscale?.length) throw new Error("this server does not upscale clips");
    state.source = s;
    state.form.mode = s.kind === "video" ? "clip" : "image";
    state.error = null;
    state.status = `${s.name} (${s.w}×${s.h})`;
  } catch (e) {
    state.error = e instanceof Error ? e.message : String(e);
  }
  render();
}

/** The output size at the chosen scale (the source's sides times it) */
export function outputSize(): [number, number] | null {
  const s = state.source;
  const k = state.form.scale;
  return s && s.w && s.h && k ? [s.w * k, s.h * k] : null;
}

/** The request: only what this card's engine takes. A picture goes to images/upscale, a clip to videos/upscale. */
export function body(): Record<string, unknown> {
  const f = state.form;
  const info = state.info;
  const v = variantOf();
  const b: Record<string, unknown> = { model: info?.model, variant: f.variant, response_format: info?.saves === false ? "b64_json" : "url" };
  if (f.scale !== null) b.scale = f.scale;
  if (v?.noise?.length && f.noise !== null) b.noise = f.noise;
  if (f.mode === "clip") {
    b.video = state.source?.url;
    b.crf = f.crf;
  } else {
    b.image = state.source?.url;
    if (tiles() && f.tile) b.tile = clamp(Math.round(f.tile), 32, 4096);
  }
  if (takesSeed() && f.seed !== null) b.seed = f.seed;
  const opts = Object.fromEntries(Object.entries(f.options).filter(([, x]) => x.trim() !== "").map(([k, x]) => [k, x.trim()]));
  if (Object.keys(opts).length) b.options = opts;
  return b;
}

/** A history item as it is shown: a clip by its link's extension */
export const isClip = (h: { url: string; kind?: string }): boolean => h.kind === "upscale-video" || h.url.endsWith(".mp4");

export async function refreshHistory(): Promise<void> {
  try {
    state.history = await api.history();
  } catch {
    /* transient */
  } finally {
    state.historyLoaded = true;
    render();
  }
}

export async function run(): Promise<void> {
  const src = state.source;
  if (state.busy || !state.info || state.info.loading || !src) return;
  saveForm();
  state.busy = true;
  state.started = performance.now();
  state.error = null;
  state.status = "starting";
  render();
  try {
    const clip = state.form.mode === "clip";
    const j = clip ? await api.upscaleVideo(body()) : await api.upscale(body());
    const d = j.data[0];
    if (!d) throw new Error("the server made nothing");
    const url = d.url ?? (d.b64_json ? `data:${clip ? "video/mp4" : "image/png"};base64,${d.b64_json}` : "");
    const res: Result = {
      kind: clip ? "video" : "image", url, before: src, width: d.width, height: d.height, variant: d.variant, scale: d.scale, noise: d.noise ?? null,
      seconds: j.nextsycl.seconds, wh: j.nextsycl.wh, tiles: j.nextsycl.tiles, tile: j.nextsycl.tile, frames: d.frames ?? j.nextsycl.frames, fps: d.fps, created: j.created,
    };
    state.result = res;
    const wh = res.wh != null ? ` · ${res.wh.toFixed(2)} Wh` : "";
    state.status = `done in ${res.seconds.toFixed(1)} s${wh}`;
    await refreshHistory();
  } catch (e) {
    state.error = e instanceof Error ? e.message : String(e);
    state.status = "failed";
  }
  state.busy = false;
  state.started = null;
  render();
}

export function open(h: HistoryItem | null): void {
  state.zoom = h;
  render();
}
