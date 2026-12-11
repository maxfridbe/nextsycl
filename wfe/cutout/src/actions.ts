/** What the buttons do: build the request from the form, send it, keep the result. */
import { api } from "./api.js";
import { render, saveForm, state } from "./state.js";
import type { Backdrop, HistoryItem, Result, View } from "./types.js";
import { readSource } from "./util.js";

/** The first time the model is known: nothing to adopt (a remover has no size, steps or seed); kept for the page's boot. */
export function adoptDefaults(): void {
  /* the form is two switches */
}

/** A picture the user gave */
export async function takeFile(blob: Blob, name: string): Promise<void> {
  try {
    const s = await readSource(blob, name);
    if (s.kind !== "image") throw new Error("a picture, not a clip: PNG, JPEG or WebP");
    state.source = s;
    state.error = null;
    state.status = `${s.name} (${s.w}×${s.h})`;
  } catch (e) {
    state.error = e instanceof Error ? e.message : String(e);
  }
  render();
}

export function setHard(on: boolean): void {
  state.form.hard = on;
  saveForm();
  render();
}

export function setBackdrop(b: Backdrop): void {
  state.form.backdrop = b;
  saveForm();
  render();
}

export function setView(v: View): void {
  state.form.view = v;
  saveForm();
  render();
}

/** The request: only what a remover takes - the picture, the mask, rembg's hard-mask post processing. */
export function body(): Record<string, unknown> {
  const b: Record<string, unknown> = { model: state.info?.model, image: state.source?.url, mask: true, response_format: state.info?.saves === false ? "b64_json" : "url" };
  if (state.form.hard) b.post_process_mask = true;
  return b;
}

/** A cutout's mask file: its PNG's `-mask` twin (the server writes both under one name) */
export const maskOf = (url: string): string => url.replace(/\.png$/, "-mask.png");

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
    const j = await api.removeBackground(body());
    const d = j.data[0];
    if (!d) throw new Error("the server made nothing");
    const png = (b64: string | undefined): string => (b64 ? `data:image/png;base64,${b64}` : "");
    const res: Result = {
      url: d.url ?? png(d.b64_json), maskUrl: d.mask_url ?? png(d.mask_b64_json), before: src, width: d.width, height: d.height,
      hard: state.form.hard, seconds: j.nextsycl.seconds, created: j.created,
    };
    state.result = res;
    state.status = `done in ${res.seconds.toFixed(2)} s`;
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
