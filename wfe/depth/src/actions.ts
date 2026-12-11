/** What the buttons do: build the request from the form, send it, keep the result, colour it. */
import { api } from "./api.js";
import { lut, paint } from "./colormap.js";
import type { MapName } from "./colormap.js";
import { render, saveForm, state } from "./state.js";
import type { HistoryItem, View } from "./types.js";
import { readSource } from "./util.js";

/** The first time the model is known: nothing to adopt (a depth model has no size, steps or seed); kept for the page's boot. */
export function adoptDefaults(): void {
  /* the form is a colour map and a view */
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

/** The request: the picture and how to get it back. A depth model takes nothing else. */
export function body(): Record<string, unknown> {
  return { model: state.info?.model, image: state.source?.url, response_format: state.info?.saves === false ? "b64_json" : "url" };
}

/** What the colour of the map depends on: the grey map's link, the colour map, its direction */
export const colorKey = (): string => `${state.result?.url ?? ""}|${state.form.map}|${state.form.invert}`;

/** Whether the map is shown as the grey PNG the server made (grey, near bright) */
export const plain = (): boolean => state.form.map === "gray" && !state.form.invert;

/** The picture to show and save for the chosen colour map: the grey PNG itself when it is plain, else the coloured copy once made */
export function shown(): string | null {
  if (!state.result) return null;
  if (plain()) return state.result.url;
  return state.colored?.key === colorKey() ? state.colored.url : null;
}

/** Make the colour copy of the map: the grey PNG through the colour map on a canvas (nothing is sent anywhere) */
export async function recolor(): Promise<void> {
  const r = state.result;
  if (!r || plain()) return;
  const key = colorKey();
  if (state.colored?.key === key) return;
  const img = new Image();
  await new Promise<void>((ok, fail) => {
    img.onload = () => ok();
    img.onerror = () => fail(new Error("the depth map did not load"));
    img.src = r.url;
  });
  const c = document.createElement("canvas");
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const g = c.getContext("2d");
  if (!g) return;
  g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height);
  paint(d.data, lut(state.form.map, state.form.invert));
  g.putImageData(d, 0, 0);
  if (colorKey() === key) {
    state.colored = { key, url: c.toDataURL("image/png") };
    render();
  }
}

export function setMap(m: MapName): void {
  state.form.map = m;
  saveForm();
  render();
  void recolor();
}

export function setInvert(on: boolean): void {
  state.form.invert = on;
  saveForm();
  render();
  void recolor();
}

export function setView(v: View): void {
  state.form.view = v;
  saveForm();
  render();
}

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

/** Open a history item: its map (without the picture it came from, so no slider) */
export function openItem(h: HistoryItem): void {
  state.result = { url: h.url, before: null, width: h.width, height: h.height, range: null, seconds: h.seconds, created: h.created };
  if (state.form.view === "compare") state.form.view = "depth";
  render();
  void recolor();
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
    const j = await api.depth(body());
    const d = j.data[0];
    if (!d) throw new Error("the server made nothing");
    state.result = {
      url: d.url ?? (d.b64_json ? `data:image/png;base64,${d.b64_json}` : ""), before: src, width: d.width, height: d.height, range: d.range,
      seconds: j.nextsycl.seconds, created: j.created,
    };
    state.status = `done in ${j.nextsycl.seconds.toFixed(2)} s`;
    await refreshHistory();
    void recolor();
  } catch (e) {
    state.error = e instanceof Error ? e.message : String(e);
    state.status = "failed";
  }
  state.busy = false;
  state.started = null;
  render();
}
