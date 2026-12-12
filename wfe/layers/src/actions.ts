/** What the buttons do. */
import { api, b64Bytes, fileUrl } from "./api.js";
import type { RawLayer } from "./api.js";
import { composite, fits, flip } from "./layerkit/composite.js";
import { blobToDataUrl, decodeRaster, fetchBlob, rasterToPng, saveBlob } from "./layerkit/decode.js";
import { zipStore } from "./layerkit/zip.js";
import { writePsd } from "./layerkit/psd.js";
import { level, render, saveForm, state } from "./state.js";
import type { Layer, Level, Picture, Result } from "./types.js";
import { clamp, slug, stem } from "./util.js";
import { errorText, groupRuns, splitAnswer } from "./history.js";
import type { HistoryRun } from "./history.js";

/** A picture given (PNG, JPEG, WebP; a file chosen, dropped or pasted): the root of a new trail */
export async function setPicture(files: FileList | File[]): Promise<void> {
  const f = Array.from(files as ArrayLike<File>).find((x) => x.type.startsWith("image/"));
  if (!f) {
    state.error = "a picture is needed (PNG, JPEG, WebP)";
    render();
    return;
  }
  try {
    const p = await pictureOf(f, f.name || "pasted");
    state.trail.reset({ title: "picture", input: p, result: null });
    state.selected = null;
    state.error = null;
  } catch (e) {
    state.error = errorText(e);
  }
  render();
}

async function pictureOf(b: Blob, name: string): Promise<Picture> {
  const url = await blobToDataUrl(b);
  const size = await new Promise<[number, number]>((ok) => {
    const im = new Image();
    im.onload = () => ok([im.naturalWidth, im.naturalHeight]);
    im.onerror = () => ok([0, 0]);
    im.src = url;
  });
  if (!size[0]) throw new Error("that file does not decode as a picture");
  return { name, url, width: size[0], height: size[1] };
}

export function setForm<K extends keyof typeof state.form>(k: K, v: (typeof state.form)[K]): void {
  state.form[k] = v;
  saveForm();
  render();
}

export const setNumber = (k: "layers" | "steps" | "cfg" | "seed", v: number, lo: number, hi: number, whole: boolean): void => {
  if (Number.isFinite(v)) setForm(k, clamp(whole ? Math.floor(v) : v, lo, hi));
};

export function randomSeed(): void {
  setForm("seed", Math.floor(Math.random() * 2 ** 31));
}

export function flipOrder(): void {
  state.order = flip(state.order);
  saveForm();
  render();
}

/** An answered picture as a blob */
async function bytesOf(l: RawLayer): Promise<Blob> {
  if (l.b64_json) return new Blob([b64Bytes(l.b64_json)], { type: "image/png" });
  if (l.url) return fetchBlob(fileUrl(l.url));
  throw new Error("the server answered a layer with neither a link nor the picture");
}

async function layerOf(l: RawLayer, label: string, at: number): Promise<Layer> {
  const blob = await bytesOf(l);
  const raster = await decodeRaster(blob);
  return { id: `${at}`, index: at, label, url: URL.createObjectURL(blob), blob, raster, width: raster.width, height: raster.height, visible: true };
}

/** Takes the level shown apart: the picture goes, the layers come back and are decoded here for the live recomposite */
export async function run(): Promise<void> {
  const lv = level();
  if (!lv || state.busy) return;
  const f = state.form;
  state.busy = true;
  state.error = null;
  state.started = Date.now();
  state.progress = null;
  render();
  try {
    const t0 = performance.now();
    const a = await api.layers({
      image: lv.input.url, prompt: f.prompt.trim() || undefined, negative_prompt: f.negative.trim() || undefined, layers: f.layers, steps: f.steps, cfg: f.cfg,
      resolution: f.resolution, seed: f.seed, cfg_normalize: f.cfgNormalize, use_en_prompt: f.useEn,
    });
    // data[0] is the model's read-back of the picture when the answer has one more than the layers asked for; the rest are
    // the layers, the bottom one first
    const sp = splitAnswer(a, f.layers);
    const layers = await Promise.all(sp.layers.map((l, i) => stage(`layer ${i + 1}`, () => layerOf(l, `layer ${i + 1}`, i + 1))));
    const readback = sp.readback ? await stage("the read-back", () => layerOf(sp.readback as RawLayer, "read-back", 0)) : null;
    const first = layers[0];
    const res: Result = {
      layers, readback, caption: a.caption ?? "", captioned: !!a.captioned, width: a.width ?? first?.width ?? 0, height: a.height ?? first?.height ?? 0,
      seed: a.seed ?? f.seed, steps: a.steps ?? f.steps, seconds: a.nextsycl?.seconds ?? 0, wh: a.nextsycl?.wh ?? null, took: (performance.now() - t0) / 1000,
    };
    lv.result = res;
    state.selected = null;
  } catch (e) {
    state.error = errorText(e);
  }
  state.busy = false;
  render();
  void loadHistory(); // the run is on the server whatever the page made of its answer
}

/** A step of taking the answer in, named in its error: the server finished, so which step failed here is what the user needs */
async function stage<T>(what: string, fn: () => Promise<T>): Promise<T> {
  try {
    return await fn();
  } catch (e) {
    throw new Error(`the server answered, but this page could not take in ${what}: ${errorText(e)}`);
  }
}

/** The server's history of this model's decompositions, grouped by run */
export async function loadHistory(): Promise<void> {
  try {
    const h = await api.history();
    state.history = groupRuns(h.data, state.info?.model);
    state.historyError = null;
  } catch (e) {
    state.historyError = errorText(e);
  }
  render();
}

/** A past run opened in the viewer: its layers fetched from the server and decoded here */
export async function openRun(run: HistoryRun): Promise<void> {
  state.viewer = { run, layers: null, at: 0, error: null };
  render();
  try {
    const layers = await Promise.all(run.layers.map((l, i) => layerOf({ index: l.index, url: l.url } as RawLayer, `layer ${i + 1}`, i + 1)));
    if (state.viewer?.run !== run) return;
    state.viewer.layers = layers;
  } catch (e) {
    if (state.viewer?.run === run) state.viewer.error = errorText(e);
  }
  render();
}

export function closeViewer(): void {
  state.viewer = null;
  render();
}

export function viewerStep(d: number): void {
  const v = state.viewer;
  if (!v?.layers?.length) return;
  v.at = (v.at + d + v.layers.length) % v.layers.length;
  render();
}

export function viewerToggle(i: number): void {
  const l = state.viewer?.layers?.[i];
  if (l) l.visible = !l.visible;
  render();
}

const viewerBase = (r: HistoryRun): string => slug(r.id.split("-").slice(-4).join("-"));

export function downloadViewerLayer(i: number): void {
  const v = state.viewer;
  const l = v?.layers?.[i];
  if (v && l) saveBlob(l.blob, `${viewerBase(v.run)}-layer-${num(l.index)}.png`);
}

export async function downloadViewerAll(): Promise<void> {
  const v = state.viewer;
  if (!v?.layers) return;
  const enc = new TextEncoder();
  const files = await Promise.all(v.layers.map(async (l) => ({ name: `${viewerBase(v.run)}-layer-${num(l.index)}.png`, data: new Uint8Array(await l.blob.arrayBuffer()) })));
  files.push({ name: "caption.txt", data: enc.encode(`${v.run.caption}\n`) });
  saveBlob(new Blob([zipStore(files)], { type: "application/zip" }), `${viewerBase(v.run)}-layers.zip`);
}

/** Layers as one Photoshop document, each in its place (bottom first however the page lists them), hidden ones hidden */
function psdOf(layers: readonly Layer[], width: number, height: number): Blob {
  const usable = layers.filter((l) => fits(l.raster, width, height));
  if (!usable.length) throw new Error("no layer of the picture's size to put in a PSD");
  const bottomFirst = state.order === "bottom-first" ? usable : [...usable].reverse();
  const merged = composite(usable, width, height, state.order);
  const bytes = writePsd(width, height, bottomFirst.map((l) => ({ name: l.label, raster: l.raster, visible: l.visible })), merged);
  return new Blob([bytes], { type: "image/vnd.adobe.photoshop" });
}

export function downloadViewerPsd(): void {
  const v = state.viewer;
  const first = v?.layers?.[0];
  if (!v?.layers || !first) return;
  try {
    saveBlob(psdOf(v.layers, first.width || v.run.width, first.height || v.run.height), `${viewerBase(v.run)}-layers.psd`);
  } catch (e) {
    v.error = errorText(e);
    render();
  }
}

/** The run in the viewer loaded into the editor as if just run: a new level whose input is the composite of its layers */
export async function openInEditor(): Promise<void> {
  const v = state.viewer;
  if (!v?.layers || state.busy) return;
  try {
    const first = v.layers[0];
    const w = first?.width || v.run.width, h = first?.height || v.run.height;
    const png = await rasterToPng(composite(v.layers, w, h, state.order));
    const p = await pictureOf(png, `${slug(v.run.caption.slice(0, 30))}.png`);
    const layers = v.layers.map((l) => ({ ...l, visible: true }));
    const res: Result = { layers, readback: null, caption: v.run.caption, captioned: true, width: w, height: h, seed: v.run.seed, steps: v.run.steps, seconds: v.run.seconds, wh: null, took: 0 };
    state.trail.reset({ title: "from history", input: p, result: res });
    state.selected = null;
    state.error = null;
    state.viewer = null;
  } catch (e) {
    state.error = errorText(e);
  }
  render();
}

export async function stop(): Promise<void> {
  try {
    await api.cancel();
  } catch {
    /* the answer says it */
  }
}

export function toggle(id: string): void {
  const r = level()?.result;
  const l = r?.layers.find((x) => x.id === id);
  if (l) l.visible = !l.visible;
  render();
}

export function showAll(on: boolean): void {
  for (const l of level()?.result?.layers ?? []) l.visible = on;
  render();
}

export function select(id: string | null): void {
  state.selected = state.selected === id ? null : id;
  render();
}

export function goTo(i: number): void {
  if (state.busy) return;
  if (state.trail.goTo(i)) state.selected = null;
  render();
}

/** The layer sent back in as the input of a new level (same settings), and that level run */
export async function decomposeAgain(l: Layer): Promise<void> {
  if (state.busy) return;
  try {
    const p = await pictureOf(l.blob, `${l.label}.png`);
    const parent = level();
    const t: Level = { title: parent ? `${parent.title} > ${l.label}` : l.label, input: p, result: null };
    state.trail.push(t);
    state.selected = null;
    state.form.prompt = ""; // a caption is about the picture it was written for
  } catch (e) {
    state.error = errorText(e);
    render();
    return;
  }
  render();
  await run();
}

const num = (i: number): string => String(i).padStart(2, "0");

const baseName = (): string => slug(stem(level()?.input.name ?? "picture"));

export const layerFile = (l: Layer): string => `${baseName()}-layer-${num(l.index)}.png`;

export function downloadLayer(l: Layer): void {
  saveBlob(l.blob, layerFile(l));
}

/** The visible layers as one PNG */
export async function downloadComposite(): Promise<void> {
  const r = level()?.result;
  if (!r) return;
  const out = composite(r.layers, r.width, r.height, state.order);
  saveBlob(await rasterToPng(out), `${baseName()}-composite.png`);
}

/** Every layer in one PSD, in place, built here */
export function downloadPsd(): void {
  const r = level()?.result;
  if (!r) return;
  try {
    saveBlob(psdOf(r.layers, r.width, r.height), `${baseName()}-layers.psd`);
  } catch (e) {
    state.error = errorText(e);
    render();
  }
}

/** Every layer (and the caption) in one zip, built here */
export async function downloadAll(): Promise<void> {
  const r = level()?.result;
  if (!r) return;
  const enc = new TextEncoder();
  const files = await Promise.all(r.layers.map(async (l) => ({ name: layerFile(l), data: new Uint8Array(await l.blob.arrayBuffer()) })));
  files.push({ name: "caption.txt", data: enc.encode(`${r.caption}\n`) });
  saveBlob(new Blob([zipStore(files)], { type: "application/zip" }), `${baseName()}-layers.zip`);
}
