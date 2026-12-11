/** What the buttons do: build the request from the form, send it, keep the results. */
import { api } from "./api.js";
import { render, saveForm, state } from "./state.js";
import type { Given, HistoryItem, Picture } from "./types.js";

/** The first time the model is known: the empty size takes the model's default. */
export function adoptDefaults(): void {
  const d = state.info?.defaults;
  if (!d || adopted) return;
  adopted = true;
  if (!localStorageHas()) {
    state.form.width = d.width;
    state.form.height = d.height;
  }
}
let adopted = false;
function localStorageHas(): boolean {
  try { return localStorage.getItem("nsideo.form") !== null; } catch { return false; }
}

/** The grid a picture's sides are multiples of (the model's) */
const grid = (): number => state.info?.grid ?? 16;

/** A side to the grid, within the card's 256 .. 4096 */
export const snapSide = (x: number): number => Math.min(4096, Math.max(256, Math.round(x / grid()) * grid()));

/** A size from a pixel budget at a ratio, each side to the grid (the card's cap: 4,194,304 pixels is in its presets) */
export function setSize(pixels: number, ratio: number): void {
  const side = (e: number): number => Math.min(4096, Math.max(256, Math.floor(e / grid() + 0.5) * grid()));
  state.form.width = side(Math.sqrt(pixels * ratio));
  state.form.height = side(Math.sqrt(pixels / ratio));
  saveForm();
  render();
}

export function randomSeed(): void {
  state.form.seed = Math.floor(Math.random() * 1_000_000);
  saveForm();
  render();
}

/** A picture's prompt and seed again (the prompt the request had, not the caption) */
export function reuse(p: Picture): void {
  state.form.prompt = p.prompt;
  state.form.seed = p.seed;
  saveForm();
  render();
}

/** The caption the model read, as the prompt: the magic prompt goes off, so the caption can be edited by hand and run as it is. */
export function useCaption(p: Picture): void {
  if (!p.caption) return;
  state.form.prompt = p.caption;
  state.form.magic = false;
  state.used = p.url;
  saveForm();
  render();
}

/** The caption on the clipboard */
export async function copyCaption(p: Picture): Promise<void> {
  if (!p.caption) return;
  try {
    await navigator.clipboard.writeText(p.caption);
    state.status = "caption copied";
  } catch {
    state.status = "the browser refused the clipboard";
  }
  render();
}

/** The JSON caption, indented; text that is not JSON as it is */
export function pretty(caption: string): string {
  try {
    return JSON.stringify(JSON.parse(caption), null, 2);
  } catch {
    return caption;
  }
}

/** A file (or blob) as an edit's reference picture: read as a data: URL, its size from the decoded image. */
export async function addPicture(blob: Blob, name: string): Promise<void> {
  const max = Math.min(state.info?.max_pictures ?? 4, 4);
  if (state.pictures.length >= max) {
    state.error = `at most ${max} pictures`;
    render();
    return;
  }
  state.pictures.push(await given(blob, name));
  render();
}

async function given(blob: Blob, name: string): Promise<Given> {
  const url = await new Promise<string>((ok, fail) => {
    const r = new FileReader();
    r.onload = () => ok(String(r.result));
    r.onerror = () => fail(r.error);
    r.readAsDataURL(blob);
  });
  const size = await new Promise<[number, number]>((ok) => {
    const im = new Image();
    im.onload = () => ok([im.naturalWidth, im.naturalHeight]);
    im.onerror = () => ok([0, 0]);
    im.src = url;
  });
  return { url, name, w: size[0], h: size[1] };
}

/** A picture made here, as an edit's reference picture. */
export async function editPicture(p: Picture): Promise<void> {
  const b = await (await fetch(p.url)).blob();
  await addPicture(b, p.url.split("/").pop() ?? "picture.png");
}

export function movePicture(i: number, by: number): void {
  const j = i + by;
  if (j < 0 || j >= state.pictures.length) return;
  const [p] = state.pictures.splice(i, 1);
  if (p) state.pictures.splice(j, 0, p);
  render();
}

export function removePicture(i: number): void {
  state.pictures.splice(i, 1);
  render();
}

/** A history item as a picture: the caption is what the model read (modified_prompt), when the magic prompt ran */
const fromHistory = (h: HistoryItem): Picture => ({
  url: h.url, prompt: h.prompt, caption: h.modified_prompt ?? h.revised_prompt ?? null, seed: h.seed, steps: h.steps,
  width: h.width, height: h.height, seconds: h.seconds, wh: h.wh, pictures: h.pictures, created: h.created,
});

export async function refreshHistory(): Promise<void> {
  try {
    state.history = (await api.history()).map(fromHistory);
  } catch {
    /* transient */
  } finally {
    state.historyLoaded = true;
    render();
  }
}

/** Whether the request is an edit (reference pictures are attached): the magic prompt is text to image only */
export const editing = (): boolean => state.pictures.length > 0;

/** The request: only what Ideogram takes. The magic prompt is the API's `magic_prompt`, never sent on an edit. */
export function body(): Record<string, unknown> {
  const f = state.form;
  const b: Record<string, unknown> = { model: state.info?.model, prompt: f.prompt.trim(), n: f.n, response_format: "url" };
  if (editing()) {
    b.images = state.pictures.map((p) => p.url);
  } else {
    b.size = `${f.width}x${f.height}`;
    b.magic_prompt = f.magic;
  }
  if (f.steps) b.steps = f.steps;
  if (f.seed !== null) b.seed = f.seed;
  return b;
}

export async function generate(): Promise<void> {
  if (state.busy || !state.info || state.info.loading || !state.form.prompt.trim()) return;
  saveForm();
  state.busy = true;
  state.started = performance.now();
  state.error = null;
  state.used = null;
  state.status = "starting";
  render();
  try {
    const asked = state.form.prompt.trim();
    const j = await api.generate(body(), editing());
    const f = state.form;
    state.results = j.data.filter((d) => d.url).map((d) => ({
      // the magic prompt ran: the picture keeps the request's prompt, and the caption the model read is its own field
      url: d.url as string, prompt: asked, caption: d.magic_prompt ? d.modified_prompt ?? d.revised_prompt : null, seed: d.seed, steps: j.nextsycl.steps,
      width: d.width ?? f.width, height: d.height ?? f.height, seconds: j.nextsycl.seconds, wh: j.nextsycl.wh, pictures: editing() ? state.pictures.length : undefined, created: j.created,
    }));
    const wh = j.nextsycl.wh != null ? ` · ${j.nextsycl.wh.toFixed(2)} Wh` : "";
    state.status = `done in ${j.nextsycl.seconds.toFixed(1)} s${wh}`;
    await refreshHistory();
  } catch (e) {
    state.error = e instanceof Error ? e.message : String(e);
    state.status = "failed";
  }
  state.busy = false;
  state.started = null;
  render();
}
