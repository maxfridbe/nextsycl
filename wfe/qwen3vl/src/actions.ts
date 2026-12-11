/** What the buttons do. */
import { api } from "./api.js";
import { render, saveForm, state } from "./state.js";
import type { Reading } from "./types.js";

/** A picture given (PNG, JPEG, WebP): the one the next questions are about */
export async function setPicture(files: FileList | File[]): Promise<void> {
  const f = Array.from(files as ArrayLike<File>).find((x) => x.type.startsWith("image/"));
  if (!f) {
    state.error = /heic|heif/i.test(Array.from(files as ArrayLike<File>)[0]?.type ?? "")
      ? "HEIC is not read - share it as JPEG (or set the camera to \"Most Compatible\")"
      : "a picture is needed (PNG, JPEG, WebP): the describer looks at one picture at a time";
    render();
    return;
  }
  const url = await new Promise<string>((ok, no) => {
    const r = new FileReader();
    r.onload = () => ok(String(r.result));
    r.onerror = () => no(r.error);
    r.readAsDataURL(f);
  });
  const size = await new Promise<[number, number]>((ok) => {
    const im = new Image();
    im.onload = () => ok([im.naturalWidth, im.naturalHeight]);
    im.onerror = () => ok([0, 0]);
    im.src = url;
  });
  state.picture = { name: f.name, url, width: size[0], height: size[1] };
  state.error = null;
  render();
}

export function setForm<K extends keyof typeof state.form>(k: K, v: (typeof state.form)[K]): void {
  state.form[k] = v;
  saveForm();
  render();
}

export async function refreshHistory(): Promise<void> {
  try {
    state.history = await api.history();
  } catch {
    /* transient */
  }
  state.historyLoaded = true;
  render();
}

/** The request: one picture, the question (empty: the describer's own), an optional system turn, how long to write, the temperature and
 *  its seed - the describer reads no pages, tiles or PDFs */
export function body(picture: string): Record<string, unknown> {
  const f = state.form;
  const system = f.system.trim();
  return {
    images: [picture],
    prompt: f.question.trim(),
    ...(system ? { system } : {}),
    max_tokens: f.maxTokens,
    temperature: f.temperature,
    seed: f.seed,
  };
}

/** Ask: the answer streams in the progress (the text so far), then joins the thread with the picture it was about */
export async function ask(): Promise<void> {
  const p = state.picture;
  if (!p || state.busy) return;
  state.busy = true;
  state.started = Date.now();
  state.error = null;
  state.shown = null;
  render();
  try {
    const r = await api.ocr(body(p.url));
    state.thread.push({ ...r, question: state.form.question.trim() || r.prompt || "", system: state.form.system.trim(), picture: p.url });
  } catch (e) {
    state.error = String(e instanceof Error ? e.message : e);
  }
  state.busy = false;
  state.started = null;
  render();
  void refreshHistory();
}

export function show(r: Reading): void {
  state.shown = r;
  render();
}
