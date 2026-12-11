/** What the buttons do. */
import { api } from "./api.js";
import { svgUrl } from "./close.js";
import { render, saveForm, state } from "./state.js";
import type { Form } from "./types.js";

/** A picture given (PNG, JPEG, WebP): the one the next drawing is made from */
export async function setPicture(files: FileList | File[]): Promise<void> {
  const f = Array.from(files as ArrayLike<File>).find((x) => x.type.startsWith("image/"));
  if (!f) {
    state.error = "a picture is needed (PNG, JPEG, WebP)";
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

export function setForm(k: keyof Form, v: number | boolean): void {
  if (typeof v === "boolean" || Number.isFinite(v)) (state.form as unknown as Record<string, number | boolean>)[k] = v;
  saveForm();
  render();
}

/** The model's own settings (2 beams sampled, top_p 0.9) or greedy (one beam, the most likely token: the same SVG every time) */
export function preset(p: "own" | "greedy"): void {
  Object.assign(state.form, p === "own" ? { sample: true, beams: 2, topP: 0.9, temperature: 1, repetitionPenalty: 1 } : { sample: false, beams: 1 });
  saveForm();
  render();
}

/** The request: StarVector's settings - beams, sampling (top_p, temperature), repetition penalty, the length cap (left out: derived from
 *  the picture), the seed; it has no max_tokens (the length counts the picture and the prompt) */
export function body(image: string): Record<string, unknown> {
  const f = state.form;
  return {
    image,
    sample: f.sample,
    beams: f.beams,
    ...(f.sample ? { top_p: f.topP, temperature: f.temperature } : {}),
    repetition_penalty: f.repetitionPenalty,
    ...(f.maxLength > 0 ? { max_length: f.maxLength } : {}),
    seed: f.seed,
  };
}

/** Draw the picture as SVG: the server writes it (the SVG so far comes in the progress, drawn live) */
export async function draw(): Promise<void> {
  const p = state.picture;
  if (!p || state.busy) return;
  state.busy = true;
  state.error = null;
  state.started = Date.now();
  render();
  try {
    const j = await api.svg(body(p.url));
    const d = j.data[0];
    if (d) {
      state.drawn.unshift({
        svg: d.svg, closed: d.closed, truncated: d.truncated, repaired: d.repaired, valid: d.valid, parse_error: d.parse_error ?? null, tokens: d.tokens, max_length: d.max_length,
        prompt_tokens: j.nextsycl.prompt_tokens, prompt_seconds: j.nextsycl.prompt_seconds, seconds: j.nextsycl.seconds, tok_s: j.nextsycl.tok_s,
        pp_tok_s: j.nextsycl.pp_tok_s, wh: j.nextsycl.wh ?? null, picture: p.url, width: p.width, height: p.height,
      });
      state.shown = 0;
    }
  } catch (e) {
    state.error = String(e instanceof Error ? e.message : e);
  }
  state.busy = false;
  render();
}

export async function stop(): Promise<void> {
  try {
    await api.cancel();
  } catch {
    /* the answer says it */
  }
}

/** The SVG shown, saved as a file */
export function download(svg: string, name: string): void {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

/** The SVG drawn here and saved as a PNG (white behind it; its longer side at least 1024) */
export async function savePng(svg: string, name: string): Promise<void> {
  const im = new Image();
  await new Promise<void>((ok) => {
    im.onload = () => ok();
    im.onerror = () => ok();
    im.src = svgUrl(svg);
  });
  let [w, h] = [im.naturalWidth || 1024, im.naturalHeight || 1024];
  const k = Math.max(1, 1024 / Math.max(w, h));
  [w, h] = [Math.round(w * k), Math.round(h * k)];
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(im, 0, 0, w, h);
  canvas.toBlob((b) => {
    if (!b) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(b);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }, "image/png");
}
