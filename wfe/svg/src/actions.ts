/** What the buttons do. */
import { api } from "./api.js";
import { render, saveForm, state } from "./state.js";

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

export function setForm(k: "temperature" | "maxTokens" | "seed", v: number): void {
  if (Number.isFinite(v)) state.form[k] = v;
  saveForm();
  render();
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
    const j = await api.svg({ image: p.url, temperature: state.form.temperature, max_tokens: state.form.maxTokens, seed: state.form.seed });
    const d = j.data[0];
    if (d) {
      state.drawn.unshift({
        svg: d.svg, closed: d.closed, truncated: d.truncated, repaired: d.repaired, valid: d.valid, parse_error: d.parse_error ?? null, tokens: d.tokens,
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
