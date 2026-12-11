/** What the buttons do. */
import { api } from "./api.js";
import { isPdf, pdfPages } from "./pdf.js";
import { promptText, render, state } from "./state.js";
import type { Page, Reading } from "./types.js";

/** Pictures added as pages (PNG, JPEG, WebP), in the order given */
export async function addFiles(files: FileList | File[]): Promise<void> {
  const max = state.info?.max_pages ?? 24;
  for (const f of Array.from(files as ArrayLike<File>)) {
    if (isPdf(f)) {
      // a PDF: its pages rendered here, as many as fit
      const room = max - state.pages.length;
      if (room <= 0) {
        state.error = `at most ${max} pages a reading`;
        break;
      }
      try {
        state.note = `opening ${f.name}…`;
        render();
        const { pages, total } = await pdfPages(f, room, (done, of) => {
          state.note = `rendering ${f.name}: page ${done} of ${of}`;
          render();
        });
        state.pages.push(...pages);
        if (total > pages.length) state.error = `${f.name}: ${total} pages - the first ${pages.length} taken (at most ${max} a reading)`;
      } catch (e) {
        state.error = `${f.name}: not read as a PDF (${String(e instanceof Error ? e.message : e)})`;
      }
      state.note = null;
      render();
      continue;
    }
    if (/heic|heif/i.test(f.type) || /\.(heic|heif)$/i.test(f.name)) {
      state.error = `${f.name}: HEIC is not read - share it as JPEG (or set the camera to "Most Compatible")`;
      continue;
    }
    if (!f.type.startsWith("image/")) {
      state.error = `${f.name}: a picture is needed (PNG, JPEG, WebP) - export a PDF's pages as pictures`;
      continue;
    }
    if (state.pages.length >= max) {
      state.error = `at most ${max} pages a reading`;
      break;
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
    state.pages.push({ name: f.name, url, width: size[0], height: size[1] });
  }
  render();
}

export function removePage(i: number): void {
  state.pages.splice(i, 1);
  render();
}

export function movePage(i: number, d: number): void {
  const j = i + d;
  if (j < 0 || j >= state.pages.length) return;
  const p = state.pages.splice(i, 1)[0] as Page;
  state.pages.splice(j, 0, p);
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

/** The request for these pages: the element's instruction, the columns, the repetition guard (35 tokens, when on), how long to write,
 *  the temperature and its seed - PaddleOCR-VL reads whole pictures at their own size, so no tiles, and it marks no figures to read inside */
export function body(images: string[]): Record<string, unknown> {
  const f = state.form;
  return {
    images,
    prompt: promptText(),
    columns: f.columns !== false,
    max_tokens: f.maxTokens,
    temperature: f.temperature,
    seed: f.seed,
    ...(f.guard ? { ngram: 35 } : {}),
  };
}

export async function read(): Promise<void> {
  if (!state.pages.length || state.busy) return;
  state.busy = true;
  state.started = Date.now();
  state.error = null;
  state.result = null;
  state.crop = null;
  state.boxPage = 0;
  state.partial = "";
  state.pageAt = 0;
  state.resultPages = [...state.pages];
  // spotting is looked at on the page; every other element as what it is
  state.view = state.form.element === "spotting" ? "boxes" : "doc";
  render();
  try {
    if (state.pages.length > 1) {
      // a request a page, the readings joined with the model's <PAGE> marks
      const all: Reading = { text: "", prompt: promptText(), pages: state.pages.length, tokens: 0, prompt_tokens: 0, seconds: 0 };
      for (const [i, p] of state.pages.entries()) {
        state.pageAt = i + 1;
        render();
        const r = await api.ocr(body([p.url]));
        all.text += `<PAGE>${r.text}\n`;
        all.tokens += r.tokens;
        all.prompt_tokens = (all.prompt_tokens ?? 0) + (r.prompt_tokens ?? 0);
        all.seconds += r.seconds;
        all.wh = (all.wh ?? 0) + (r.wh ?? 0);
        state.partial = all.text;
      }
      all.tok_s = all.tokens / Math.max(all.seconds, 1e-9);
      state.result = all;
    } else {
      state.result = await api.ocr(body(state.pages.map((p) => p.url)));
    }
  } catch (e) {
    state.error = String(e instanceof Error ? e.message : e);
  }
  state.busy = false;
  state.started = null;
  state.pageAt = 0;
  render();
  void refreshHistory();
}

/** Cut a page to the rectangle drawn on it (fractions of the page) - the element to read; the page keeps its original for undo */
export async function applyCrop(): Promise<void> {
  const c = state.crop;
  const p = c ? state.pages[c.page] : undefined;
  if (!c || !p) return;
  const [x0, x1] = [Math.min(c.x0, c.x1), Math.max(c.x0, c.x1)];
  const [y0, y1] = [Math.min(c.y0, c.y1), Math.max(c.y0, c.y1)];
  if (x1 - x0 < 0.01 || y1 - y0 < 0.01) {
    state.crop = null;
    render();
    return;
  }
  const im = await new Promise<HTMLImageElement>((ok, no) => {
    const i = new Image();
    i.onload = () => ok(i);
    i.onerror = () => no(new Error("the page did not load"));
    i.src = p.url;
  });
  const [sx, sy, sw, sh] = [Math.round(x0 * im.naturalWidth), Math.round(y0 * im.naturalHeight), Math.max(1, Math.round((x1 - x0) * im.naturalWidth)), Math.max(1, Math.round((y1 - y0) * im.naturalHeight))];
  const canvas = document.createElement("canvas");
  canvas.width = sw;
  canvas.height = sh;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, sw, sh);
  ctx.drawImage(im, sx, sy, sw, sh, 0, 0, sw, sh);
  state.pages[c.page] = { name: `${p.name} (crop)`, url: canvas.toDataURL("image/png"), width: sw, height: sh, original: p.original ?? p.url };
  state.crop = null;
  render();
}

/** The page as it was before its crop */
export function undoCrop(i: number): void {
  const p = state.pages[i];
  if (!p?.original) return;
  const im = new Image();
  im.onload = () => {
    state.pages[i] = { name: p.name.replace(/ \(crop\)$/, ""), url: p.original ?? p.url, width: im.naturalWidth, height: im.naturalHeight };
    render();
  };
  im.src = p.original;
}

/** The rectangle follows the pointer over the page (fractions, kept inside it) */
export function dragCrop(e: PointerEvent, phase: "down" | "move" | "up", page: number): void {
  const el = e.currentTarget as HTMLElement;
  const r = el.getBoundingClientRect();
  const at = (v: number, lo: number, size: number) => Math.max(0, Math.min(1, (v - lo) / Math.max(size, 1)));
  const [x, y] = [at(e.clientX, r.left, r.width), at(e.clientY, r.top, r.height)];
  if (phase === "down") {
    e.preventDefault();
    try { el.setPointerCapture(e.pointerId); } catch { /* an old browser */ }
    state.crop = { page, x0: x, y0: y, x1: x, y1: y, drawing: true };
  } else if (state.crop?.drawing) {
    state.crop.x1 = x;
    state.crop.y1 = y;
    if (phase === "up") state.crop.drawing = false;
  }
  render();
}

export function show(r: (typeof state.history)[number]): void {
  state.result = r;
  state.resultPages = [];
  state.view = "doc";
  render();
}

export function download(text: string, name: string): void {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
