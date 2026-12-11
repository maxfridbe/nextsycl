/** The pages (dropped, chosen, photographed or pasted; ordered, removed, cut to an element) and what to read them as: one of the model's
 *  six elements (its instruction is fixed), the column split, the repetition guard, the longest reading, temperature and seed. */
import { jsx } from "../jsx.js";
import { addFiles, applyCrop, dragCrop, movePage, read, removePage, undoCrop } from "../actions.js";
import { elements, HINTS, render, saveForm, state } from "../state.js";
import type { Form } from "../types.js";
import { clamp } from "../util.js";

function set<K extends keyof Form>(k: K, v: Form[K]): void {
  state.form[k] = v;
  saveForm();
  render();
}

/** A file input inside a label: a tap on the label opens the phone's picker (or camera) natively - no scripted
 *  click, which mobile browsers may refuse. The input itself is kept out of sight, not out of the page. */
function Picker(props: { camera?: boolean }) {
  return (
    <input
      class="pick"
      attrs={{ type: "file", accept: props.camera ? "image/png,image/jpeg,image/webp" : "image/png,image/jpeg,image/webp,application/pdf,.pdf", multiple: !props.camera, ...(props.camera ? { capture: "environment" } : {}) }}
      on={{
        change: (e: Event) => {
          const t = e.target as HTMLInputElement;
          if (t.files) void addFiles(t.files);
          t.value = "";
        },
      }}
    />
  );
}

function Drop() {
  return (
    <div>
      <label
        class={{ drop: true, over: state.dragging }}
        on={{
          dragover: (e: DragEvent) => {
            e.preventDefault();
            if (!state.dragging) { state.dragging = true; render(); }
          },
          dragleave: () => { state.dragging = false; render(); },
          drop: (e: DragEvent) => {
            e.preventDefault();
            state.dragging = false;
            if (e.dataTransfer?.files.length) void addFiles(e.dataTransfer.files);
            render();
          },
        }}
      >
        <Picker />
        <span class="i" props={{ innerHTML: "&#xf093;" }} /> Tap or click to choose pages - pictures (PNG, JPEG, WebP) or PDFs, or drop or
        paste them; several pages are read one after another, in this order
      </label>
      <label class="tbtn camera"><Picker camera={true} /><span class="i" props={{ innerHTML: "&#xf030;" }} /> Take a photo of a page</label>
    </div>
  );
}

function Pages() {
  if (!state.pages.length) return null;
  return (
    <div class="pages">
      {state.pages.map((p, i) => (
        <figure class="page">
          <img attrs={{ src: p.url, alt: p.name }} />
          <figcaption>
            <span class="cap" attrs={{ title: `${p.name} · ${p.width}×${p.height}` }}>{i + 1}. {p.name}</span>
            <span class="acts">
              <button type="button" class="tbtn" attrs={{ title: "earlier", disabled: i === 0 }} on={{ click: () => movePage(i, -1) }}>◀</button>
              <button type="button" class="tbtn" attrs={{ title: "later", disabled: i === state.pages.length - 1 }} on={{ click: () => movePage(i, 1) }}>▶</button>
              <button type="button" class="tbtn" attrs={{ title: "cut the page to one element (a table, a formula, a chart, a seal)" }} on={{ click: () => { state.crop = { page: i, x0: 0, y0: 0, x1: 0, y1: 0, drawing: false }; render(); } }}>crop</button>
              {p.original ? <button type="button" class="tbtn" attrs={{ title: "the page as it was before its crop" }} on={{ click: () => undoCrop(i) }}>undo</button> : null}
              <button type="button" class="tbtn" attrs={{ title: "remove" }} on={{ click: () => removePage(i) }}>✕</button>
            </span>
          </figcaption>
        </figure>
      ))}
    </div>
  );
}

/** The page being cut to an element: drag a box on it, then cut - the model reads small elements better cropped (a table, a formula) */
function Cropper() {
  const c = state.crop;
  const p = c ? state.pages[c.page] : undefined;
  if (!c || !p) return null;
  const [x0, x1] = [Math.min(c.x0, c.x1), Math.max(c.x0, c.x1)];
  const [y0, y1] = [Math.min(c.y0, c.y1), Math.max(c.y0, c.y1)];
  const has = x1 - x0 >= 0.01 && y1 - y0 >= 0.01;
  return (
    <div class="cropper">
      <div class="hint">{`Drag a box around the element on page ${c.page + 1}, then cut the page to it.`}</div>
      <div class="boxes crop" style={{ touchAction: "none", cursor: "crosshair", userSelect: "none" }}
           on={{ pointerdown: (e: PointerEvent) => dragCrop(e, "down", c.page), pointermove: (e: PointerEvent) => dragCrop(e, "move", c.page),
                 pointerup: (e: PointerEvent) => dragCrop(e, "up", c.page) }}>
        <img attrs={{ src: p.url, alt: p.name, draggable: "false" }} style={{ pointerEvents: "none" }} />
        {has ? <div class="bx sel" style={{ left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`, borderColor: "#f59e0b" }} /> : null}
      </div>
      <div class="row">
        <button type="button" attrs={{ disabled: !has || c.drawing }} on={{ click: () => void applyCrop() }}>Cut the page to the box</button>
        <button type="button" class="tbtn" on={{ click: () => { state.crop = null; render(); } }}>cancel</button>
      </div>
    </div>
  );
}

export function Read() {
  const f = state.form;
  const busyNote = state.busy && state.pageAt ? ` (page ${state.pageAt} of ${state.pages.length})` : "";
  const ready = !!state.info && !state.info.loading && state.info.reads !== false;
  return (
    <div class="read">
      <Drop />
      <Pages />
      <Cropper />
      {state.note ? <div class="live">{state.note}</div> : null}
      <div class="row">
        <div class="chips">
          {elements().map(([id, , title], i, all) => (
            <button type="button" class={{ chip: true, on: f.element === id || (i === 0 && !all.some((x) => x[0] === f.element)) }}
                    on={{ click: () => set("element", id) }}>{title}</button>
          ))}
        </div>
      </div>
      <div class="hint">{`${HINTS[f.element] ?? HINTS.ocr ?? ""}. The model takes only these instructions - it does not answer a question about the page.`}</div>
      <div class="row">
        <label class="inline" attrs={{ title: "Blocks set side by side (a gutter between them) are found first and each read on its own - else the model reads straight across them" }}>
          <input attrs={{ type: "checkbox" }} props={{ checked: f.columns !== false }} on={{ change: () => set("columns", f.columns === false) }} /> split columns
        </label>
        <label class="inline" attrs={{ title: "No 35 tokens repeated within the last 128 (off: the model's own loop cut still stops a runaway at one copy)" }}>
          <input attrs={{ type: "checkbox" }} props={{ checked: f.guard }} on={{ change: () => set("guard", !f.guard) }} /> repetition guard
        </label>
        <label>max tokens
          <input attrs={{ type: "number", min: 64, max: 32768, step: 64 }} props={{ value: String(f.maxTokens) }}
                 on={{ change: (e: Event) => set("maxTokens", clamp(Number((e.target as HTMLInputElement).value) || 4096, 64, 32768)) }} />
        </label>
        <label>temperature
          <input attrs={{ type: "number", min: 0, max: 2, step: 0.1 }} props={{ value: String(f.temperature) }}
                 on={{ change: (e: Event) => set("temperature", clamp(Number((e.target as HTMLInputElement).value) || 0, 0, 2)) }} />
        </label>
        <label>seed
          <input attrs={{ type: "number", min: 0, step: 1 }} props={{ value: String(f.seed) }}
                 on={{ change: (e: Event) => set("seed", Math.max(0, Math.floor(Number((e.target as HTMLInputElement).value) || 0))) }} />
        </label>
        <button type="button" attrs={{ id: "go", disabled: !ready || !state.pages.length || state.busy }} on={{ click: () => void read() }}>
          <span class="i" props={{ innerHTML: state.busy ? "&#xf110;" : "&#xf02d;" }} />
          {state.busy ? `Reading…${busyNote}` : `Read ${state.pages.length > 1 ? `${state.pages.length} pages` : "the picture"}`}
        </button>
      </div>
    </div>
  );
}
