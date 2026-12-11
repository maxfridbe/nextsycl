/** The pages (dropped, chosen, photographed or pasted; ordered, removed) and olmOCR-2's few settings: its instruction is fixed (shown,
 *  not editable), so there is the column split, how long to write, the temperature and its seed. */
import { jsx } from "../jsx.js";
import { addFiles, movePage, read, removePage } from "../actions.js";
import { instruction, render, saveForm, state } from "../state.js";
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
              <button type="button" class="tbtn" attrs={{ title: "remove" }} on={{ click: () => removePage(i) }}>✕</button>
            </span>
          </figcaption>
        </figure>
      ))}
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
      {state.note ? <div class="live">{state.note}</div> : null}
      <div class="row">
        <span class="hint">olmOCR-2 reads a whole page into Markdown (tables as HTML, equations as LaTeX) on the one instruction it was trained on; each page is fitted to 1288 pixels on its longest side. A page it says is turned is turned upright and read again.</span>
        <button type="button" class="tbtn" on={{ click: () => { state.showPrompt = !state.showPrompt; render(); } }}>{state.showPrompt ? "hide the instruction" : "the instruction"}</button>
      </div>
      {state.showPrompt ? <pre class="raw prompt">{instruction() || "(the model's own, sent when none is given)"}</pre> : null}
      <div class="row">
        <label class="inline" attrs={{ title: "Blocks set side by side (a gutter between them) are found first and each read on its own - else the model reads across them as one wide table" }}>
          <input attrs={{ type: "checkbox" }} props={{ checked: f.columns !== false }} on={{ change: () => set("columns", f.columns === false) }} /> split columns
        </label>
        <label>max tokens a page
          <input attrs={{ type: "number", min: 256, max: 32768, step: 256 }} props={{ value: String(f.maxTokens) }}
                 on={{ change: (e: Event) => set("maxTokens", clamp(Number((e.target as HTMLInputElement).value) || 8000, 256, 32768)) }} />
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
          {state.busy ? `Reading…${busyNote}` : `Read ${state.pages.length > 1 ? `${state.pages.length} pages` : "the page"}`}
        </button>
      </div>
    </div>
  );
}
