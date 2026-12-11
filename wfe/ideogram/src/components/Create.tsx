/** The request: prompt, size, steps, pictures, seed, the magic prompt, reference pictures. Each field writes straight into state.form. */
import { jsx } from "../jsx.js";
import { addPicture, editing, generate, movePicture, randomSeed, removePicture, setSize, snapSide } from "../actions.js";
import { panelOpen, render, saveForm, state, togglePanel } from "../state.js";
import type { Form } from "../types.js";
import { clamp, fitSize, pixelLabel, ratioOf } from "../util.js";

type Key = keyof Form;

/** The card's limits (model-cards/image/ideogram-4.6-dev-q6k.yml, controls): steps 4..50 (12 default), at most 8 pictures a request, 4 reference pictures */
const STEPS = { min: 4, max: 50 };
const MAX_N = 8;
const MAX_REFS = 4;

function set<K extends Key>(k: K, v: Form[K]): void {
  state.form[k] = v;
  saveForm();
  render();
}

const num = (k: Key, opts: { min?: number; max?: number; step?: number; placeholder?: string; nullable?: boolean; snap?: boolean }) => {
  const v = state.form[k] as number | null;
  return (
    <input
      attrs={{ type: "number", min: opts.min ?? "", max: opts.max ?? "", step: opts.step ?? 1, placeholder: opts.placeholder ?? "" }}
      props={{ value: v === null || v === undefined ? "" : String(v) }}
      on={{
        change: (e: Event) => {
          const t = (e.target as HTMLInputElement).value.trim();
          if (t === "" && opts.nullable) return set(k, null as Form[typeof k]);
          let x = Number(t);
          if (!Number.isFinite(x)) return render();
          if (opts.min !== undefined || opts.max !== undefined) x = clamp(x, opts.min ?? -Infinity, opts.max ?? Infinity);
          if (opts.snap) x = snapSide(x);
          set(k, x as Form[typeof k]);
        },
      }}
    />
  );
};

/** The card's ratios and pixel budgets: a click computes the sides (the budget's root at the ratio, each to the grid) */
function Presets(props: { ratios: string[]; pixels: number[] }) {
  const f = state.form;
  const g = state.info?.grid ?? 16;
  const own = f.width / f.height;
  const ratio = props.ratios.map(ratioOf).find((r) => Math.abs(r - own) < 0.02) ?? own;
  return (
    <div>
      <div class="chips">
        {props.ratios.map((r) => (
          <button type="button" class={{ chip: true, on: Math.abs(ratioOf(r) - own) < 0.02 }}
                  on={{ click: () => setSize(f.width * f.height, ratioOf(r)) }}>{r}</button>
        ))}
      </div>
      <div class="chips">
        {props.pixels.map((p) => {
          const [w, h] = fitSize(p, ratio, g);
          return (
            <button type="button" class={{ chip: true, on: w === f.width && h === f.height }}
                    attrs={{ title: `${w} × ${h}` }} on={{ click: () => setSize(p, ratio) }}>{pixelLabel(p)}</button>
          );
        })}
      </div>
    </div>
  );
}

/** The reference pictures of an edit: the first sets the canvas, the others ride along; the instruction is the prompt */
function Pictures() {
  const list = state.pictures;
  const max = Math.min(state.info?.max_pictures ?? MAX_REFS, MAX_REFS);
  const add = (files: FileList | null | undefined) => {
    for (const f of Array.from(files ?? [])) void addPicture(f, f.name);
  };
  return (
    <div
      class="drop"
      on={{
        dragover: (e: DragEvent) => e.preventDefault(),
        drop: (e: DragEvent) => { e.preventDefault(); add(e.dataTransfer?.files); },
      }}
    >
      <div class="pics small">
        {list.map((p, i) => (
          <figure class="pic">
            <img attrs={{ src: p.url, alt: p.name }} />
            <figcaption>
              <span class="cap" attrs={{ title: p.name }}>{i === 0 ? "picture 1 (the canvas)" : `picture ${i + 1}`} · {p.w}×{p.h}</span>
              <span class="acts">
                <button type="button" class="tbtn" attrs={{ title: "earlier", disabled: i === 0 }} on={{ click: () => movePicture(i, -1) }}>↑</button>
                <button type="button" class="tbtn" attrs={{ title: "later", disabled: i === list.length - 1 }} on={{ click: () => movePicture(i, 1) }}>↓</button>
                <button type="button" class="tbtn" attrs={{ title: "remove" }} on={{ click: () => removePicture(i) }}>×</button>
              </span>
            </figcaption>
          </figure>
        ))}
      </div>
      <div class="row">
        <label class="inline">
          <input attrs={{ type: "file", accept: "image/png,image/jpeg,image/webp", multiple: true, disabled: list.length >= max }}
                 on={{ change: (e: Event) => { add((e.target as HTMLInputElement).files); (e.target as HTMLInputElement).value = ""; } }} />
        </label>
      </div>
      <div class="hint">{`Drop pictures here or pick files (up to ${max}). With pictures the prompt is the instruction ("make the jacket red", "put the dog from picture 2 on a beach"); the canvas is picture 1's size.`}</div>
    </div>
  );
}

/** A sub-section that opens and closes like a panel (its flag in state, not the DOM's). */
function Section(props: { id: string; title: string; children?: unknown }) {
  const open = panelOpen(props.id);
  return (
    <div class="sub">
      <div class="subhead" on={{ click: () => togglePanel(props.id) }}>
        <span class="chev">{open ? "▾" : "▸"}</span> {props.title}
      </div>
      {open ? <div class="subbody">{props.children as never}</div> : null}
    </div>
  );
}

export function Create() {
  const f = state.form;
  const info = state.info;
  const d = info?.defaults;
  const ready = !!info && !info.loading;
  const edit = editing();
  return (
    <div class="create">
      <textarea
        attrs={{ placeholder: edit ? "what to change: make the jacket red" : "a screen-printed concert poster, the title 'NIGHT MARKET' in tall condensed white letters across the top" }}
        props={{ value: f.prompt }}
        on={{
          input: (e: Event) => { state.form.prompt = (e.target as HTMLTextAreaElement).value; saveForm(); render(); },
          keydown: (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void generate(); },
        }}
      />
      <div class="row">
        <label class="inline" attrs={{ title: "rewrite the prompt into the JSON caption the model was trained on (about 30 s before the steps). A prompt that already is a JSON caption is never rewritten." }}>
          <input attrs={{ type: "checkbox", disabled: edit }} props={{ checked: f.magic && !edit }} on={{ change: () => set("magic", !f.magic) }} /> magic prompt
        </label>
        {edit ? <span class="hint">edits run the instruction as written</span> : f.magic ? <span class="hint">about 30 s before the steps</span> : <span class="hint">the prompt goes in as written</span>}
      </div>
      <div class={{ hide: edit }}>
        <div class="row"><label>size</label>{info?.sizes ? <Presets ratios={info.sizes.ratios} pixels={info.sizes.pixels} /> : null}</div>
      </div>
      <div class="row">
        {edit
          ? <span class="hint">the canvas is picture 1's size ({state.pictures[0]?.w}×{state.pictures[0]?.h})</span>
          : <span style={{ display: "contents" }}>
              <label>width {num("width", { min: 256, max: 4096, step: info?.grid ?? 16, snap: true })}</label>
              <label>height {num("height", { min: 256, max: 4096, step: info?.grid ?? 16, snap: true })}</label>
            </span>}
        <label>steps {num("steps", { min: STEPS.min, max: STEPS.max, placeholder: d ? String(d.steps) : "12", nullable: true })}</label>
        <label>pictures {num("n", { min: 1, max: MAX_N })}</label>
        <label>seed
          <span class="seed">
            {num("seed", { min: 0, placeholder: "random", nullable: true })}
            <button type="button" class="tbtn" attrs={{ title: "a new random seed" }} on={{ click: randomSeed }}>
              <span class="i" props={{ innerHTML: "&#xf074;" }} />
            </button>
            {f.seed !== null
              ? <button type="button" class="tbtn" attrs={{ title: "random each time" }} on={{ click: () => set("seed", null) }}>clear</button>
              : null}
          </span>
        </label>
      </div>
      {info?.edits
        ? <Section id="pictures" title={`Reference pictures (${state.pictures.length ? `${state.pictures.length}: an edit` : "none: a new picture"})`}>
            <Pictures />
          </Section>
        : null}
      <div class="row">
        <button type="button" attrs={{ id: "go", disabled: !ready || state.busy || !f.prompt.trim() }} on={{ click: () => void generate() }}>
          <span class="i" props={{ innerHTML: "&#xf0d0;" }} />{state.busy ? "Generating…" : edit ? "Edit" : "Generate"}
        </button>
      </div>
    </div>
  );
}
