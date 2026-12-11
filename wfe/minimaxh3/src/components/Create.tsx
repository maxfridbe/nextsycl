/** The request, what MiniMax-H3-Image takes and nothing more: MiniMax-H3-Image: 6 steps (4 to 12), no guidance, 1 to 20 MP; edits with up to 7 references and a strength; LoRAs. Each field writes straight into state.form. */
import { jsx } from "../jsx.js";
import { addPicture, generate, movePicture, randomSeed, removePicture, setBudget, sizeNow } from "../actions.js";
import { GRID, MAX_PIXELS, MAX_SIDE, MIN_SIDE, N_MAX, stepsFor, SHIFT } from "../limits.js";
import { panelOpen, render, saveForm, state, togglePanel } from "../state.js";
import type { Form } from "../types.js";
import { clamp, fitSize, pixelLabel, ratioOf, snap } from "../util.js";
import { trainedLine } from "../trained.js";

type Key = keyof Form;

/** A field bound to the form: its value from state, each input written back. */
function set<K extends Key>(k: K, v: Form[K]): void {
  state.form[k] = v;
  saveForm();
  render();
}

const num = (k: Key, o: { min?: number; max?: number; step?: number; placeholder?: string; nullable?: boolean; snap?: boolean }) => {
  const v = state.form[k] as number | null;
  return (
    <input
      attrs={{ type: "number", min: o.min ?? "", max: o.max ?? "", step: o.step ?? 1, placeholder: o.placeholder ?? "" }}
      props={{ value: v === null || v === undefined ? "" : String(v) }}
      on={{
        change: (e: Event) => {
          const t = (e.target as HTMLInputElement).value.trim();
          if (t === "" && o.nullable) return set(k, null as Form[typeof k]);
          let x = Number(t);
          if (!Number.isFinite(x)) return render();
          if (o.min !== undefined || o.max !== undefined) x = clamp(x, o.min ?? -Infinity, o.max ?? Infinity);
          if (o.snap) x = snap(x, GRID, MIN_SIDE);
          set(k, x as Form[typeof k]);
        },
      }}
    />
  );
};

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

/** The model's own sizes: its ratios, and the pixel budgets - a click computes the sides (the budget's root at the ratio, each to the grid). */
function Presets(props: { ratios: string[]; pixels: number[] }) {
  const f = state.form;
  const now = sizeNow();
  return (
    <div>
      <div class="chips">
        {props.ratios.map((r) => (
          <button type="button" class={{ chip: true, on: Math.abs(ratioOf(r) - f.width / f.height) < 0.02 }}
                  on={{ click: () => setBudget(null, ratioOf(r)) }}>{r}</button>
        ))}
      </div>
      <div class="chips">
        {props.pixels.map((p) => {
          const [w, h] = fitSize(p, now.ratio, GRID, MAX_SIDE);
          return (
            <button type="button" class={{ chip: true, on: w === f.width && h === f.height }}
                    attrs={{ title: `${w} × ${h}` }} on={{ click: () => setBudget(p, null) }}>{pixelLabel(p)}</button>
          );
        })}
      </div>
    </div>
  );
}

function Loras() {
  const list = state.info?.loras ?? [];
  if (!list.length) return <div class="hint">No LoRAs for this model are registered (nextsycl models search --kind lora).</div>;
  return (
    <div>
      {list.map((l) => {
        const on = l.id in state.form.loras;
        const scale = state.form.loras[l.id] ?? 1;
        return (
          <div class="lora">
            <input
              attrs={{ type: "checkbox" }}
              props={{ checked: on }}
              on={{ change: () => {
                if (on) delete state.form.loras[l.id];
                else state.form.loras[l.id] = 1;
                // a few-step LoRA (the pDMD one) brings its own steps and shift: the model's then
                state.form.steps = null;
                state.form.shift = null;
                saveForm(); render();
              } }}
            />
            <span class="lt" attrs={{ title: l.title }}>{l.title}{l.loaded !== null ? <span class="hint"> · merged ×{l.loaded}</span> : null}</span>
            <input
              attrs={{ type: "number", step: 0.05, min: -4, max: 4, disabled: !on }}
              props={{ value: String(scale) }}
              on={{ change: (e: Event) => {
                const x = Number((e.target as HTMLInputElement).value);
                if (Number.isFinite(x)) state.form.loras[l.id] = x;
                saveForm(); render();
              } }}
            />
          </div>
        );
      })}
      <div class="hint">A change of LoRAs reloads the model with them merged (a few seconds); the pDMD 2-step LoRA brings its own steps and shift.</div>
    </div>
  );
}

/** An edit's pictures: added from files (or dropped here, or "edit" on a picture made here). */
function Pictures() {
  const list = state.pictures;
  const max = state.info?.max_pictures ?? 8;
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
              <span class="cap" attrs={{ title: p.name }}>{i === 0 ? "picture 1 (changed)" : `picture ${i + 1}`} · {p.w}×{p.h}</span>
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
        {list.length
          ? <label class="inline">
              <input attrs={{ type: "checkbox" }} props={{ checked: state.sizeFromPictures }}
                     on={{ change: () => { state.sizeFromPictures = !state.sizeFromPictures; render(); } }} /> size from the pictures
            </label>
          : null}
      </div>
      {list.length
        ? <div class="row">
            <label attrs={{ title: "how far from picture 1: 1 is as far as a new picture, lower starts from it (0.4 to 0.55 is the detail pass)" }}>strength
              {num("strength", { min: 0.05, max: 1, step: 0.05 })}
            </label>
            {state.form.strength < 1
              ? <label class="inline" attrs={{ title: "off: a plain img2img from picture 1, the pictures do not condition" }}>
                  <input attrs={{ type: "checkbox" }} props={{ checked: state.form.reference }} on={{ change: () => set("reference", !state.form.reference) }} /> the pictures also condition
                </label>
              : null}
            {(state.info?.options ?? []).filter((o) => o.name === "start-sigma").map((o) => OptionField(o))}
          </div>
        : null}
      <div class="hint">{`Drop pictures here or pick files (up to ${max}). With pictures the prompt becomes instructions: the first picture is changed, the others are references - name them ("put the hat from picture 2 on the fox in picture 1").`}</div>
    </div>
  );
}

/** An engine option the card gives a range: a number field (empty: the engine's own). */
const RANGES: Record<string, { min: number; max: number; step: number }> = {
  "start-sigma": { min: 0.05, max: 1, step: 0.05 },
  "min-area": { min: 1024, max: 16777216, step: 1024 },
};

function OptionField(o: { name: string; value: string; help: string }) {
  const r = RANGES[o.name] ?? { min: 0, max: 1e9, step: 1 };
  return (
    <label attrs={{ title: o.help }}>{o.name}
      <input attrs={{ type: "number", min: r.min, max: r.max, step: r.step, placeholder: o.value || "default" }} props={{ value: state.form.options[o.name] ?? "" }}
             on={{ change: (e: Event) => {
               const t = (e.target as HTMLInputElement).value.trim();
               if (t === "") delete state.form.options[o.name];
               else if (Number.isFinite(Number(t))) state.form.options[o.name] = String(clamp(Number(t), r.min, r.max));
               saveForm(); render();
             } }} />
    </label>
  );
}

export function Create() {
  const f = state.form;
  const info = state.info;
  const ready = !!info && !info.loading;
  const d = info?.defaults;
  const [smin, smax] = stepsFor(info?.model);
  return (
    <div class="create">
      <textarea
        attrs={{ placeholder: "a red fox in fresh snow, morning light, photograph" }}
        props={{ value: f.prompt }}
        on={{
          input: (e: Event) => { state.form.prompt = (e.target as HTMLTextAreaElement).value; saveForm(); render(); },
          keydown: (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void generate(); },
        }}
      />
      <div class="row"><label>size</label>{info?.sizes ? <Presets ratios={info.sizes.ratios} pixels={info.sizes.pixels} /> : null}</div>
      {(() => {
        const t = trainedLine(f.width, f.height);
        return t ? <div class={{ hint: true, warn: t.warn }} attrs={{ title: t.title }}>{t.warn ? "\u26a0 " : ""}{t.text}</div> : null;
      })()}
      {f.width * f.height > MAX_PIXELS
        ? <div class="hint warn">{`${f.width}x${f.height} is above its ${(MAX_PIXELS / 1048576).toFixed(MAX_PIXELS % 1048576 ? 2 : 0)} MP limit: the server refuses it`}</div>
        : null}
      <div class="row">
        <label>width {num("width", { min: MIN_SIDE, max: MAX_SIDE, step: GRID, snap: true })}</label>
        <label>height {num("height", { min: MIN_SIDE, max: MAX_SIDE, step: GRID, snap: true })}</label>
        <label>steps {num("steps", { min: smin, max: smax, placeholder: d ? String(d.steps) : "", nullable: true })}</label>
        <label attrs={{ title: "the noise levels' shift (empty: the model's own)" }}>shift {num("shift", { min: SHIFT![0], max: SHIFT![1], step: 0.1, placeholder: d ? String(d.shift) : "model's", nullable: true })}</label>
        <label>pictures {num("n", { min: 1, max: N_MAX })}</label>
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
      <div class="row">
        {(info?.options ?? []).filter((o) => o.name === "min-area").map((o) => OptionField(o))}
        <span class="hint">below 4 MP the model leaves a fine grid: a smaller picture is drawn at min-area and resized back</span>
      </div>
      <Section id="pictures" title={`Pictures (${state.pictures.length ? `${state.pictures.length}: an edit` : "none: a new picture"})`}>
        <Pictures />
      </Section>
      <Section id="loras" title={`LoRAs (${Object.keys(f.loras).length} on)`}>
        <Loras />
      </Section>
      <div class="row">
        <button type="button" attrs={{ id: "go", disabled: !ready || state.busy || !f.prompt.trim() }} on={{ click: () => void generate() }}>
          <span class="i" props={{ innerHTML: "&#xf0d0;" }} />{state.busy ? "Generating…" : state.pictures.length ? "Edit" : "Generate"}
        </button>
      </div>
    </div>
  );
}
