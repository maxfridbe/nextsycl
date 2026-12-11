/** The request, what Ming-Image design takes and nothing more: A design model (UI, posters, slides, logos with their words spelled right): 12 steps, made at its nearest trained size (1024 or 2048). Each field writes straight into state.form. */
import { jsx } from "../jsx.js";
import { generate, randomSeed, setAspect, setSize } from "../actions.js";
import { GRID, MAX_PIXELS, MAX_SIDE, MIN_SIDE, N_MAX, stepsFor, CFG, CHIPS } from "../limits.js";
import { render, saveForm, state } from "../state.js";
import type { Form } from "../types.js";
import { ASPECTS, clamp, snap } from "../util.js";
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

function Aspects() {
  const f = state.form;
  return (
    <div class="chips">
      {ASPECTS.map(([name, a, b]) => (
        <button type="button" class={{ chip: true, on: Math.abs(f.width / f.height - a / b) < 0.02 }} on={{ click: () => setAspect(a, b) }}>{name}</button>
      ))}
    </div>
  );
}

/** Its trained sizes, as buttons (a click sets the size). */
function Trained() {
  const f = state.form;
  return (
    <div class="chips">
      {CHIPS.map((wh) => (
        <button type="button" class={{ chip: true, on: wh === `${f.width}x${f.height}` }} attrs={{ title: "a size it was trained at" }} on={{ click: () => setSize(wh) }}>{wh}</button>
      ))}
    </div>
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
        attrs={{ placeholder: "a landing page for a coffee roaster, hero photo, clean headline" }}
        props={{ value: f.prompt }}
        on={{
          input: (e: Event) => { state.form.prompt = (e.target as HTMLTextAreaElement).value; saveForm(); render(); },
          keydown: (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void generate(); },
        }}
      />
      <div class="row"><label>size</label><Aspects /></div>
      <div class="row"><label>trained at</label><Trained /></div>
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
        <label attrs={{ title: "guidance: above 1 runs against an empty condition (it reads no negative prompt)" }}>guidance (cfg) {num("cfg", { min: CFG![0], max: CFG![1], step: 0.1, placeholder: d ? String(d.cfg) : "", nullable: true })}</label>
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
        <button type="button" attrs={{ id: "go", disabled: !ready || state.busy || !f.prompt.trim() }} on={{ click: () => void generate() }}>
          <span class="i" props={{ innerHTML: "&#xf0d0;" }} />{state.busy ? "Generating…" : "Generate"}
        </button>
      </div>
    </div>
  );
}
