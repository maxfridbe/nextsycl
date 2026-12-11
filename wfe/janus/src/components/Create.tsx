/** The request, what Janus-Pro 7B takes and nothing more: Text to image at 384 x 384 only (what it was trained on): a 576-token picture is 576 two-row steps. Each field writes straight into state.form. */
import { jsx } from "../jsx.js";
import { generate, randomSeed } from "../actions.js";
import { N_MAX, CFG } from "../limits.js";
import { render, saveForm, state } from "../state.js";
import type { Form } from "../types.js";
import { clamp } from "../util.js";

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
          set(k, x as Form[typeof k]);
        },
      }}
    />
  );
};

export function Create() {
  const f = state.form;
  const info = state.info;
  const ready = !!info && !info.loading;
  const d = info?.defaults;
  return (
    <div class="create">
      <textarea
        attrs={{ placeholder: "a red fox in fresh snow, morning light" }}
        props={{ value: f.prompt }}
        on={{
          input: (e: Event) => { state.form.prompt = (e.target as HTMLTextAreaElement).value; saveForm(); render(); },
          keydown: (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void generate(); },
        }}
      />
      <div class="hint">384 × 384 is the only size it makes: one step a picture token (576)</div>
      <div class="row">
        <label attrs={{ title: "classifier-free guidance, 0 to 20" }}>guidance (cfg) {num("cfg", { min: CFG![0], max: CFG![1], step: 0.1, placeholder: d ? String(d.cfg) : "", nullable: true })}</label>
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
