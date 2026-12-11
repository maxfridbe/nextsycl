/** The request, every option the engine has: prompt, negative, size (aspect presets), steps, pictures, seed, the
 *  sampler and schedule, guidance, shift, transparency, LoRAs. Each field writes straight into state.form. */
import { jsx } from "../jsx.js";
import { addPicture, generate, movePicture, randomSeed, removePicture, setAspect, setBudget, sizeNow } from "../actions.js";
import { panelOpen, render, saveForm, state, togglePanel } from "../state.js";
import type { Form } from "../types.js";
import { ASPECTS, clamp, fitSize, pixelLabel, ratioOf, snap } from "../util.js";
import { trainedLine } from "../trained.js";
import { overCap, cfgRange, editsOn, lorasOn, maxN, maxPictures, referenceOn, samplerNames, shiftOn, shiftRange, sizePresets, sizeRules, stepsRange, strengthOn,
         takesNegativePrompt, transparentOn } from "../controls.js";

type Key = keyof Form;

/** A field bound to the form: its value from state, each input written back. */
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
          if (opts.snap) x = snap(x, sizeRules().grid, sizeRules().min);
          set(k, x as Form[typeof k]);
        },
      }}
    />
  );
};

/** An engine that gives its sizes (MOSS-Image: OpenMOSS's presets): its ratios, and the pixel budgets - a click
 *  computes the sides (the budget's root at the ratio, each to the grid). */
function Presets(props: { ratios: string[]; pixels: number[] }) {
  const f = state.form;
  const { grid: g, max } = sizeRules();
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
          const [w, h] = fitSize(p, now.ratio, g, max);
          return (
            <button type="button" class={{ chip: true, on: w === f.width && h === f.height }}
                    attrs={{ title: `${w} × ${h}` }} on={{ click: () => setBudget(p, null) }}>{pixelLabel(p)}</button>
          );
        })}
      </div>
    </div>
  );
}

function Aspects() {
  const f = state.form;
  return (
    <div class="chips">
      {ASPECTS.map(([name, a, b]) => (
        <button
          type="button"
          class={{ chip: true, on: Math.abs(f.width / f.height - a / b) < 0.02 }}
          on={{ click: () => setAspect(a, b) }}
        >{name}</button>
      ))}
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
                // another set may bring its own steps and guidance (a few-step LoRA): the model's then
                state.form.steps = null;
                state.form.cfg = null;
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
      <div class="hint">A change of LoRAs reloads the model with them merged (a few seconds); a few-step LoRA brings its own steps.</div>
    </div>
  );
}

/** An edit's pictures: added from files (or dropped here, or "edit" on a picture made here); the first is the one
 *  changed, the others are references the instructions can name ("the coat from picture 2"). */
function Pictures() {
  const list = state.pictures;
  const max = maxPictures();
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
      {list.length && strengthOn()
        ? <div class="row">
            <label attrs={{ title: "1: as far from picture 1 as a new picture is; lower starts from picture 1, noised that far (0.05 to 1)" }}>strength
              <input attrs={{ type: "number", min: 0.05, max: 1, step: 0.05 }} props={{ value: String(state.form.strength) }}
                     on={{ change: (e: Event) => {
                       const x = Number((e.target as HTMLInputElement).value);
                       state.form.strength = Number.isFinite(x) ? clamp(x, 0.05, 1) : 1;
                       saveForm(); render();
                     } }} />
            </label>
            {referenceOn()
              ? <label class="inline" attrs={{ title: "off: a plain img2img - the pictures start the picture but the instructions do not name them" }}>
                  <input attrs={{ type: "checkbox", disabled: state.form.strength >= 1 }} props={{ checked: state.form.reference || state.form.strength >= 1 }}
                         on={{ change: () => { state.form.reference = !state.form.reference; saveForm(); render(); } }} /> pictures are references
                </label>
              : null}
          </div>
        : null}
      <div class="hint">{`Drop pictures here or pick files (up to ${max}). With pictures the prompt becomes instructions: the first picture is changed, the others are references - name them ("put the hat from picture 2 on the fox in picture 1"). A strength below 1 starts from picture 1 instead.`}</div>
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
  const sr = stepsRange();
  const cr = cfgRange();
  const size = sizeRules();
  const presets = sizePresets();
  const note = state.controls?.note;
  const select = (k: "sampler" | "schedule", list: string[]) => (
    <select on={{ change: (e: Event) => set(k, (e.target as HTMLSelectElement).value) }}>
      {list.map((x) => <option attrs={{ value: x }} props={{ selected: x === f[k] }}>{x}</option>)}
    </select>
  );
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
      {note ? <div class="hint card-note">{note}</div> : null}
      {takesNegativePrompt() ? <div class="row">
        <label class="wide">negative prompt
          <input attrs={{ type: "text", placeholder: d && d.cfg <= 1 ? "needs guidance (cfg above 1)" : "" }} props={{ value: f.negative }}
                 on={{ change: (e: Event) => set("negative", (e.target as HTMLInputElement).value) }} />
        </label>
      </div> : <div class="hint">No negative prompt: this card has none (the guidance is distilled in or off).</div>}
      <div class="row"><label>size</label>{presets ? <Presets ratios={presets.ratios} pixels={presets.pixels} /> : <Aspects />}</div>
      {(() => {
        const t = trainedLine(f.width, f.height);
        return t ? <div class={{ hint: true, warn: t.warn }} attrs={{ title: t.title }}>{t.warn ? "\u26a0 " : ""}{t.text}</div> : null;
      })()}
      {(() => {
        const cap = overCap(f.width, f.height);
        return cap ? <div class="hint warn">{`\u26a0 ${f.width}\u00d7${f.height} is over this card's ${(cap / 1048576).toFixed(0)} MP cap: it is refused`}</div> : null;
      })()}
      <div class="row">
        <label>width {num("width", { min: size.min, max: size.max, step: size.grid, snap: true })}</label>
        <label>height {num("height", { min: size.min, max: size.max, step: size.grid, snap: true })}</label>
        {sr.fixed
          ? <label attrs={{ title: "a few-step distill: its own sigmas, another count is refused" }}>steps <input attrs={{ type: "number", disabled: true }} props={{ value: String(sr.min) }} /></label>
          : <label attrs={{ title: `${sr.min} to ${sr.max}` }}>steps {num("steps", { min: sr.min, max: sr.max, placeholder: d ? String(d.steps) : "", nullable: true })}</label>}
        <label>pictures {num("n", { min: 1, max: maxN() })}</label>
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
      <Section id="sampling" title={`Sampling (${f.sampler || "—"} · ${f.schedule || "—"})`}>
        <div class="row">
          <label>sampler {select("sampler", samplerNames())}</label>
          <label attrs={{ title: "karras, exponential and polyexponential crowd the steps at the clean end: flow models want shift, simple, beta or normal" }}>
            schedule {select("schedule", info?.schedules ?? [])}</label>
          {cr
            ? <label attrs={{ title: "above 1 is true guidance against the negative prompt, or an empty one: two passes a step" }}>guidance (cfg) {num("cfg", { min: cr.min, max: cr.max, step: 0.1, placeholder: d ? String(d.cfg) : "", nullable: true })}</label>
            : null}
          {shiftOn() ? <label>shift {num("shift", { min: shiftRange().min, max: shiftRange().max, step: 0.1, placeholder: d ? String(d.shift) : "model's", nullable: true })}</label> : null}
          {transparentOn() ? <label class="inline">
            <input attrs={{ type: "checkbox" }} props={{ checked: f.rgba }} on={{ change: () => set("rgba", !f.rgba) }} /> transparent (RGBA)
          </label> : null}
        </div>
      </Section>
      {(info?.options ?? []).length
          ? <div class="row">
              {(info?.options ?? []).map((o) => {
                const choices = /^[\w.-]+(\|[\w.-]+)+$/.test(o.value) ? o.value.split("|") : null;
                const change = (e: Event) => {
                  state.form.options[o.name] = (e.target as HTMLInputElement | HTMLSelectElement).value;
                  saveForm(); render();
                };
                // a value that lists its choices ("1|0") is a choice; "default" leaves it to the engine
                return (
                  <label attrs={{ title: o.help }}>{o.name}
                    {choices
                      ? <select props={{ value: f.options[o.name] ?? "" }} on={{ change }}>
                          <option attrs={{ value: "" }}>default</option>
                          {choices.map((c) => <option attrs={{ value: c }}>{c}</option>)}
                        </select>
                      : <input attrs={{ type: "text", placeholder: o.value || "on" }} props={{ value: f.options[o.name] ?? "" }} on={{ change }} />}
                  </label>
                );
              })}
            </div>
          : null}
      {editsOn()
        ? <Section id="pictures" title={`Pictures (${state.pictures.length ? `${state.pictures.length}: an edit` : "none: a new picture"})`}>
            <Pictures />
          </Section>
        : null}
      {lorasOn()
        ? <Section id="loras" title={`LoRAs (${Object.keys(f.loras).length} on)`}>
            <Loras />
          </Section>
        : null}
      <div class="row">
        <button type="button" attrs={{ id: "go", disabled: !ready || state.busy || !f.prompt.trim() }} on={{ click: () => void generate() }}>
          <span class="i" props={{ innerHTML: "&#xf0d0;" }} />{state.busy ? "Generating…" : state.pictures.length ? "Edit" : "Generate"}
        </button>
      </div>
    </div>
  );
}
