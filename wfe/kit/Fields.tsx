/** Form rows: a number with its range, a slider, a select, a seed with a dice, chips to pick one, the engine's own options,
 *  and the Go / Cancel buttons. Each is controlled: it shows `value` and calls `onChange`; none knows a model. */
import { jsx } from "./jsx.js";
import { clamp } from "./fmt.js";
import type { EngineOpt } from "./types.js";
export { chosenOptions } from "./options.js";

/** A number input with a range. `value` null: empty (the placeholder shows the model's own default). Out-of-range values
 *  are clamped. `nullable`: an empty field means null. */
export function NumberField(props: {
  label: string;
  value: number | null;
  min?: number;
  max?: number;
  step?: number;
  placeholder?: string;
  nullable?: boolean;
  title?: string;
  onChange: (v: number | null) => void;
}) {
  const range = props.min !== undefined || props.max !== undefined;
  return (
    <label attrs={{ title: props.title ?? (range ? `${props.min ?? "…"} to ${props.max ?? "…"}` : "") }}>{props.label}
      <input
        attrs={{ type: "number", min: props.min ?? "", max: props.max ?? "", step: props.step ?? 1, placeholder: props.placeholder ?? "" }}
        props={{ value: props.value === null ? "" : String(props.value) }}
        on={{
          change: (e: Event) => {
            const t = (e.target as HTMLInputElement).value.trim();
            if (t === "") return props.nullable ? props.onChange(null) : undefined;
            const x = Number(t);
            if (!Number.isFinite(x)) return undefined;
            return props.onChange(clamp(x, props.min ?? -Infinity, props.max ?? Infinity));
          },
        }}
      />
    </label>
  );
}

/** A slider with its value beside it */
export function SliderField(props: { label: string; value: number; min: number; max: number; step?: number; show?: (v: number) => string; title?: string;
                                     onChange: (v: number) => void }) {
  return (
    <label attrs={{ title: props.title ?? `${props.min} to ${props.max}` }}>{props.label}
      <span class="slide">
        <input attrs={{ type: "range", min: props.min, max: props.max, step: props.step ?? 1 }} props={{ value: String(props.value) }}
               on={{ input: (e: Event) => props.onChange(Number((e.target as HTMLInputElement).value)) }} />
        <b>{props.show ? props.show(props.value) : String(props.value)}</b>
      </span>
    </label>
  );
}

/** A select of [value, label] pairs */
export function SelectField(props: { label: string; value: string; options: [string, string][]; title?: string; onChange: (v: string) => void }) {
  return (
    <label attrs={{ title: props.title ?? "" }}>{props.label}
      <select on={{ change: (e: Event) => props.onChange((e.target as HTMLSelectElement).value) }}>
        {props.options.map(([v, l]) => <option attrs={{ value: v }} props={{ selected: props.value === v }}>{l}</option>)}
      </select>
    </label>
  );
}

/** The seed: a number, a dice for a new random one, empty for random every time */
export function SeedField(props: { value: number | null; onChange: (v: number | null) => void }) {
  return (
    <label attrs={{ title: "the same seed and settings repeat a result; empty: random each time" }}>seed
      <span class="seed">
        <input attrs={{ type: "number", min: 0, placeholder: "random" }} props={{ value: props.value === null ? "" : String(props.value) }}
               on={{ change: (e: Event) => { const t = (e.target as HTMLInputElement).value.trim(); props.onChange(t === "" ? null : Number(t)); } }} />
        <button type="button" class="tbtn" attrs={{ title: "a new random seed" }} on={{ click: () => props.onChange(Math.floor(Math.random() * 1_000_000)) }}>
          <span class="i" props={{ innerHTML: "&#xf074;" }} />
        </button>
        {props.value !== null
          ? <button type="button" class="tbtn" attrs={{ title: "random each time" }} on={{ click: () => props.onChange(null) }}>clear</button>
          : null}
      </span>
    </label>
  );
}

/** Chips to pick one of several: [value, label, title?]. `none`: clicking the chosen one again clears it ("") */
export function ChipSelect(props: { items: [string, string, string?][]; value: string; none?: boolean; onChange: (v: string) => void }) {
  return (
    <span class="chips">
      {props.items.map(([v, l, t]) => (
        <button type="button" class={{ chip: true, on: props.value === v }} attrs={{ title: t ?? "" }}
                on={{ click: () => props.onChange(props.none && props.value === v ? "" : v) }}>{l}</button>
      ))}
    </span>
  );
}

/** The engine's own per-request options (info.options), as the field each one's example value suggests: "0|1" a select
 *  (default / 0 / 1), a number a number field, else text. `values`: what the user set, by name (empty: not sent). */
export function OptionFields(props: { options: EngineOpt[]; values: Record<string, string>; onChange: (name: string, v: string) => void }) {
  return (
    <div class="row">
      {props.options.map((o) => {
        const v = props.values[o.name] ?? "";
        if (o.value === "0|1") {
          return <SelectField label={o.name} value={v} title={o.help} options={[["", "default"], ["0", "0 (off)"], ["1", "1 (on)"]]} onChange={(x) => props.onChange(o.name, x)} />;
        }
        const numeric = o.value !== "" && Number.isFinite(Number(o.value));
        return (
          <label attrs={{ title: o.help }}>{o.name}
            <input attrs={{ type: numeric ? "number" : "text", step: numeric ? "any" : "", placeholder: o.value || "on" }} props={{ value: v }}
                   on={{ change: (e: Event) => props.onChange(o.name, (e.target as HTMLInputElement).value) }} />
          </label>
        );
      })}
    </div>
  );
}

/** The Go button (and Cancel while a request runs) */
export function GoRow(props: { label: string; busyLabel: string; icon: string; disabled: boolean; busy: boolean; running: boolean;
                               onGo: () => void; onCancel: () => void }) {
  return (
    <div class="row">
      <button type="button" attrs={{ id: "go", disabled: props.busy || props.disabled }} on={{ click: props.onGo }}>
        <span class="i" props={{ innerHTML: props.icon }} />{props.busy ? props.busyLabel : props.label}
      </button>
      {props.busy || props.running
        ? <button type="button" attrs={{ id: "stop" }} on={{ click: props.onCancel }}><span class="i" props={{ innerHTML: "&#xf04d;" }} />Cancel</button>
        : null}
    </div>
  );
}
