/** The form: a picture (or clip) in, this card's variants, scales and denoise levels, and only the settings its engine takes. */
import { jsx } from "../jsx.js";
import { adoptDefaults, defaultScale, outputSize, randomSeed, run, setMode, setVariant, takeFile, takesSeed, tiles, variantOf } from "../actions.js";
import { render, saveForm, state } from "../state.js";
import { Pick } from "./Pick.js";

const noiseLabel = (n: number): string => (n < 0 ? "none" : String(n));

function Variant() {
  const list = state.info?.upscale ?? [];
  const v = variantOf();
  return (
    <div class="row">
      <label class="col">Variant
        <select attrs={{ id: "variant" }} props={{ value: state.form.variant }} on={{ change: (e: Event) => setVariant((e.target as HTMLSelectElement).value) }}>
          {list.map((x) => <option attrs={{ value: x.variant }} props={{ selected: x.variant === state.form.variant }}>{x.variant}</option>)}
        </select>
      </label>
      {v ? <span class="about">{v.about}</span> : null}
    </div>
  );
}

function Scale() {
  const v = variantOf();
  if (!v) return null;
  const size = outputSize();
  return (
    <div class="row">
      <label class="col">Scale
        <span class="chips">
          {v.scales.map((k) => (
            <button type="button" class={{ chip: true, on: state.form.scale === k }} attrs={{ title: `${k}x` }}
                    on={{ click: () => { state.form.scale = k; saveForm(); render(); } }}>{`${k}x`}</button>
          ))}
        </span>
      </label>
      {v.noise?.length
        ? <label class="col">Denoise
            <span class="chips">
              {v.noise.map((n) => (
                <button type="button" class={{ chip: true, on: state.form.noise === n }} attrs={{ title: n < 0 ? "no denoise" : `denoise level ${n}` }}
                        on={{ click: () => { state.form.noise = n; saveForm(); render(); } }}>{noiseLabel(n)}</button>
              ))}
            </span>
          </label>
        : null}
      {size ? <span class="hint">{`${state.source?.w}×${state.source?.h} → ${size[0]}×${size[1]}`}</span> : null}
    </div>
  );
}

function Settings() {
  const f = state.form;
  const opts = state.info?.options ?? [];
  const clip = f.mode === "clip";
  return (
    <div class="row">
      {!clip && tiles()
        ? <label class="col">Tile (input pixels)
            <input type="number" attrs={{ min: 32, max: 4096, step: 16, placeholder: "engine default" }} props={{ value: f.tile ?? "" }}
                   on={{ input: (e: Event) => { const x = (e.target as HTMLInputElement).value; f.tile = x === "" ? null : Number(x); saveForm(); } }} />
          </label>
        : null}
      {takesSeed()
        ? <label class="col">Seed
            <span class="seed">
              <input type="number" attrs={{ min: 0, placeholder: "engine default" }} props={{ value: f.seed ?? "" }}
                     on={{ input: (e: Event) => { const x = (e.target as HTMLInputElement).value; f.seed = x === "" ? null : Number(x); saveForm(); } }} />
              <button type="button" class="tbtn" attrs={{ title: "a random seed" }} on={{ click: randomSeed }}>random</button>
            </span>
          </label>
        : null}
      {clip
        ? <label class="col">Encode quality (crf)
            <input type="number" attrs={{ min: 0, max: 40, step: 1 }} props={{ value: f.crf }}
                   on={{ input: (e: Event) => { f.crf = Math.min(40, Math.max(0, Number((e.target as HTMLInputElement).value) || 0)); saveForm(); } }} />
          </label>
        : null}
      {opts.map((o) => (
        <label class="col" attrs={{ title: o.help }}>{o.name}
          <input type="text" attrs={{ placeholder: o.value }} props={{ value: f.options[o.name] ?? "" }}
                 on={{ input: (e: Event) => { f.options[o.name] = (e.target as HTMLInputElement).value; saveForm(); } }} />
          <span class="hint">{o.help}</span>
        </label>
      ))}
    </div>
  );
}

export function Create() {
  const info = state.info;
  const f = state.form;
  const ready = !!info && !info.loading && !!state.source && !state.busy;
  // a card with no variants is not an upscaler (never served this page)
  adoptDefaults();
  const clip = f.mode === "clip";
  const s = state.source;
  return (
    <div class="create">
      <div class="tabs views">
        <button type="button" class={{ tab: true, on: !clip }} on={{ click: () => setMode("image") }}>Picture</button>
        {info?.clips
          ? <button type="button" class={{ tab: true, on: clip }} attrs={{ title: "one stream through the model, the audio copied" }} on={{ click: () => setMode("clip") }}>Clip</button>
          : <button type="button" class={{ tab: true, on: clip }} attrs={{ title: "every frame through the upscaler (ffmpeg decodes and encodes)" }} on={{ click: () => setMode("clip") }}>Clip (frame by frame)</button>}
      </div>
      <Pick accept={clip ? "video/*" : "image/*"} label={clip ? "Choose a clip" : "Choose a picture"} onFile={(file) => void takeFile(file, file.name)} />
      {s
        ? s.kind === "video"
          ? <video class="viewimg" attrs={{ src: s.url, controls: true, muted: true, preload: "metadata" }} />
          : <img class="viewimg small" attrs={{ src: s.url, alt: s.name }} style={{ maxHeight: "240px" }} />
        : <div class="hint">{clip ? "No clip yet: MP4, WebM or MOV." : "No picture yet: PNG, JPEG or WebP."}</div>}
      <Variant />
      <Scale />
      <Settings />
      <div class="row">
        <button type="button" attrs={{ id: "go", disabled: !ready }} on={{ click: () => void run() }}>
          <span class="i" props={{ innerHTML: "&#xf002;" }} /> {state.busy ? "Upscaling…" : clip ? "Upscale the clip" : "Upscale"}
        </button>
        {info?.upscale?.length ? <span class="hint">{`${f.variant} · ${f.scale ?? defaultScale(variantOf() ?? { variant: "", about: "", scales: [] })}x${takesSeed() && f.seed !== null ? ` · seed ${f.seed}` : ""}`}</span> : null}
      </div>
    </div>
  );
}
