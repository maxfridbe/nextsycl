/** The picture and the inputs of a decomposition (the request's fields, docs/api/image-layers.md). */
import { jsx } from "../jsx.js";
import { randomSeed, run, setForm, setNumber, setPicture } from "../actions.js";
import { level, render, state } from "../state.js";

const val = (e: Event): string => (e.target as HTMLInputElement).value;
const checked = (e: Event): boolean => (e.target as HTMLInputElement).checked;

function Picker() {
  return (
    <input class="pick" attrs={{ type: "file", accept: "image/png,image/jpeg,image/webp", "aria-label": "choose a picture" }}
           on={{ change: (e: Event) => {
             const t = e.target as HTMLInputElement;
             if (t.files) void setPicture(t.files);
             t.value = "";
           } }} />
  );
}

export function Settings() {
  const f = state.form;
  const lv = level();
  const ready = !!state.info && !state.info.loading && state.info.layers !== false;
  return (
    <div class="read">
      <label class={{ drop: true, over: state.dragging }}
             on={{
               dragover: (e: DragEvent) => { e.preventDefault(); if (!state.dragging) { state.dragging = true; render(); } },
               dragleave: () => { state.dragging = false; render(); },
               drop: (e: DragEvent) => {
                 e.preventDefault();
                 state.dragging = false;
                 if (e.dataTransfer?.files.length) void setPicture(e.dataTransfer.files);
                 render();
               },
             }}>
        <Picker />
        {lv
          ? <span><img class="thumb" attrs={{ src: lv.input.url, alt: lv.input.name }} /> {lv.input.name} · {lv.input.width}×{lv.input.height} - tap to choose another</span>
          : <span><span class="i" props={{ innerHTML: "&#xf093;" }} /> Tap or click to choose a picture (PNG, JPEG, WebP; transparency is kept), or drop or paste one</span>}
      </label>
      <div class="row">
        <label class="wide">caption
          <textarea attrs={{ placeholder: "what the picture shows - empty: the model describes it itself (auto-caption)", rows: 2, maxlength: 2000 }}
                    props={{ value: f.prompt }} on={{ input: (e: Event) => { state.form.prompt = val(e); } }} />
        </label>
        <label class="wide">negative prompt
          <input attrs={{ type: "text", placeholder: "what not to show (empty: the model's own, a single space)" }} props={{ value: f.negative }}
                 on={{ input: (e: Event) => { state.form.negative = val(e); } }} />
        </label>
      </div>
      <div class="row">
        <label>layers
          <input attrs={{ type: "number", min: 2, max: 10, step: 1 }} props={{ value: String(f.layers) }}
                 on={{ change: (e: Event) => setNumber("layers", Number(val(e)), 2, 10, true) }} />
        </label>
        <label>steps
          <input attrs={{ type: "number", min: 10, max: 100, step: 1 }} props={{ value: String(f.steps) }}
                 on={{ change: (e: Event) => setNumber("steps", Number(val(e)), 10, 100, true) }} />
        </label>
        <label>cfg
          <input attrs={{ type: "number", min: 1, max: 20, step: 0.5 }} props={{ value: String(f.cfg) }}
                 on={{ change: (e: Event) => setNumber("cfg", Number(val(e)), 1, 20, false) }} />
        </label>
        <label>resolution
          <select props={{ value: String(f.resolution) }} on={{ change: (e: Event) => setForm("resolution", val(e) === "1024" ? 1024 : 640) }}>
            <option attrs={{ value: "640" }} props={{ selected: f.resolution === 640 }}>640 (trained size)</option>
            <option attrs={{ value: "1024" }} props={{ selected: f.resolution === 1024 }}>1024</option>
          </select>
        </label>
        <label>seed
          <span class="seedbox">
            <input attrs={{ type: "number", min: 0, step: 1 }} props={{ value: String(f.seed) }}
                   on={{ change: (e: Event) => setNumber("seed", Number(val(e)), 0, 2 ** 31, true) }} />
            <button type="button" class="tbtn" attrs={{ title: "a random seed", "aria-label": "random seed" }} on={{ click: randomSeed }}>random</button>
          </span>
        </label>
      </div>
      <div class="row">
        <label class="inline"><input attrs={{ type: "checkbox" }} props={{ checked: f.cfgNormalize }} on={{ change: (e: Event) => setForm("cfgNormalize", checked(e)) }} /> cfg normalize</label>
        <label class="inline"><input attrs={{ type: "checkbox" }} props={{ checked: f.useEn }} on={{ change: (e: Event) => setForm("useEn", checked(e)) }} /> write the auto-caption in English</label>
        <button type="button" attrs={{ id: "go", disabled: !ready || !lv || state.busy }} on={{ click: () => void run() }}>
          <span class="i" props={{ innerHTML: state.busy ? "&#xf110;" : "&#xf24d;" }} />{state.busy ? "Working…" : "Take apart"}
        </button>
      </div>
    </div>
  );
}
