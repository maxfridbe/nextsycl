/** The picture (dropped, chosen, photographed or pasted - one at a time), the question (chips fill it in; empty is the model's own "describe"),
 *  an optional system turn, and the few settings the describer takes. */
import { jsx } from "../jsx.js";
import { ask, setForm, setPicture } from "../actions.js";
import { QUESTIONS, render, state } from "../state.js";
import { clamp } from "../util.js";

/** A file input inside a label: a tap on the label opens the phone's picker (or camera) natively */
function Picker(props: { camera?: boolean }) {
  return (
    <input
      class="pick"
      attrs={{ type: "file", accept: "image/png,image/jpeg,image/webp", ...(props.camera ? { capture: "environment" } : {}) }}
      on={{
        change: (e: Event) => {
          const t = e.target as HTMLInputElement;
          if (t.files) void setPicture(t.files);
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
            if (e.dataTransfer?.files.length) void setPicture(e.dataTransfer.files);
            render();
          },
        }}
      >
        <Picker />
        {state.picture
          ? <span><img class="thumb" attrs={{ src: state.picture.url, alt: state.picture.name }} /> {state.picture.name} · {state.picture.width}×{state.picture.height} - tap to choose another</span>
          : <span><span class="i" props={{ innerHTML: "&#xf093;" }} /> Tap or click to choose a picture (PNG, JPEG, WebP), or drop or paste one</span>}
      </label>
      <label class="tbtn camera"><Picker camera={true} /><span class="i" props={{ innerHTML: "&#xf030;" }} /> Take a photo</label>
    </div>
  );
}

export function Ask() {
  const f = state.form;
  const ready = !!state.info && !state.info.loading && state.info.reads !== false;
  return (
    <div class="read">
      <Drop />
      <div class="row">
        <div class="chips">
          {QUESTIONS.map(([title, q]) => (
            <button type="button" class={{ chip: true, on: f.question.trim() === q }} attrs={{ title: q }} on={{ click: () => setForm("question", q) }}>{title}</button>
          ))}
        </div>
      </div>
      <textarea attrs={{ placeholder: "Ask about the picture - or leave empty to have it described in detail" }} props={{ value: f.question }}
                on={{ input: (e: Event) => setForm("question", (e.target as HTMLTextAreaElement).value) }} />
      <div class="row">
        <button type="button" class="tbtn" on={{ click: () => { state.showSystem = !state.showSystem; render(); } }}>{state.showSystem ? "hide the system prompt" : f.system.trim() ? "system prompt (set)" : "system prompt"}</button>
        <span class="hint">It looks at one picture at a time, fitted to about 1 megapixel on a 32-pixel grid (up to 4), writes without thinking and keeps no cache: every question reads the picture anew.</span>
      </div>
      {state.showSystem
        ? <textarea attrs={{ placeholder: "An optional system turn, e.g. \"You write prompts for an image model. Reply with the prompt only.\"" }} props={{ value: f.system }}
                    on={{ input: (e: Event) => setForm("system", (e.target as HTMLTextAreaElement).value) }} />
        : null}
      <div class="row">
        <label>max tokens
          <input attrs={{ type: "number", min: 16, max: 4096, step: 16 }} props={{ value: String(f.maxTokens) }}
                 on={{ change: (e: Event) => setForm("maxTokens", clamp(Number((e.target as HTMLInputElement).value) || 512, 16, 4096)) }} />
        </label>
        <label>temperature
          <input attrs={{ type: "number", min: 0, max: 2, step: 0.1 }} props={{ value: String(f.temperature) }}
                 on={{ change: (e: Event) => setForm("temperature", clamp(Number((e.target as HTMLInputElement).value) || 0, 0, 2)) }} />
        </label>
        <label>seed
          <input attrs={{ type: "number", min: 0, step: 1 }} props={{ value: String(f.seed) }}
                 on={{ change: (e: Event) => setForm("seed", Math.max(0, Math.floor(Number((e.target as HTMLInputElement).value) || 0))) }} />
        </label>
        <button type="button" attrs={{ id: "go", disabled: !ready || !state.picture || state.busy }} on={{ click: () => void ask() }}>
          <span class="i" props={{ innerHTML: state.busy ? "&#xf110;" : "&#xf075;" }} />
          {state.busy ? "Looking…" : f.question.trim() ? "Ask" : "Describe"}
        </button>
      </div>
    </div>
  );
}
