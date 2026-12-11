/** The form: a picture in and the remover's one setting, the hard mask. */
import { jsx } from "../jsx.js";
import { run, setHard, takeFile } from "../actions.js";
import { state } from "../state.js";
import { Pick } from "./Pick.js";

export function Create() {
  const info = state.info;
  const s = state.source;
  const ready = !!info && !info.loading && !!s && !state.busy;
  return (
    <div class="create">
      <Pick accept="image/*" label="Choose a picture" onFile={(file) => void takeFile(file, file.name)} />
      {s ? <img class="viewimg small" attrs={{ src: s.url, alt: s.name }} style={{ maxHeight: "240px" }} /> : <div class="hint">No picture yet: PNG, JPEG or WebP.</div>}
      <div class="row">
        <label class="inline" attrs={{ title: "rembg's post_process_mask: an opening, a blur and a threshold make the mask a hard 0 / 255 (what the platform asked rembg for)" }}>
          <input type="checkbox" props={{ checked: state.form.hard }} on={{ change: (e: Event) => setHard((e.target as HTMLInputElement).checked) }} />
          hard mask (post-processed: 0 or 255, no soft edge)
        </label>
      </div>
      <div class="row">
        <button type="button" attrs={{ id: "go", disabled: !ready }} on={{ click: () => void run() }}>
          <span class="i" props={{ innerHTML: "&#xf0c4;" }} /> {state.busy ? "Cutting out…" : "Remove the background"}
        </button>
        {s ? <span class="hint">{`${s.w}×${s.h}`}</span> : null}
      </div>
    </div>
  );
}
