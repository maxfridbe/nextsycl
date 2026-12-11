/** The form: a picture in. A depth model has no other setting. */
import { jsx } from "../jsx.js";
import { run, takeFile } from "../actions.js";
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
        <button type="button" attrs={{ id: "go", disabled: !ready }} on={{ click: () => void run() }}>
          <span class="i" props={{ innerHTML: "&#xf002;" }} /> {state.busy ? "Estimating…" : "Estimate the depth"}
        </button>
        {s ? <span class="hint">{`${s.w}×${s.h}`}</span> : null}
      </div>
    </div>
  );
}
