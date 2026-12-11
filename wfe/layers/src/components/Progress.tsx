/** What the GPU is doing on the run: stage, bar, step counter, seconds (the image page's bar). Cancel is the button beside it. */
import { jsx } from "../jsx.js";
import { stop } from "../actions.js";
import { state } from "../state.js";
import { fmtT } from "../util.js";

export function Progress() {
  const p = state.progress;
  if (!state.busy) return null;
  const of = p?.of ?? state.form.steps;
  const at = p?.busy ? p.at ?? 0 : 0;
  const pct = Math.round(3 + 97 * (of ? at / of : 0));
  const stage = p?.loading
    ? "loading the model"
    : at ? `denoising: step ${at}/${of}`
    : p?.busy ? "reading the picture (and captioning it when no caption is given)"
    : p?.waiting ? `waiting: ${p.waiting} ahead` : "starting";
  const secs = p?.busy ? p.seconds ?? 0 : state.started ? (Date.now() - state.started) / 1000 : 0;
  const perStep = at && secs ? secs / at : null;
  const left = perStep && of ? perStep * (of - at) : null;
  return (
    <div class="clipprog" attrs={{ role: "progressbar", "aria-valuemin": 0, "aria-valuemax": of, "aria-valuenow": at, "aria-label": "denoising steps" }}>
      <div class="bar"><div class="fill" style={{ width: `${pct}%` }} /></div>
      <div class="stage">
        <span class="i" props={{ innerHTML: "&#xf110;" }} /> {stage}{" "}
        <span class="hint">{`${pct}% · ${fmtT(secs)} elapsed${perStep ? ` · ${perStep.toFixed(2)} s/step` : ""}${left ? ` · ${fmtT(left)} left` : ""}`}</span>
        {" "}<button type="button" class="tbtn" on={{ click: () => void stop() }}>Cancel</button>
      </div>
    </div>
  );
}
