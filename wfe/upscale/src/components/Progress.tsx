/** What the GPU is doing on the request running now: stage, bar, seconds. `unit` names what `at` counts (tiles, frames, steps). */
import { jsx } from "../jsx.js";
import { state } from "../state.js";
import { fmtT } from "../util.js";

export function Progress(props: { what: string }) {
  const p = state.progress;
  const running = state.busy || !!p?.busy;
  if (!running) {
    return (
      <div class="clipprog idle">
        <div class="stage">
          <span class="i dim" props={{ innerHTML: state.error ? "&#xf071;" : "&#xf00c;" }} /> {state.status}
        </div>
      </div>
    );
  }
  const of = p?.of ?? 0;
  const at = p?.at ?? 0;
  const frac = of ? at / of : 0;
  const pct = p?.loading ? 3 : Math.round(3 + 97 * frac);
  const unit = p?.phase ?? "";
  const stage = p?.loading
    ? "loading the model"
    : p?.busy && of ? `${props.what}${unit ? ` · ${unit}` : ""} ${at}/${of}` : p?.waiting ? `waiting: ${p.waiting} ahead` : "starting";
  const secs = p?.busy ? p.seconds ?? 0 : null;
  const left = secs && at && of ? (secs / at) * (of - at) : null;
  return (
    <div class="clipprog">
      <div class="bar"><div class="fill" style={{ width: `${pct}%` }} /></div>
      <div class="stage">
        <span class="i" props={{ innerHTML: "&#xf110;" }} /> {stage}{" "}
        <span class="hint">{`${pct}%${secs !== null ? ` · ${fmtT(secs)} elapsed` : ""}${left ? ` · ${fmtT(left)} left` : ""}`}</span>
      </div>
    </div>
  );
}
