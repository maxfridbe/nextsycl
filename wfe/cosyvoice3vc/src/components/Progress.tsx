/** What the GPU is doing on the request running now: the converter's phase and its bar. */
import { jsx } from "../jsx.js";
import { state } from "../state.js";
import { fmtT } from "../util.js";

export function Progress() {
  const p = state.progress;
  const running = state.busy || !!p?.busy;
  if (!running) {
    return (
      <div class="clipprog idle">
        <div class="stage"><span class="i dim" props={{ innerHTML: state.error ? "&#xf071;" : "&#xf00c;" }} /> {state.status}</div>
      </div>
    );
  }
  const at = p?.at ?? 0;
  const of = Math.max(p?.of ?? 1, 1);
  const pct = Math.min(Math.round((100 * at) / of), 100);
  const stage = p?.waiting ? `waiting: ${p.waiting} ahead` : p?.busy && p.phase ? `${p.phase}: ${at}/${of}` : "starting";
  const secs = p?.busy ? p.seconds ?? 0 : null;
  return (
    <div class="clipprog">
      <div class="bar"><div class="fill" style={{ width: `${Math.max(pct, 2)}%` }} /></div>
      <div class="stage">
        <span class="i" props={{ innerHTML: "&#xf110;" }} /> {stage}{" "}
        <span class="hint">{`${pct}%${secs !== null ? ` · ${fmtT(secs)} elapsed` : ""}`}</span>
      </div>
    </div>
  );
}
