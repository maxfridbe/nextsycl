/** The page shell: the title and the GPU pill, the convert panel, its progress, what this model made. */
import { jsx } from "../jsx.js";
import { state } from "../state.js";
import { Convert } from "./Convert.js";
import { History } from "./History.js";
import { Panel } from "./Panel.js";
import { Progress } from "./Progress.js";
import { Spinner } from "./Spinner.js";

function GpuPill() {
  const g = state.gpu;
  if (!g) return <div class="pill"><span class="dot off" /><span>GPU telemetry…</span></div>;
  const used = Math.round((g.vram_used_mb / Math.max(g.vram_total_mb, 1)) * 100);
  const busy = !!state.progress?.busy;
  const chip = (k: string, v: string) => <span class="gc"><span class="gk">{k}</span> <b>{v}</b></span>;
  const parts = [
    chip("GPU", g.name.replace("Intel(R) Arc(TM) ", "").replace(" Graphics", "")),
    g.power_w != null ? chip("power", `${Math.round(g.power_w)} W`) : null,
    chip("VRAM", `${(g.vram_used_mb / 1024).toFixed(1)}/${(g.vram_total_mb / 1024).toFixed(0)} GB (${used}%)`),
  ].filter((x) => x != null);
  return (
    <div class="pill gpu" attrs={{ title: g.name }}>
      <span class={{ dot: true, busy }} />
      {parts.flatMap((c, i) => (i ? [<span class="sep">|</span>, c] : [c]))}
    </div>
  );
}

export function App() {
  const info = state.info;
  return (
    <div id="app">
      <div class="top">
        <h1><span class="i" props={{ innerHTML: "&#xf130;" }} /> {info ? info.model : "cosyvoice3-vc"}</h1>
        <GpuPill />
      </div>
      {!info ? <Spinner label="Connecting to the model…" /> : null}
      {state.error && !state.busy ? <pre class="err">{state.error}</pre> : null}
      <Panel id="convert" icon="&#xf0ec;" title="Convert" hint="a spoken recording in another voice">
        <Convert />
      </Panel>
      <Progress />
      <Panel id="made" icon="&#xf1da;" title="Converted" hint="made by this model here, newest first">
        <History />
      </Panel>
    </div>
  );
}
