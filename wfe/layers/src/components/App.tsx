/** Page shell (the svg page's layout): the title and the GPU pill, the metric strip, then the panels in the order they are
 *  used - the picture and its settings, the progress, the layers. */
import { jsx } from "../jsx.js";
import { level, state } from "../state.js";
import { fmtT } from "../util.js";
import { History, Viewer } from "./History.js";
import { Panel } from "./Panel.js";
import { Progress } from "./Progress.js";
import { Results } from "./Results.js";
import { Settings } from "./Settings.js";
import { Spinner } from "./Spinner.js";

function GpuPill() {
  const g = state.gpu;
  if (!g) return <div class="pill"><span class="dot off" /><span>GPU telemetry…</span></div>;
  const used = Math.round((g.vram_used_mb / Math.max(g.vram_total_mb, 1)) * 100);
  const chip = (k: string, v: string) => <span class="gc"><span class="gk">{k}</span> <b>{v}</b></span>;
  const parts = [
    chip("GPU", g.name.replace("Intel(R) Arc(TM) ", "").replace(" Graphics", "")),
    g.power_w != null ? chip("power", `${Math.round(g.power_w)} W`) : null,
    chip("VRAM", `${(g.vram_used_mb / 1024).toFixed(1)}/${(g.vram_total_mb / 1024).toFixed(0)} GB (${used}%)`),
    g.temp_pkg != null ? chip("temp", `${Math.round(g.temp_pkg)}°C`) : null,
  ].filter((x) => x != null);
  return (
    <div class="pill gpu" attrs={{ title: g.name }}>
      <span class={{ dot: true, busy: !!state.progress?.busy }} />
      {parts.flatMap((c, i) => (i ? [<span class="sep">|</span>, c] : [c]))}
    </div>
  );
}

const card = (icon: string, k: string, v: string, sub: string) => (
  <div class="stat">
    <div class="k"><span class="i dim" props={{ innerHTML: icon }} /> {k}</div>
    <div class="v">{v}</div>
    <div class="s">{sub}</div>
  </div>
);

function Stats() {
  const p = state.progress;
  const r = level()?.result;
  const live = state.busy && !!p?.busy && !!p.at;
  return (
    <div class="stats">
      {card("&#xf04b;", "engine", state.info?.loading ? "Loading" : state.busy ? "Working" : "Idle", live ? `step ${p?.at}/${p?.of}` : "ready")}
      {card("&#xf017;", "last run", r ? fmtT(r.seconds) : "—", r ? `${r.steps} steps · seed ${r.seed}` : "nothing yet")}
      {card("&#xf24d;", "layers", r ? String(r.layers.length) : "—", r ? `${r.width}×${r.height}` : "")}
      {card("&#xf03e;", "levels", String(state.trail.length), "in this page")}
    </div>
  );
}

export function App() {
  const info = state.info;
  const lv = level();
  return (
    <div id="app">
      <div class="top">
        <h1><span class="i" props={{ innerHTML: "&#xf24d;" }} /> {info ? info.model : "nextsycl layers"}</h1>
        <GpuPill />
      </div>
      {!info ? <Spinner label="Connecting to the model…" /> : info.loading ? <Spinner label="Loading the model…" /> : null}
      <Stats />
      {state.error && !state.busy ? <pre class="err" attrs={{ role: "alert" }}>{state.error}</pre> : null}
      {info && !info.loading && info.layers === false ? <pre class="err">{`${info.model} does not take pictures apart into layers; this page does (serve qwen-image-layered)`}</pre> : null}
      <Panel id="picture" icon="&#xf03e;" title="Picture" hint={lv ? lv.input.name : "none yet"}><Settings /></Panel>
      <Progress />
      {lv?.result
        ? <Panel id="layers" icon="&#xf24d;" title="Layers" hint={`${lv.result.layers.length} layers`}><Results /></Panel>
        : null}
      <History />
      <Viewer />
    </div>
  );
}
