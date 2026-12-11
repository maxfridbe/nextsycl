/** Page shell (H3's layout): the title and the GPU pill, the metric strip, then the panels in the order they are
 *  used - the pages and the instructions, the reading, the readings made here. */
import { jsx } from "../jsx.js";
import { state } from "../state.js";
import { Spinner } from "./Spinner.js";
import { History } from "./History.js";
import { Panel } from "./Panel.js";
import { Ask } from "./Ask.js";
import { Answers } from "./Answers.js";
import { Stats } from "./Stats.js";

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
    g.temp_pkg != null ? chip("temp", `${Math.round(g.temp_pkg)}°C`) : null,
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
  const answered = state.busy || state.thread.length > 0 || !!state.shown;
  return (
    <div id="app">
      <div class="top">
        <h1><span class="i" props={{ innerHTML: "&#xf075;" }} /> {info ? info.model : "Qwen3-VL describer"}</h1>
        <GpuPill />
      </div>
      {!info ? <Spinner label="Connecting to the model…" /> : info.loading ? <Spinner label="Loading the model…" /> : null}
      <Stats />
      {state.error && !state.busy ? <pre class="err">{state.error}</pre> : null}
      {info && !info.loading && info.reads === false
        ? <pre class="err">{`${info.model} makes pictures; this page asks a describer about them (serve qwen3-vl-4b-instruct or qwen3-vl-8b-instruct)`}</pre> : null}
      <Panel id="ask" icon="&#xf03e;" title="Ask about a picture" hint={state.picture ? state.picture.name : "no picture yet"}>
        <Ask />
      </Panel>
      {answered
        ? <Panel id="answers" icon="&#xf075;" title="Answers" hint={state.busy ? "looking…" : `${state.thread.length} in this page`}><Answers /></Panel>
        : null}
      <Panel id="history" icon="&#xf1da;" title="Earlier answers" hint={`${state.history.length} here, newest first`}>
        <History />
      </Panel>
    </div>
  );
}
