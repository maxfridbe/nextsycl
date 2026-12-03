/** A model's run statistics (system.stats: its last 100 runs in statistics.db), charted the way its kind reads: llm pp
 *  and tg against the prompt's length, image seconds against megapixels, video seconds a frame by resolution, audio
 *  the real-time factor run by run, 3D the time run by run. Comparing: the graph icon of another model of the same
 *  kind adds it to the open chart as its own series (one chart, a colour a model); a model of another kind starts a
 *  new chart. Outliers (contention in the run's system snapshot, or 2x off the median) are drawn as rings, with the
 *  snapshot in their tooltip. Hand-drawn SVG, no chart library. */
import { jsx } from "../jsx.js";
import { render, rpc, RpcFailed, ui } from "../main.js";
import type { Model, StatsAnswer, StatsRun, Trained } from "../types.js";

/** The series' colours: distinct in both themes */
const PALETTE = ["#06b6d4", "#f59e0b", "#ec4899", "#8b5cf6", "#22c55e", "#ef4444"];

/** The graph icon's click: open this model's chart, add it to the open one (same kind), or take it off again */
export async function openStats(m: Model): Promise<void> {
  const open = ui.stats.models;
  if (open.includes(m.id)) {
    ui.stats.models = open.filter((x) => x !== m.id);
    render();
    return;
  }
  ui.stats.models = open.length && ui.stats.kind === m.kind ? [...open, m.id] : [m.id];
  ui.stats.kind = m.kind;
  ui.stats.data[m.id] = "loading";
  render();
  try {
    ui.stats.data[m.id] = (await rpc("system.stats", { model: m.id, limit: 100 })) as StatsAnswer;
  } catch (e) {
    ui.stats.data[m.id] = e instanceof RpcFailed ? e.words : String(e);
  }
  render();
}

export function closeStats(): void {
  ui.stats.models = [];
  render();
}

/** The graph icon beside a model: only when it has runs kept */
export function StatsIcon(m: Model) {
  if (!m.stats_runs) return null;
  const on = ui.stats.models.includes(m.id);
  const adds = !on && ui.stats.models.length > 0 && ui.stats.kind === m.kind;
  return (
    <button class={{ ghost: true, graph: true, on }} attrs={{
      title: on ? "take it off the chart" : adds ? `add to the chart to compare (${m.stats_runs} runs)` : `its last ${m.stats_runs} runs, charted`,
      "aria-pressed": String(on) }}
      on={{ click: () => void openStats(m) }}>
      <span class="i" props={{ innerHTML: "&#xf080;" }} />{adds ? "+" : ""}
    </button>
  );
}

/** "2048x2048, 1328x1328 · below 4.2 MP worse" */
export function trainedText(t: Trained): string {
  // (an area of whole quarter-MiPx - 4194304 - reads as MiniMax and the guides say it: 4 MP)
  const mp = (p: number) => p % 262144 === 0 ? `${p / 1048576} MP` : `${(p / 1e6).toFixed(p < 1e6 ? 2 : 1)} MP`;
  const what = [...(t.sizes ?? []), ...(t.pixels ?? []).map(mp)].join(", ");
  return `trained at ${what}${t.min_pixels ? ` · below ${mp(t.min_pixels)} worse` : ""}`;
}

const val = (r: StatsRun, key: string): number | null => {
  if (key === "at") return r.at;
  const v = r.metrics[key];
  return typeof v === "number" && isFinite(v) ? v : null;
};

/** Up to six round ticks from 0 (or lo) to hi */
function ticks(lo: number, hi: number): number[] {
  const span = hi - lo || 1;
  const step0 = span / 5;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) ?? step0;
  const out: number[] = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toPrecision(6));
  return out;
}

const fmt = (v: number) => Math.abs(v) >= 1000 ? `${Math.round(v / 100) / 10}k` : Math.abs(v) >= 10 ? String(Math.round(v)) : String(+v.toFixed(2));
const when = (t: number) => { const d = new Date(t * 1000); return `${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })} ${d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}`; };

/** A run's tooltip: its figures, then why it is an outlier and what the box was doing */
function tip(model: string, r: StatsRun): string {
  const figs = Object.entries(r.metrics).filter(([, v]) => typeof v === "number").map(([k, v]) => `${k} ${fmt(v as number)}`).join(" · ");
  const lines = [`${model} · ${r.method} · ${when(r.at)}`, figs];
  if (r.outlier) lines.push(`outlier: ${r.why.join("; ")}`);
  const s = r.system as { jobs?: { running?: { model: string }[]; queued?: number }; loaded?: string[]; gpus?: { gpu: number; busy_pct?: number; vram_used_mb?: number }[]; mem_avail_mb?: number; load?: number[] } | null;
  if (s) {
    lines.push(`at the run: ${s.jobs?.running?.length ?? 0} other job(s) running, ${s.jobs?.queued ?? 0} queued; loaded ${(s.loaded ?? []).join(", ") || "nothing else"}`);
    lines.push((s.gpus ?? []).map((g) => `GPU ${g.gpu} ${g.busy_pct ?? "?"}% busy, ${((g.vram_used_mb ?? 0) / 1024).toFixed(1)} GiB`).join(" · ") +
      ` · RAM free ${((s.mem_avail_mb ?? 0) / 1024).toFixed(1)} GiB · load ${s.load?.[0] ?? "?"}`);
  } else {
    lines.push("no sample of the box at its time");
  }
  return lines.join("\n");
}

/** One chart: x against one y axis, a series a model */
function Chart(models: { id: string; color: string; a: StatsAnswer }[], yi: number) {
  const first = models[0]!.a.chart;
  const x = first.x, y = first.y[yi]!;
  const pts = models.flatMap((m) => m.a.runs.map((r) => ({ m, r, x: val(r, x.key), y: val(r, y.key) })).filter((p) => p.x != null && p.y != null)) as
    { m: { id: string; color: string }; r: StatsRun; x: number; y: number }[];
  const W = 720, H = 260, L = 52, R = 14, T = 12, B = 34;
  if (!pts.length) return <div class="hint">no run has {y.label} and {x.label} yet</div>;
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const time = x.key === "at";
  let x0 = time ? Math.min(...xs) : 0, x1 = Math.max(...xs);
  if (x1 <= x0) { x1 = x0 + (time ? 60 : 1); }
  if (time) { const pad = (x1 - x0) * 0.04; x0 -= pad; x1 += pad; } else x1 *= 1.05;
  const y1 = Math.max(...ys) * 1.1 || 1;
  const sx = (v: number) => L + ((v - x0) / (x1 - x0)) * (W - L - R);
  const sy = (v: number) => T + (1 - v / y1) * (H - T - B);
  const xt = time ? [x0 + (x1 - x0) * 0.1, x0 + (x1 - x0) * 0.5, x0 + (x1 - x0) * 0.9] : ticks(0, x1);
  return (
    <svg class="chart" attrs={{ viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${y.label} against ${x.label}` }}>
      {ticks(0, y1).map((t) => [
        <line class="grid" attrs={{ x1: L, x2: W - R, y1: sy(t), y2: sy(t) }} />,
        <text class="ax" attrs={{ x: L - 6, y: sy(t) + 4, "text-anchor": "end" }}>{fmt(t)}</text>,
      ])}
      {xt.map((t) => <text class="ax" attrs={{ x: sx(t), y: H - B + 16, "text-anchor": "middle" }}>{time ? when(t) : fmt(t)}</text>)}
      <line class="axis" attrs={{ x1: L, x2: W - R, y1: H - B, y2: H - B }} />
      <line class="axis" attrs={{ x1: L, x2: L, y1: T, y2: H - B }} />
      <text class="ax lbl" attrs={{ x: (L + W - R) / 2, y: H - 3, "text-anchor": "middle" }}>{`${x.label}${time ? "" : ` (${x.unit})`}`}</text>
      <text class="ax lbl" attrs={{ x: 12, y: (T + H - B) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(T + H - B) / 2})` }}>{`${y.label} (${y.unit})`}</text>
      {pts.map((p) => (
        <circle class={{ pt: true, out: p.r.outlier }} attrs={{ cx: sx(p.x), cy: sy(p.y), r: p.r.outlier ? 5 : 3.5 }}
          style={p.r.outlier ? { stroke: p.m.color } : { fill: p.m.color }}>
          <title>{tip(p.m.id, p.r)}</title>
        </circle>
      ))}
    </svg>
  );
}

/** The open chart: a legend (a model a colour, each with its × off), one chart a y axis (llm: pp and tg) */
export function StatsPanel() {
  const ids = ui.stats.models;
  if (!ids.length) return null;
  const loaded = ids.map((id, i) => ({ id, color: PALETTE[i % PALETTE.length]!, d: ui.stats.data[id] }));
  const ready = loaded.filter((m) => m.d && typeof m.d === "object").map((m) => ({ id: m.id, color: m.color, a: m.d as StatsAnswer }));
  const chart = ready[0]?.a.chart;
  const better = chart?.better === "higher" ? "higher is better" : "lower is better";
  return (
    <div class="statsdlg" attrs={{ role: "dialog", "aria-label": "run statistics" }}>
      <div class="phead"><span class="i" props={{ innerHTML: "&#xf080;" }} /><span class="ptitle">Runs</span>
        <span class="hint">{chart ? `${chart.title} · ${better} · ` : ""}the last 100 runs a model · rings: outliers (hover one) · the graph icon of another {ui.stats.kind === "llm" ? "chat" : ui.stats.kind} model adds it here</span>
        <button class="ghost small close" attrs={{ title: "close" }} on={{ click: closeStats }}>&times;</button></div>
      <div class="pbody">
        <div class="legend">
          {loaded.map((m) => (
            <span class="lg">
              <span class="sw" style={{ background: m.color }} />{m.id}
              <span class="hint">{m.d === "loading" ? " loading…" : typeof m.d === "string" ? ` ${m.d}` : m.d ? ` ${m.d.runs.length} runs, ${m.d.runs.filter((r) => r.outlier).length} outliers` : ""}</span>
              <button class="ghost small" attrs={{ title: "take it off the chart" }} on={{ click: () => { ui.stats.models = ui.stats.models.filter((x) => x !== m.id); render(); } }}>&times;</button>
            </span>
          ))}
        </div>
        {chart ? chart.y.map((_, yi) => Chart(ready, yi)) : null}
      </div>
    </div>
  );
}
