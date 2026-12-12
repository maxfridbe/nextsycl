/** The strip at the top of a page: the title with the GPU pill (GpuPill, Top), the metric strip (Stats), the request's
 *  progress bar (ProgressBar) and the error box that names the failing step (ErrorBox). Model-agnostic: each takes the
 *  page's state and a few words. */
import { jsx } from "./jsx.js";
import { fmtT, mss } from "./fmt.js";
import type { Gpu, Info, Progress, StepError } from "./types.js";

/** The GPU and what it is doing: name, power, VRAM, temperature */
export function GpuPill(props: { gpu: Gpu | null; busy: boolean }) {
  const g = props.gpu;
  if (!g) return <div class="pill"><span class="dot off" /><span>GPU telemetry…</span></div>;
  const used = Math.round((g.vram_used_mb / Math.max(g.vram_total_mb, 1)) * 100);
  const chip = (k: string, v: string) => <span class="gc"><span class="gk">{k}</span> <b>{v}</b></span>;
  const parts = [
    chip("GPU", g.name.replace("Intel(R) Arc(TM) ", "").replace(" Graphics", "")),
    g.power_w != null ? chip("power", `${Math.round(g.power_w)} W`) : null,
    chip("VRAM", `${(g.vram_used_mb / 1024).toFixed(1)}/${(g.vram_total_mb / 1024).toFixed(0)} GB (${used}%)`),
    g.temp_pkg != null ? chip("temp", `${Math.round(g.temp_pkg)}°C` + (g.temp_vram != null ? ` · mem ${Math.round(g.temp_vram)}°C` : "")) : null,
  ].filter((x) => x != null);
  return (
    <div class="pill gpu" attrs={{ title: g.name }}>
      <span class={{ dot: true, busy: props.busy }} />
      {parts.flatMap((c, i) => (i ? [<span class="sep">|</span>, c] : [c]))}
    </div>
  );
}

/** The page's heading: the model's name and the GPU pill */
export function Top(props: { icon: string; title: string; gpu: Gpu | null; busy: boolean }) {
  return (
    <div class="top">
      <h1><span class="i" props={{ innerHTML: props.icon }} /> {props.title}</h1>
      <GpuPill gpu={props.gpu} busy={props.busy} />
    </div>
  );
}

export interface StatCard {
  icon: string;
  k: string;
  v: string;
  sub: string;
}

/** The metric strip: any cards the page wants (Stats.cards() makes the usual four) */
export function Stats(props: { cards: StatCard[] }) {
  return (
    <div class="stats">
      {props.cards.map((c) => (
        <div class="stat">
          <div class="k"><span class="i dim" props={{ innerHTML: c.icon }} /> {c.k}</div>
          <div class="v">{c.v}</div>
          <div class="s">{c.sub}</div>
        </div>
      ))}
    </div>
  );
}

/** The usual four cards: the engine's state, its defaults, the last made, those made here. `what`: "speech", "song". */
export function usualCards(info: Info | null, progress: Progress | null, made: { seconds: number; took?: number; wh?: number | null }[], what: string,
                           showFlow: boolean): StatCard[] {
  const d = info?.defaults;
  const last = made[0];
  const engine = progress?.busy
    ? ["Running", `${progress.phase ?? ""} ${progress.at ?? 0}/${progress.of ?? "?"}${progress.waiting ? ` · ${progress.waiting} waiting` : ""}`]
    : ["Idle", progress?.waiting ? `${progress.waiting} waiting` : info?.report?.[0] ?? "ready"];
  const wh = made.reduce((a, x) => a + (x.wh ?? 0), 0);
  const sound = made.reduce((a, x) => a + x.seconds, 0);
  return [
    { icon: "&#xf04b;", k: "engine", v: engine[0] ?? "", sub: engine[1] ?? "" },
    { icon: "&#xf013;", k: "defaults", v: d ? mss(d.seconds) : "—",
      sub: d ? `${showFlow ? `${d.steps} steps · cfg ${d.cfg} · ` : ""}up to ${mss(d.max_seconds)} · ${d.rate / 1000} kHz` : "" },
    { icon: "&#xf017;", k: `last ${what}`, v: last ? mss(last.seconds) : "—",
      sub: last ? `made in ${fmtT(last.took ?? 0)}${last.took ? ` (${(last.seconds / last.took).toFixed(2)}×)` : ""}${last.wh != null ? ` · ${last.wh.toFixed(2)} Wh` : ""}` : "nothing yet" },
    { icon: "&#xf001;", k: "made here", v: `${made.length}`, sub: `${mss(sound)} in all${wh ? ` · ${wh.toFixed(1)} Wh` : ""}` },
  ];
}

export interface PhaseSpec {
  /** the phase's name in the server's progress ("prompt", "tokens", "flow", "decode") */
  id: string;
  /** what to say while it runs, from its position */
  say: (at: number, of: number) => string;
  /** a grey remark after the percentage */
  note?: string;
}

/** What the GPU is doing on the request running now: the phase, its bar, seconds. `phases`: this model's, in order -
 *  only those it has are drawn (a speech model without a flow stage has no "flow"). */
export function ProgressBar(props: { progress: Progress | null; busy: boolean; status: string; failed: boolean; phases: PhaseSpec[] }) {
  const p = props.progress;
  const running = props.busy || !!p?.busy;
  if (!running) {
    return (
      <div class="clipprog idle">
        <div class="stage"><span class="i dim" props={{ innerHTML: props.failed ? "&#xf071;" : "&#xf00c;" }} /> {props.status}</div>
      </div>
    );
  }
  const phase = p?.busy ? p.phase ?? "prompt" : "";
  const at = p?.at ?? 0;
  const of = Math.max(p?.of ?? 1, 1);
  const pct = Math.round(100 * Math.min(at / of, 1));
  const secs = p?.busy ? p.seconds ?? 0 : null;
  const spec = props.phases.find((x) => x.id === phase);
  const stage = spec ? spec.say(at, of) : p?.waiting ? `waiting: ${p.waiting} ahead` : "starting";
  const idx = props.phases.findIndex((x) => x.id === phase);
  return (
    <div class="clipprog">
      <div class="bar"><div class="fill" style={{ width: `${Math.max(pct, 2)}%` }} /></div>
      <div class="stage">
        <span class="i" props={{ innerHTML: "&#xf110;" }} /> {stage}{" "}
        <span class="hint">{`${pct}%${secs !== null ? ` · ${fmtT(secs)} elapsed` : ""}${spec?.note ? ` · ${spec.note}` : ""}`}</span>
      </div>
      <div class="phase">{props.phases.map((x, i) => <span class={{ on: i === idx, done: idx > i }}>{x.id}</span>)}</div>
    </div>
  );
}

/** A failure, with the step it happened in ("Failed while speaking (decode): ...") */
export function ErrorBox(props: { error: StepError | null; busy: boolean }) {
  if (!props.error || props.busy) return null;
  return (
    <div class="errbox" attrs={{ role: "alert" }}>
      <b>{`Failed while ${props.error.step}`}</b>
      <pre class="err">{props.error.message}</pre>
    </div>
  );
}
