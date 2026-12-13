/** The page every 3D model has around its own controls: the title with the GPU pill, the metric strip, an error that names its
 *  step, the Create panel (the page's controls go in it), the request's progress, the viewer, and what this model made (a page
 *  at a time: kit/More). A model's App() is `<Shell ...>its controls</Shell>`. */
import { jsx } from "./jsx.js";
import { More } from "../kit/More.js";
import { Panel } from "../kit/Panel.js";
import { Spinner } from "../kit/Spinner.js";
import { ErrorBox, ProgressBar, Stats, Top } from "../kit/Status.js";
import { GoRow } from "../kit/Fields.js";
import { fmtT, kilo } from "./fmt.js";
import { Stage } from "./Stage.js";
import type { StatCard, PhaseSpec } from "../kit/Status.js";
import type { VNode } from "../vendor/snabbdom/vnode.js";
import type { Page3d } from "./page3d.js";
import type { Made } from "./types.js";

/** One phase of a request, worded: "shape" -> "shaping: step 3/12" */
export const phase = (id: string, text: string, note?: string): PhaseSpec => ({ id, say: (at, of) => `${text}: ${at}/${of}`, ...(note ? { note } : {}) });

/** What a result is, in a few words ("120k tris · textured · 41s") */
export function brief(m: Made): string {
  const size = m.kind === "splats" ? `${kilo(m.gaussians)} splats` : `${kilo(m.triangles)} tris`;
  return [size, m.textured ? "tex" : "", m.rigged ? `${m.rigged} bones` : "", m.animated ? `${m.animated} fr` : "", m.took ? fmtT(m.took) : ""].filter(Boolean).join(" · ");
}

export function cards3d(page: Page3d<object>, defaults: [string, string]): StatCard[] {
  const p = page.progress;
  const last = page.history[0];
  const wh = page.history.reduce((a, x) => a + (x.wh ?? 0), 0);
  const engine = p?.busy
    ? ["Running", `${p.phase ?? ""} ${p.at ?? 0}/${p.of ?? "?"}${p.waiting ? ` · ${p.waiting} waiting` : ""}`]
    : ["Idle", p?.waiting ? `${p.waiting} waiting` : page.info?.report?.[0] ?? "ready"];
  return [
    { icon: "&#xf04b;", k: "engine", v: engine[0] ?? "", sub: engine[1] ?? "" },
    { icon: "&#xf013;", k: "defaults", v: defaults[0], sub: defaults[1] },
    { icon: "&#xf017;", k: "last made", v: last ? brief(last).split(" · ")[0] ?? "" : "—",
      sub: last ? `${last.took ? `in ${fmtT(last.took)}` : ""}${last.wh != null ? ` · ${last.wh.toFixed(2)} Wh` : ""}` : "nothing yet" },
    { icon: "&#xf1b2;", k: "made here", v: `${page.history.length}`, sub: wh ? `${wh.toFixed(1)} Wh in all` : "by this model" },
  ];
}

export interface ShellProps {
  page: Page3d<object>;
  title: string;
  /** a few words after "Create": what the model makes */
  what: string;
  /** the defaults card: its big word and a line under it */
  defaults: [string, string];
  phases: PhaseSpec[];
  /** what the viewer says before anything is made */
  empty: string;
  /** a line under each result in the history (the model's own settings) */
  detail?: (m: Made) => string;
  /** the Go button: label, busy label, icon, and what is missing (none: ready) */
  go: { label: string; busy: string; icon: string; missing: string | null; run: () => void };
  children?: VNode | null | (VNode | null)[];
}

export function Shell(props: ShellProps) {
  const page = props.page;
  const running = !!page.progress?.busy;
  const kids = props.children === undefined ? [] : Array.isArray(props.children) ? props.children : [props.children];
  return (
    <div id="app">
      <Top icon="&#xf1b2;" title={page.info?.model ?? props.title} gpu={page.gpu} busy={running} />
      <Stats cards={cards3d(page, props.defaults)} />
      <ErrorBox error={page.error} busy={page.busy} />
      {!page.info ? <Spinner label="Connecting to the model…" /> : null}
      <Panel page={page} id="create" icon="&#xf040;" title="Create" hint={props.what}>
        <div class="create">
          {kids}
          <GoRow label={props.go.label} busyLabel={props.go.busy} icon={props.go.icon} disabled={!page.info || props.go.missing !== null} busy={page.busy} running={running}
                 onGo={props.go.run} onCancel={() => void page.cancel()} />
          {props.go.missing && !page.busy ? <div class="hint">{props.go.missing}</div> : null}
        </div>
      </Panel>
      <ProgressBar progress={page.progress} busy={page.busy} status={page.status} failed={!!page.error} phases={props.phases} />
      <Panel page={page} id="view" icon="&#xf06e;" title="View" hint={page.shown?.url.split("/").pop() ?? ""}>
        <Stage page={page} empty={props.empty} />
      </Panel>
      <Panel page={page} id="made" icon="&#xf1da;" title={`Made by ${page.info?.model ?? "this model"}`} hint="newest first">
        <History3d page={page} {...(props.detail ? { detail: props.detail } : {})} />
      </Panel>
    </div>
  );
}

/** What this model made, newest first, a page at a time; a click shows one in the viewer */
export function History3d(props: { page: Page3d<object>; detail?: (m: Made) => string }) {
  const page = props.page;
  if (!page.historyLoaded) return <Spinner label="Loading what was made…" />;
  if (!page.history.length) return <div class="hint">none yet</div>;
  return (
    <More items={page.history} name="made3d" step={12} cls="grid3d" each={(m) => (
      <div class={{ card3d: true, on: page.shown?.url === m.url }} on={{ click: () => page.show(m) }} attrs={{ title: m.prompt ?? m.url }}>
        {m.picture ? <img attrs={{ src: m.picture, loading: "lazy", alt: "" }} /> : <div class="noimg"><span class="i" props={{ innerHTML: "&#xf1b2;" }} /></div>}
        <div class="meta"><b>{brief(m).split(" · ")[0]}</b><span>{brief(m).split(" · ").slice(1).join(" · ")}</span></div>
        {props.detail ? <div class="meta"><span>{props.detail(m)}</span></div> : null}
        {m.prompt ? <div class="meta"><span class="clip">{m.prompt}</span></div> : null}
        <div class="meta">
          <a class="tbtn" attrs={{ href: m.url, download: m.url.split("/").pop() ?? "result", title: "download" }} on={{ click: (e: Event) => e.stopPropagation() }}>
            <span class="i" props={{ innerHTML: "&#xf019;" }} />{m.kind === "splats" ? "PLY" : "GLB"}
          </a>
          {m.seed !== undefined ? <span>{`seed ${m.seed}`}</span> : null}
        </div>
      </div>
    )} />
  );
}
