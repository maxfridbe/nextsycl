/** The page: the host strip and the tabs - Status (the GPUs with what holds them and what is vouched for them, the
 *  models by kind with enable / pin, the front ends, the actions' output) and API. */
import { jsx } from "../jsx.js";
import { act, autoPull, copy, maintenance, render, rpc, RpcFailed, setTab, toggleKind, toggleRsvp, toggleSummary, ui } from "../main.js";
import { client } from "../gen/nextsycl.js";
import type { Archived, Available, Card, Model, Proc, Service } from "../types.js";
import { Api } from "./Api.js";
import { Describe } from "./Describe.js";
import { ConfigView } from "./Config.js";
import { DrivesPanel, ModelDisk } from "./Drives.js";
import { Spinner } from "./Spinner.js";
import { Above, passes, SortPick, sorted, TagBar } from "./Sort.js";
import { StatsIcon, StatsPanel, trainedText } from "./Stats.js";

const gib = (mb: number) => (mb / 1024).toFixed(1);
const short = (n: string) => n.replace("Intel(R) Arc(TM) ", "").replace(" Graphics", "");
/** a link to a service on this box, as the browser reaches it */
const at = (port: number, path = "/") => `${location.protocol}//${location.hostname}:${port}${path}`;

const COLORS: Record<string, string> = { llm: "#06b6d4", image: "#f59e0b", video: "#ec4899", audio: "#8b5cf6", model3d: "#22c55e" };
const color = (k?: string) => COLORS[k ?? ""] ?? "#64748b";
const KINDS: { kind: Model["kind"]; title: string; icon: string }[] = [
  { kind: "llm", title: "Chat", icon: "&#xf086;" },
  { kind: "image", title: "Images", icon: "&#xf03e;" },
  { kind: "audio", title: "Audio", icon: "&#xf001;" },
  { kind: "video", title: "Video", icon: "&#xf03d;" },
  { kind: "model3d", title: "3D", icon: "&#xf1b2;" },
];

/** A vouched figure: the weights, then the headroom - the working memory it needs to run without erroring (KV for its
 *  context, arenas, a song's or an image's activations) - in parentheses with its swatch: the model's color, its
 *  stripes the other way (as in the card's vouch bar) */
function Alloc(mb: number, headroom: number, kind: string, given: boolean, unit = " GiB") {
  const h = Math.min(headroom, mb);
  const title = h > 0
    ? `${gib(mb)} GiB vouched: ${gib(mb - h)} for its weights + ${gib(h)} headroom (${given ? "from its model card" : "estimate: vouched less its files"})`
    : `${gib(mb)} GiB vouched (no headroom known apart: its files do not all sit on the card)`;
  return (
    <span attrs={{ title }}>{gib(mb - h)}{unit}{h > 0
      ? <span class="hr"> (+<span class="sw hatch rev" style={{ "--c": color(kind) } as Record<string, string>} />{gib(h)}{unit} headroom)</span>
      : null}</span>
  );
}

function procName(p: Proc): string {
  if (p.program !== "nextsycl") return p.program;
  return [p.kind, p.command, p.model].filter((x) => x).join(" ");
}

/** Where a category sits in every list: chat, images, audio, video, 3D, then the rest. */
const kindRank = (k: string) => { const i = KINDS.findIndex((x) => x.kind === k); return i < 0 ? KINDS.length : i; };

/** One line of a card's allocations: a model and the job it is making, what it holds now and what it is vouched for. */
interface AllocRow {
  key: string;
  kind: string;
  name: string;
  /** the job a running process is making: its title (else its label), and the label beside it */
  job: string;
  jobLabel: string;
  state: string;
  /** memory the model's processes hold now */
  held: number;
  /** what it is vouched for on this card, and the headroom of that */
  vouched: number;
  headroom: number;
  headroomGiven: boolean;
  /** false: an alternative of a group that runs one at a time, left out of the vouched total */
  counted: boolean;
  of?: number | null;
  measured: boolean;
  port?: string | null;
  tip: string;
  /** this card's copy: "loaded X ago · last request Y ago · unloads in Z" (none: not loaded here) */
  times?: string | null;
  /** the served copy this line is (what its × unloads); none for a process that is not one - a GPU run, a bench */
  copy?: { model: Model; gpu: number; busy: boolean } | null;
}

type Instance = NonNullable<Model["instances"]>[number];

/** A model's served copy on card `g` (its instance there, or one spanning it); none when it has no copy there */
function copyOn(model: string, g: number): { m: Model; i: Instance } | null {
  const m = (ui.state?.models ?? []).find((x) => x.id === model);
  const i = (m?.instances ?? []).find((x) => x.gpu === g || (x.gpus ?? []).includes(g));
  return m && i ? { m, i } : null;
}

/** A model's copy on card `g`: its times as words; none when not loaded there */
function cardTimes(model: string, g: number): string | null {
  const c = copyOn(model, g);
  return c ? timesText(c.i) : null;
}

/** Whether process `p` is the served copy `c` (its server's port when it has one: a process of the same file without
 *  it - a bench or run under the GPU lock - is not) */
const isCopy = (p: Proc, c: { i: Instance } | null) => !!c && (c.i.port == null || p.port === String(c.i.port));

/** The × of a card's line: system.unload with force_when_idle, of that card's copy - refused while the model answers
 *  a request, runs a job or loads (409 busy, nothing stopped); idle, unloaded at once, over its pin and hold */
async function unloadIdle(model: string, gpu: number): Promise<void> {
  const key = `${model}@${gpu}`;
  ui.unloading[key] = null;
  render();
  let said: { said: string | null; bad: boolean };
  try {
    const r = (await client(rpc)["system.unload"]({ model, force_when_idle: true, gpu })) as { was_loaded?: boolean; unpinned?: boolean; hold_ended?: boolean };
    const also = [r.unpinned ? "unpinned" : "", r.hold_ended ? "its hold ended" : ""].filter((x) => x).join(", ");
    said = { said: r.was_loaded === false ? "not loaded here" : `unloaded${also ? ` (${also})` : ""}`, bad: false };
  } catch (e) {
    said = { said: e instanceof RpcFailed ? e.words : String(e), bad: true };
  }
  ui.unloading[key] = said;
  render();
  setTimeout(() => { if (ui.unloading[key] === said) { delete ui.unloading[key]; render(); } }, 8000);
}

/** The card's processes and the memory vouched for it as one list, a line a model: the lines with a job on top (next to
 *  the model that makes it), then by category (chat, images, audio, video, 3D), then the larger first. */
function allocRows(c: Card): AllocRow[] {
  const rows: AllocRow[] = [];
  const used = new Set<Proc>();
  for (const v of c.vouched) {
    // the model's served copy here, and its processes: one of the same file that is not it (a bench on another card,
    // under the GPU lock) gets a line of its own below, with no ×
    const here = copyOn(v.model, c.index);
    const mine = c.procs.filter((p) => p.model_id === v.model && !used.has(p) && ["loaded", "busy"].includes(v.state) && isCopy(p, here));
    mine.forEach((p) => used.add(p));
    const job = mine.find((p) => p.job_title || p.job_label);
    rows.push({
      key: `v:${v.model}`, kind: v.kind, name: v.model, job: job?.job_title || job?.job_label || "", jobLabel: job?.job_title ? job.job_label ?? "" : "",
      state: v.state, held: mine.reduce((n, p) => n + p.vram_mb, 0), vouched: v.mb, headroom: Math.min(v.headroom_mb ?? 0, v.mb),
      headroomGiven: v.headroom_given, counted: v.counted, of: v.of, measured: v.measured, port: mine[0]?.port ?? null,
      tip: mine.map((p) => p.args ?? `pid ${p.pid}`).join("\n"),
      times: cardTimes(v.model, c.index),
      copy: here && ["loaded", "busy"].includes(v.state)
        ? { model: here.m, gpu: c.index, busy: here.i.busy || ["busy", "loading"].includes(here.m.state) || !!job } : null,
    });
  }
  for (const p of c.procs.filter((q) => !used.has(q))) {
    rows.push({
      key: `p:${p.pid}`, kind: p.kind ?? "", name: procName(p), job: p.job_title || p.job_label || "", jobLabel: p.job_title ? p.job_label ?? "" : "",
      state: "loaded", held: p.vram_mb, vouched: 0, headroom: 0, headroomGiven: false, counted: true, measured: true, port: p.port ?? null,
      tip: p.args ?? `pid ${p.pid}`,
    });
  }
  const rank = kindRank;
  const size = (r: AllocRow) => Math.max(r.held, r.vouched);
  return rows.sort((x, y) => (+!x.job - +!y.job) || rank(x.kind) - rank(y.kind) || size(y) - size(x) || x.name.localeCompare(y.name));
}

/** The chunk a line holds of the card, as a bar the card's width: hatched what it is vouched for (its headroom the other
 *  way), solid what it holds now. */
function AllocBar(r: AllocRow, total: number) {
  const pct = (mb: number) => `${Math.min(100, (mb / total) * 100)}%`;
  const weights = Math.max(0, r.vouched - r.headroom);
  return (
    <span class={{ abar: true, alt: !r.counted }} attrs={{ title: `${r.name}: ${r.held ? `${gib(r.held)} GiB held now of ` : ""}${r.vouched ? `${gib(r.vouched)} GiB vouched` : "not vouched"} on a ${gib(total)} GiB card` }}>
      {weights > 0 ? <i class={{ hatch: true, live: r.held > 0 }} style={{ width: pct(weights), "--c": color(r.kind) } as Record<string, string>} /> : null}
      {r.headroom > 0 ? <i class={{ hatch: true, rev: true }} style={{ width: pct(r.headroom), "--c": color(r.kind) } as Record<string, string>} /> : null}
      {r.held > 0 ? <b style={{ width: pct(r.held), background: color(r.kind) }} /> : null}
    </span>
  );
}

const GROUP_WORD: Record<string, string> = { llm: "chat models", video: "video engines" };

/** A served copy's ×: dimmed while the model is at work (a click then says why it is refused), a spinner while asked */
function UnloadX(c: NonNullable<AllocRow["copy"]>) {
  const key = `${c.model.id}@${c.gpu}`;
  const asking = key in ui.unloading && ui.unloading[key] === null;
  const extra = [c.model.pinned ? "it is pinned: this unpins it" : "", c.model.held_s ? "its hold ends" : ""].filter((x) => x).join("; ");
  return (
    <button class={{ unloadx: true, busy: c.busy }} attrs={{ disabled: asking, "aria-label": `unload ${c.model.id} from GPU ${c.gpu}`,
        title: c.busy ? "unload (only when idle) - it is working now: busy, try when idle" : `unload (only when idle)${extra ? ` - ${extra}` : ""}` }}
      on={{ click: () => void unloadIdle(c.model.id, c.gpu) }}>
      {asking ? <span class="btnspin" /> : "×"}
    </button>
  );
}

function AllocLine(total: number) {
  return (r: AllocRow) => {
    const live = r.held > 0;
    return (
      <li key={r.key} class={{ dim: !live, alt: !r.counted }} attrs={{ title: r.tip }}>
        <span class={{ sw: true, hatch: !live }} style={{ background: live ? color(r.kind) : "transparent", "--c": color(r.kind) } as Record<string, string>} />
        <span class="what">{r.name}{r.port ? <span class="hint"> :{r.port}</span> : null}
          {r.of && r.of > 1
            ? <span class="hint"> {r.counted
                ? `(one of ${r.of} ${GROUP_WORD[r.kind] ?? "models"}: one runs at a time)`
                : `(an alternative: one of ${r.of} ${GROUP_WORD[r.kind] ?? "models"} runs at a time, so it is not counted)`}</span>
            : null}
          {!live ? <span class="hint"> {r.state}{r.measured ? "" : " · estimate"}</span> : null}
          {r.vouched > 0 && r.headroom > 0 && live ? <span class="hint"> · vouched {Alloc(r.vouched, r.headroom, r.kind, r.headroomGiven)}</span> : null}
        </span>
        {AllocBar(r, total)}
        <span class="mb">{live ? `${gib(r.held)} GiB` : Alloc(r.vouched, r.headroom, r.kind, r.headroomGiven)}</span>
        {r.copy ? UnloadX(r.copy) : null}
        {r.copy && ui.unloading[`${r.copy.model.id}@${r.copy.gpu}`]?.said
          ? <div class={{ hint: true, unloadsaid: true, bad: !!ui.unloading[`${r.copy.model.id}@${r.copy.gpu}`]?.bad }}>{ui.unloading[`${r.copy.model.id}@${r.copy.gpu}`]?.said}</div>
          : null}
        {live && r.times ? <div class="hint timesline">{r.times}</div> : null}
        {r.job
          ? <div class="jobline" attrs={{ title: r.jobLabel }}><span class="i" props={{ innerHTML: "&#xf0da;" }} /> <b>{r.job}</b>{r.jobLabel ? <span class="hint"> {r.jobLabel}</span> : null}</div>
          : null}
      </li>
    );
  };
}

function CardView(c: Card) {
  const total = Math.max(c.vram_total_mb, 1);
  const free = c.vram_total_mb - c.vram_used_mb;
  return (
    <div class={{ card: true, over: c.overbooked }}>
      <h3>
        <span class={{ dot: true, busy: c.busy_pct > 5, off: c.vram_used_mb < 512 }} />
        {short(c.name)} <span class="idx">GPU {c.index} · {c.pci}</span>
      </h3>
      <div class="meter" attrs={{ title: `${gib(c.vram_used_mb)} of ${gib(c.vram_total_mb)} GiB in use` }}>
        {c.procs.map((p) => <i style={{ width: `${(p.vram_mb / total) * 100}%`, background: color(p.kind) }} />)}
      </div>
      <div class="meter vouch" attrs={{ title: `${gib(c.vouched_mb)} GiB vouched for by the enabled models` }}>
        {/* each model's weights, then its headroom: the same color, the stripes the other way */}
        {[...c.vouched].filter((v) => v.counted).sort((a, b) => kindRank(a.kind) - kindRank(b.kind) || b.mb - a.mb).map((v) => {
          const h = Math.min(v.headroom_mb ?? 0, v.mb);
          const live = ["loaded", "busy"].includes(v.state);
          const seg = (mb: number, rev: boolean) => mb > 0
            ? <i class={{ hatch: true, rev, live }} attrs={{ title: `${v.model}: ${gib(mb)} GiB ${rev ? "headroom" : "weights"}` }}
                style={{ width: `${Math.min(100, (mb / total) * 100)}%`, "--c": color(v.kind) } as Record<string, string>} />
            : null;
          return [seg(v.mb - h, false), seg(h, true)];
        })}
      </div>
      <div class="kv">
        <span>in use <b>{gib(c.vram_used_mb)}</b> / {gib(c.vram_total_mb)} GiB · <span class={free < 1536 ? "bad" : ""}>{gib(free)} free</span></span>
        <span class={c.overbooked ? "warn" : ""}>vouched <b>{gib(c.vouched_mb)}</b> GiB{c.vouched_headroom_mb > 0
          ? <span class="hint"> ({gib(c.vouched_headroom_mb)} of it headroom)</span> : null}{c.overbooked ? " - overbooked: the first to load holds the card" : ""}</span>
        <span>busy <b>{Math.round(c.busy_pct)}%</b></span>
        {c.power_w != null ? <span>power <b>{Math.round(c.power_w)} W</b>{c.power_cap_w ? ` / ${c.power_cap_w}` : ""}</span> : null}
        {c.temp_pkg != null ? <span>temp <b>{Math.round(c.temp_pkg)}°C</b>{c.temp_vram != null ? ` · mem ${Math.round(c.temp_vram)}°C` : ""}</span> : null}
        {c.pcie?.cur ? <span>PCIe <b>{c.pcie.cur.gen ? `${c.pcie.cur.gen}.0` : "?"} x{c.pcie.cur.width}</b></span> : null}
      </div>
      <ul class="procs">
        {allocRows(c).filter((r) => !ui.hideRsvp || r.held > 0).map(AllocLine(total))}
        {ui.hideRsvp && !c.procs.length
          ? <li class="dim"><span class="what hint">{c.vouched.length ? `nothing loaded · ${c.vouched.length} reserved, hidden` : "free, nothing enabled here"}</span></li>
          : null}
        {!ui.hideRsvp && !c.procs.length && !c.vouched.length ? <li class="dim"><span class="what hint">free, nothing enabled here</span></li> : null}
      </ul>
    </div>
  );
}

const STATE_TEXT: Record<string, string> = {
  disabled: "disabled", unloaded: "enabled · unloaded", loading: "loading…", loaded: "loaded", busy: "working",
  // a video model the daemon has, its weights not on a card (they load with the first clip)
  ready: "enabled · unloaded (daemon up)",
};

function GpuPicker(m: Model) {
  const cards = ui.state?.cards ?? [];
  // an enabled model's cards are its own (changed at once); a disabled one's are what enable will offer
  const pick = m.enabled ? m.gpus : (ui.pick[m.id] ??= [...m.gpus]);
  const loaded = ["loaded", "busy", "loading"].includes(m.state);
  // one copy spread over every card: there is nothing to choose
  const fixed = !!m.spans;
  return (
    <span class="gpus" attrs={{ title: fixed ? "spread over every card: it does not run on fewer"
      : (m.kind === "image" || m.kind === "audio" ? "the cards it may load on (the first with room)" : "the cards it may use")
      + (m.enabled ? " - click to change (more than fit is allowed; a loaded model moved off its card unloads)" : "") }}>
      {cards.map((c) => (
        <label class={{ gpu: true, on: fixed || pick.includes(c.index), fixed }}>
          <input attrs={{ type: "checkbox", name: `g-${m.id}`, disabled: fixed || !!ui.pending[m.id] }} props={{ checked: fixed || pick.includes(c.index) }}
            on={{ change: (e: Event) => {
              const on = (e.target as HTMLInputElement).checked;
              const next = on ? [...new Set([...pick, c.index])].sort() : pick.filter((g) => g !== c.index);
              if (!next.length) {
                (e.target as HTMLInputElement).checked = true;
                ui.error = `${m.id}: a model needs at least one card (disable it instead)`;
                render();
                return;
              }
              if (!m.enabled) {
                ui.pick[m.id] = next;
                render();
                return;
              }
              if (loaded && pick.some((g) => !next.includes(g)) && !window.confirm(`${m.id} is loaded on GPU ${pick.join(", ")}: it unloads now and loads on GPU ${next.join(", ")} at its next request.`)) {
                render();
                return;
              }
              void act("gpus", m.id, { gpus: next });
            } }} />
          {short(c.name).replace("Pro ", "")}
        </label>
      ))}
    </span>
  );
}

/** Whole seconds in words: "40 s", "12 min", "3.5 h", "2 d" */
export function human(s: number): string {
  if (s < 60) return `${Math.max(0, Math.floor(s))} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min`;
  if (s < 86400) return `${(s / 3600).toFixed(1).replace(/\.0$/, "")} h`;
  return `${(s / 86400).toFixed(1).replace(/\.0$/, "")} d`;
}

/** A loaded model's times: "loaded X ago · last request Y ago" (now while it answers, none yet), and when it unloads */
export function timesText(m: Pick<Model, "loaded_s_ago" | "idle_s" | "unload_in_s">): string | null {
  if (m.loaded_s_ago == null) return null;
  const last = m.idle_s == null ? "no request yet" : m.idle_s === 0 ? "last request now" : `last request ${human(m.idle_s)} ago`;
  const unload = m.unload_in_s == null ? "" : ` · unloads in ${human(m.unload_in_s)}`;
  return `loaded ${human(m.loaded_s_ago)} ago · ${last}${unload}`;
}

/** A model's summary under its name: a small "about" toggle, folded by default, that shows its card's two sentences
 *  (none when its card has no summary) */
function Summary(id: string, text: string | null | undefined) {
  if (!text) return null;
  const open = !!ui.summaryOpen[id];
  return (
    <div class="summary">
      <span class="sumtog" attrs={{ role: "button", tabindex: 0, "aria-expanded": String(open), title: open ? "fold the summary away" : "what this model is and what sets it apart" }}
        on={{ click: () => toggleSummary(id), keydown: (e: KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggleSummary(id); } } }}>
        <span class="chev" props={{ innerHTML: open ? "&#9662;" : "&#9656;" }} />about
      </span>
      {open ? <div class="sumtext">{text}</div> : null}
    </div>
  );
}

function ModelRow(m: Model) {
  const p = ui.pending[m.id];
  const spin = (what: string) => p?.what === what;
  // weights on a card (a video model "ready" is not: the daemon is up, its weights load with the first clip)
  const loaded = ["loaded", "busy"].includes(m.state);
  const btn = (what: string, label: string, cls: string, title: string, extra: Record<string, unknown> = {}) => (
    <button class={cls} attrs={{ disabled: !!p || m.state === "loading", title }}
      on={{ click: () => void act(what, m.id, extra) }}>
      {spin(what) ? <span class="btnspin" /> : null}{label}
    </button>
  );
  const vouch = Object.entries(m.vouch_mb).map(([g, mb], i) =>
    [i ? ", " : "", `GPU ${g}: `, Alloc(mb, m.headroom_mb?.[g] ?? 0, m.kind, m.headroom_given)]);
  const page = m.kind === "llm" ? at(m.page) : at(m.page);
  return (
    <div class={{ mrow: true, off: !m.enabled }}>
      <span class={{ dot: true, off: !loaded, busy: m.state === "busy" || m.state === "loading" }} />
      <div class="mname">
        {Above(m)}
        <div class="name">{m.title ?? m.id}</div>
        <div class="sub">{m.id} · <span attrs={{ title: m.measured ? "as seen while it ran" : "an estimate from its files, until it has run" }}>{vouch}{m.measured ? "" : " (est.)"}</span></div>
        {m.trained_resolution ? <div class="hint trained" attrs={{ title: m.trained_resolution.note }}>{trainedText(m.trained_resolution)}</div> : null}
        {Summary(m.id, m.summary)}
      </div>
      <div class="mstate"><span class={{ tag: true, [m.state]: true }}>{STATE_TEXT[m.state] ?? m.state}</span>
        {m.pinned ? <span class="hint" attrs={{ title: "never stopped for room" }}> · pinned</span> : null}
        {m.held_s ? <span class="hint" attrs={{ title: "held by a request's rsvp_s: not stopped for room" }}> · held for {m.held_s} more s</span> : null}
        {timesText(m) ? <div class="hint" attrs={{ title: (m.instances ?? []).length > 1 ? "its longest-loaded copy, its latest request, its soonest idle unload" : "since it loaded, since its last request" }}>{timesText(m)}</div> : null}</div>
      <div class="acts">
        {StatsIcon(m)}
        <span class="onoff" attrs={{ title: m.enabled ? "enabled: it loads on its first request and unloads after the idle time" : "disabled: off the API (and Open WebUI's list)" }}>
          <label class={{ on: !m.enabled }}>
            <input attrs={{ type: "radio", name: `en-${m.id}`, disabled: !!p || m.state === "loading" }} props={{ checked: !m.enabled }}
              on={{ change: () => { if (m.enabled) void act("disable", m.id, m.kind === "video" ? { force: false } : {}); } }} /> disabled
          </label>
          <label class={{ on: m.enabled }}>
            <input attrs={{ type: "radio", name: `en-${m.id}`, disabled: !!p || m.state === "loading" }} props={{ checked: m.enabled }}
              on={{ change: () => { if (!m.enabled) void act("enable", m.id, { gpus: ui.pick[m.id] ?? m.gpus }); } }} /> enabled
          </label>
          {p && (p.what === "enable" || p.what === "disable") ? <span class="btnspin" /> : null}
        </span>
        {GpuPicker(m)}
        {m.enabled
          ? [
              m.pinned
                ? btn("unpin", "unpin", "ghost", "pinned: loaded and never stopped for room, also after a restart. Unpin: it may be stopped for room and unloads when idle")
                : btn("pin", "pin", "ghost", "load it now and keep it: never stopped for room, loaded again after a restart. Otherwise requests load it and idle or a need for room unloads it"),
              // its own page, loaded or not, through the front door (/open/ID): an image, audio or 3D model's is its server's,
              // so the model starts first; a video model's is the studio's
              <a class="btn" attrs={{ href: m.kind !== "llm" ? `/open/${encodeURIComponent(m.id)}` : page, target: "_blank",
                title: m.kind === "llm" ? "Open WebUI" : m.kind === "video" ? "the video studio"
                  : loaded ? "its page" : "its page: the model starts first (a minute), then the page opens" }}>
                <span class="i" props={{ innerHTML: "&#xf08e;" }} /> page
              </a>,
            ]
          : null}
      </div>
      {ModelDisk(m)}
    </div>
  );
}

function Models() {
  const st = ui.state;
  if (!st) return <section class="panel"><div class="pbody"><Spinner label="Loading the models…" /></div></section>;
  return (
    <section class="panel">
      <div class="phead"><span class="i" props={{ innerHTML: "&#xf1b3;" }} /><span class="ptitle">Models</span>
        <span class="hint">enabled models load on their first request and unload after {st.idle_minutes} min idle · disabled ones are off Open WebUI and the API</span></div>
      <div class="pbody">
        {/* the functionality tags of every model (registered and not downloaded): chosen ones filter both lists */}
        {TagBar([...st.models, ...(st.available ?? [])])}
        {KINDS.map((k) => {
          const all = st.models.filter((m) => m.kind === k.kind);
          if (!all.length) return null;
          const list = sorted(k.kind, all.filter(passes));
          if (ui.tags.length && !list.length) return null;
          const on = all.filter((m) => m.enabled).length;
          const shut = !!ui.collapsed[k.kind];
          return (
            <div class={{ kind: true, shut }} key={k.kind}>
              <div class="khead">
                <h4 style={{ color: color(k.kind) }} class={{ fold: true }}
                  attrs={{ role: "button", tabindex: 0, "aria-expanded": String(!shut), title: shut ? `show the ${k.title.toLowerCase()} models` : `fold the ${k.title.toLowerCase()} models away` }}
                  on={{ click: () => toggleKind(k.kind), keydown: (e: KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggleKind(k.kind); } } }}>
                  <span class="chev" props={{ innerHTML: shut ? "&#9656;" : "&#9662;" }} />
                  <span class="i" props={{ innerHTML: k.icon }} /> {k.title}
                  <span class="hint"> {on} of {all.length} enabled{ui.tags.length ? ` · ${list.length} shown` : ""}</span></h4>
                {shut ? null : SortPick(k.kind)}
              </div>
              {shut ? null : list.map(ModelRow)}
            </div>
          );
        })}
      </div>
    </section>
  );
}

const GIB = 1024 ** 3;
const size = (b: number) => `${(b / GIB).toFixed(1)} GiB`;
const KIND_TITLE: Record<string, string> = { llm: "Chat", image: "Images", audio: "Audio", video: "Video", model3d: "3D" };
const eta = (s: number | null) => s == null ? "" : s >= 3600 ? `${(s / 3600).toFixed(1)} h` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`;

/** An archived model's words: where its files went, since when, the note */
const archivedText = (r: Archived) => `archived ${r.date}: its files are on ${r.where}${r.note ? ` · ${r.note}` : ""}`;

/** A model a card offers that is not here: its size and where it would go, a Download button - or its download's
 *  progress with a cancel, or the last one's error. An archived one (no longer in service, its files moved off this
 *  box) says where they went and when; downloading it again is a secondary button that asks first */
function AvailableRow(a: Available) {
  const p = ui.pending[a.id];
  const d = a.pull;
  const last = (ui.state?.pulls ?? []).find((x) => x.model === a.id);
  const failed = !d && last && last.state === "failed" ? last : null;
  const going = !!d && !["done", "failed", "cancelled"].includes(d.state);
  const arch = a.archived ?? null;
  const download = () => {
    if (arch && !window.confirm(`${a.id} is archived: its files are on ${arch.where} (${arch.path}). Copying them back is faster; download all ${size(a.bytes)} again from the internet into ${a.folder}?`)) return;
    void act("pull", a.id);
  };
  return (
    <div class={{ mrow: true, off: true, archived: !!arch }}>
      <span class={{ dot: true, off: !going, busy: going }} />
      <div class="mname">
        {Above(a)}
        <div class="name">{a.title ?? a.id}</div>
        <div class="sub">{a.id} · {size(a.bytes)}{arch ? "" : <span> · to {a.drive}</span>}{a.fits || arch ? "" : <span class="bad"> - not enough room ({size(a.free)} free)</span>}</div>
        {arch ? <div class="hint archived" attrs={{ title: `recorded on this box (nextsycl models archive): ${arch.path} moved to ${arch.where}; nextsycl models unarchive ${a.id} clears it` }}>{archivedText(arch)}</div> : null}
        {a.trained_resolution ? <div class="hint trained" attrs={{ title: a.trained_resolution.note }}>{trainedText(a.trained_resolution)}</div> : null}
        {Summary(a.id, a.summary)}
        {a.runs_here === false ? <div class="hint bad">won't run here: {a.why_not}</div> : null}
        {going && d
          ? <div>
              <div class="meter" attrs={{ title: `${size(d.bytes_done)} of ${size(d.bytes_total)}` }}>
                <i style={{ width: `${d.pct}%`, background: color(a.kind) }} />
              </div>
              <div class="hint">{d.state === "queued" ? "queued behind another download to the same folder"
                : d.state === "verifying" ? "checking its SHA-256…"
                : `${d.pct}% · ${size(d.bytes_done)} of ${size(d.bytes_total)}${d.speed > 0 ? ` · ${(d.speed / 1e6).toFixed(0)} MB/s` : ""}${d.eta_s ? ` · ${eta(d.eta_s)} left` : ""}`}</div>
            </div>
          : null}
        {failed ? <div class="hint bad" attrs={{ title: failed.error ?? "" }}>the last download failed: {failed.error}</div> : null}
      </div>
      <div class="mstate"><span class={{ tag: true, archived: !!arch && !going }} attrs={{ title: arch ? archivedText(arch) : "" }}>{going ? (d?.state ?? "downloading") : arch ? "archived" : a.runs_here === false ? "won't run here" : "not downloaded"}</span></div>
      <div class="acts">
        {going
          ? <button class="ghost" attrs={{ disabled: !!p, title: "stop it: what was fetched is kept, a download again resumes it" }}
              on={{ click: () => void act("pull_cancel", a.id) }}>{p ? <span class="btnspin" /> : null}cancel</button>
          : <button class={{ ghost: !!arch, small: !!arch }} attrs={{ disabled: !!p || !a.fits || a.runs_here === false,
                             title: a.runs_here === false ? `these cards cannot run it (${a.why_not}); system.models.pull still fetches it`
                               : !a.fits ? "no models folder has the room (NS_MODEL_DIRS adds folders)"
                               : arch ? `archived on ${arch.where}: copy the files back instead, or download ${size(a.bytes)} again into ${a.folder} (asks first)`
                               : `download ${size(a.bytes)} into ${a.folder}, check it, and register it (enabled)` }}
              on={{ click: download }}>{p ? <span class="btnspin" /> : <span class="i" props={{ innerHTML: "&#xf019;" }} />} {failed ? "retry" : arch ? "download again" : "download"}</button>}
      </div>
    </div>
  );
}

function NotDownloaded() {
  const st = ui.state;
  // (filtered by the Models panel's chosen tags, each kind in its own order)
  const list = (st?.available ?? []).filter(passes);
  if (!st || !list.length) return null;
  const kinds = [...new Set(list.map((a) => a.kind))];
  return (
    <section class="panel">
      <div class="phead"><span class="i" props={{ innerHTML: "&#xf019;" }} /><span class="ptitle">Not downloaded</span>
        <span class="hint">the models a card offers that are not here · a request for one answers model_not_downloaded, unless:</span>
        <label class="hint" attrs={{ title: "NS_AUTO_PULL: a request for one of these starts its download and waits for it (a job says downloading <model>: N%) - no restart needed" }}>
          <input attrs={{ type: "checkbox" }} props={{ checked: st.auto_pull }} on={{ change: (e: Event) => void autoPull((e.target as HTMLInputElement).checked) }} />
          {" "}download automatically when a request needs one
        </label>
      </div>
      <div class="pbody">
        {kinds.map((k) => {
          // the archived ones (no longer in service, their files moved off this box) after the rest
          const of = sorted(k, list.filter((a) => a.kind === k));
          const archived = of.filter((a) => a.archived);
          const rest = of.filter((a) => !a.archived);
          return (
            <div class="kind">
              <h4 style={{ color: color(k) }}>{KIND_TITLE[k] ?? k}<span class="hint"> {rest.length} to download{archived.length ? ` · ${archived.length} archived` : ""}</span></h4>
              {[...rest, ...archived].map(AvailableRow)}
            </div>
          );
        })}
      </div>
    </section>
  );
}

function ServiceRow(s: Service) {
  return (
    <div class="svc">
      <span class={{ dot: true, off: !s.up }} />
      <div><div class="name">{s.title}</div><div class="sub">{s.what}</div></div>
      <div class="state">{s.up ? <span>{s.detail ?? "up"}<span class="hint"> :{s.port}</span></span> : <span class="hint">not running · :{s.port}</span>}</div>
      <div class="acts">{s.up && s.link ? <a class="btn" attrs={{ href: s.href ?? at(s.port, s.link), target: "_blank" }}><span class="i" props={{ innerHTML: "&#xf08e;" }} /> open</a> : null}</div>
    </div>
  );
}

function Runs() {
  const runs = ui.state?.runs ?? [];
  if (!runs.length) return null;
  return (
    <section class="panel">
      <div class="phead"><span class="i" props={{ innerHTML: "&#xf120;" }} /><span class="ptitle">Actions</span><span class="hint">newest first</span></div>
      <div class="pbody">
        <ul class="runs">
          {runs.map((r) => (
            <li>
              <a attrs={{ href: "#" }} on={{ click: (e: Event) => { e.preventDefault(); ui.openRun = ui.openRun === r.id ? null : r.id; render(); } }}>{r.label}</a>{" "}
              <span class={r.rc === null ? "warn" : r.rc === 0 ? "ok" : "bad"}>{r.rc === null ? "running…" : r.rc === 0 ? "done" : "failed"}</span>
              <span class="hint"> {new Date(r.started * 1000).toLocaleTimeString()}</span>
              {ui.openRun === r.id || r.rc === null || (r.rc !== 0 && ui.openRun === null) ? <pre>{r.out || "…"}</pre> : null}
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

function Status() {
  const st = ui.state;
  return (
    <div>
      <section class="panel">
        <div class="phead"><span class="i" props={{ innerHTML: "&#xf2db;" }} /><span class="ptitle">GPUs</span>
          <span class="hint">in use, by process · below it, hatched: what the enabled models are vouched for - each model's weights, then its headroom (the stripes the other way)</span>
          <button class={{ btn: true, small: true, eye: true, on: ui.hideRsvp }} attrs={{ "aria-pressed": String(ui.hideRsvp),
              title: ui.hideRsvp ? "show the reservations again: every enabled model on each card" : "hide the reservations: list only what is loaded, each with the job it is working" }}
            on={{ click: () => toggleRsvp() }}>
            <span class="i" props={{ innerHTML: ui.hideRsvp ? "&#xf070;" : "&#xf06e;" }} /> {ui.hideRsvp ? "reservations hidden" : "reservations"}
          </button></div>
        <div class="pbody"><div class="cards">{(st?.cards ?? []).map(CardView)}</div></div>
      </section>
      <DrivesPanel />
      <Models />
      <StatsPanel />
      <NotDownloaded />
      <section class="panel">
        <div class="phead"><span class="i" props={{ innerHTML: "&#xf233;" }} /><span class="ptitle">Front ends</span></div>
        <div class="pbody">{(st?.services ?? []).map(ServiceRow)}</div>
      </section>
      <Runs />
    </div>
  );
}

export function App() {
  const h = ui.state?.host;
  const mt = ui.state?.maintenance ?? null;
  return (
    <div id="app">
      <div class="top">
        <h1 class="brand">
          <img attrs={{ src: "/static/logo.svg", alt: "nextsycl" }} />
          <span class="host">on {location.hostname}</span>
        </h1>
        {h
          ? <div class="pill">
              <span>RAM <b>{gib(h.mem_total_mb - h.mem_avail_mb)}</b> / {gib(h.mem_total_mb)} GiB</span>
              <span>load <b>{h.load1?.toFixed(1) ?? "?"}</b> / {h.cpus} CPUs</span>
            </div>
          : null}
        {ui.state
          ? <button class={{ btn: true, maint: true, on: !!mt }} attrs={{ title: mt ? "end maintenance: queued work starts again" : "set the box aside for development: callers told, new work refused" }}
              on={{ click: () => void maintenance(!mt) }}>{mt ? "End maintenance" : "Maintenance"}</button>
          : null}
      </div>
      {mt
        ? <div class="maintbar">
            <b>Maintenance</b> {mt.notice}
            {mt.bypass
              ? <span class="hint"> · bypass header <code>X-Maintenance-Bypass: {mt.bypass}</code>{" "}
                  <button class="btn small" on={{ click: () => void copy(mt.bypass ?? "", "bypass") }}>{ui.copied === "bypass" ? "copied" : "copy"}</button></span>
              : null}
          </div>
        : null}
      <div class="tabs">
        <button class={{ tab: true, on: ui.tab === "status" }} on={{ click: () => setTab("status") }}>Status</button>
        <button class={{ tab: true, on: ui.tab === "api" }} on={{ click: () => setTab("api") }}>API</button>
        <button class={{ tab: true, on: ui.tab === "describe" }} on={{ click: () => setTab("describe") }}>Describe</button>
        <button class={{ tab: true, on: ui.tab === "config" }} on={{ click: () => setTab("config") }}>Config</button>
      </div>
      {ui.error ? <pre class="err" on={{ click: () => { ui.error = null; render(); } }}>{ui.error}</pre> : null}
      {ui.tab === "api" ? <Api /> : ui.tab === "config" ? <ConfigView /> : ui.tab === "describe" ? <Describe /> : <Status />}
    </div>
  );
}
