/** Boot, the state, the actions: poll /internal_api/state, keep the tree in sync (H3's scheme). */
import { init } from "../../vendor/snabbdom/init.js";
import { attributesModule } from "../../vendor/snabbdom/modules/attributes.js";
import { classModule } from "../../vendor/snabbdom/modules/class.js";
import { eventListenersModule } from "../../vendor/snabbdom/modules/eventlisteners.js";
import { propsModule } from "../../vendor/snabbdom/modules/props.js";
import { styleModule } from "../../vendor/snabbdom/modules/style.js";
import type { VNode } from "../../vendor/snabbdom/vnode.js";
import { App } from "./components/App.js";
import type { Config, ConfigSaved, Spec, State } from "./types.js";

/** Fold a model section shut or open again. */
export function toggleKind(kind: string): void {
  ui.collapsed[kind] = !ui.collapsed[kind];
  try { localStorage.setItem("ns-collapsed", JSON.stringify(ui.collapsed)); } catch { /* a private window: it is only not kept */ }
  render();
}

/** Show a model's summary under its name, or fold it away again (folded by default; not kept across reloads). */
export function toggleSummary(id: string): void {
  ui.summaryOpen[id] = !ui.summaryOpen[id];
  render();
}

/** Hide the reservations (the enabled models not loaded) from each card's list, or show them again. */
export function toggleRsvp(): void {
  ui.hideRsvp = !ui.hideRsvp;
  try { localStorage.setItem("ns-hide-rsvp", ui.hideRsvp ? "1" : "0"); } catch { /* a private window: it is only not kept */ }
  render();
}

export const ui = {
  state: null as State | null,
  spec: null as Spec | null,
  error: null as string | null,
  tab: (() => { try { return localStorage.getItem("ns-tab") ?? "status"; } catch { return "status"; } })() as Tab,
  config: null as Config | null,
  /** settings edited and not saved: name -> value ("" removes it) */
  edits: {} as Record<string, string>,
  /** the raw file being edited (the File view), or null */
  raw: null as string | null,
  newName: "",
  newValue: "",
  saved: null as ConfigSaved | null,
  /** restarts under way, by service */
  restarting: {} as Record<string, boolean>,
  /** the cards' lists show only what is loaded (the reservations hidden): kept across reloads */
  hideRsvp: (() => { try { return localStorage.getItem("ns-hide-rsvp") === "1"; } catch { return false; } })(),
  /** the model sections (by kind) folded shut: kept across reloads */
  collapsed: (() => { try { return JSON.parse(localStorage.getItem("ns-collapsed") ?? "{}") as Record<string, boolean>; } catch { return {} as Record<string, boolean>; } })(),
  /** per model (registered or not downloaded): its summary shown under its name */
  summaryOpen: {} as Record<string, boolean>,
  /** per model: the GPUs picked before enabling */
  pick: {} as Record<string, number[]>,
  /** per model: an action under way from this page (its button spins until the state says it is done) */
  pending: {} as Record<string, { what: string; since: number }>,
  /** the run whose output is open */
  openRun: null as number | null,
  copied: null as string | null,
  /** per card row ("model@gpu"): a × under way (null) or what its answer said - a refusal while busy (kept a while) */
  unloading: {} as Record<string, { said: string | null; bad: boolean } | null>,
};

const patch = init([attributesModule, propsModule, classModule, styleModule, eventListenersModule]);
let tree: VNode | Element = document.getElementById("app") as Element;
let scheduled = false;

export function render(): void {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    tree = patch(tree, App() as VNode);
  });
}

/** An action is done when the state shows its result (or after 20 min) */
function settle(): void {
  const st = ui.state;
  if (!st) return;
  for (const [id, p] of Object.entries(ui.pending)) {
    const m = st.models.find((x) => x.id === id);
    const done = !m || Date.now() - p.since > 1_200_000
      || (p.what === "load" && ["loaded", "busy", "ready"].includes(m.state))
      || (p.what === "unload" && !["loaded", "busy", "loading"].includes(m.state))
      || (p.what === "pin" && m.pinned === true) || (p.what === "unpin" && !m.pinned)
      || (p.what === "enable" && m.enabled) || (p.what === "disable" && !m.enabled);
    // a failed load shows in the actions: stop spinning
    const failed = p.what === "load" && m && m.state === "unloaded" && Date.now() - p.since > 8000
      && st.runs.some((r) => r.label === `load ${id}` && r.started * 1000 > p.since && r.rc !== null && r.rc !== 0);
    if (done || failed) delete ui.pending[id];
  }
}

async function poll(): Promise<void> {
  try {
    const r = await fetch("/internal_api/state");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    ui.state = (await r.json()) as State;
    ui.error = null;
    settle();
  } catch (e) {
    ui.error = `nextsycl serve does not answer (${String(e)})`;
  }
  render();
  const pulling = (ui.state?.pulls ?? []).some((p) => !["done", "failed", "cancelled"].includes(p.state));
  const busy = Object.keys(ui.pending).length > 0 || ui.state?.runs.some((x) => x.rc === null)
    || !!ui.state?.drives?.move?.running || !!ui.state?.drives?.measuring || pulling;
  setTimeout(() => void poll(), busy ? 1000 : 2500);
}

export async function loadSpec(): Promise<void> {
  try {
    const r = await fetch("/internal_api/spec");
    ui.spec = (await r.json()) as Spec;
  } catch (e) {
    ui.error = String(e);
  }
  render();
}

/** An /rpc failure: the envelope's error.code, its words, and whether the same call may work later */
export class RpcFailed extends Error {
  constructor(readonly code: string, readonly words: string, readonly retryable: boolean) {
    super(`${code}: ${words}`);
  }
}

/** The front door's /rpc with the page's token (the spec carries it): what the generated client calls */
export async function rpc(method: string, body: unknown): Promise<any> {
  if (!ui.spec) await loadSpec();
  const r = await fetch(`/rpc/${method}`, { method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${ui.spec?.token ?? ""}` }, body: JSON.stringify(body) });
  const j = (await r.json()) as { ok: boolean; result?: unknown; error?: { code: string; message: string; retryable?: boolean } };
  if (!j.ok) throw new RpcFailed(j.error?.code ?? "internal", j.error?.message ?? `HTTP ${r.status}`, !!j.error?.retryable);
  return j.result;
}

/** enable / disable / pin / unpin a model, change its cards; its button spins until the state shows the result */
export async function act(what: string, model: string, extra: Record<string, unknown> = {}): Promise<void> {
  ui.pending[model] = { what, since: Date.now() };
  render();
  try {
    const r = await fetch("/internal_api/action", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ do: what, model, ...extra }),
    });
    const j = (await r.json()) as { error?: string };
    if (!r.ok) {
      ui.error = j.error ?? `HTTP ${r.status}`;
      delete ui.pending[model];
    }
    // a change of cards is done when answered (an unload it needed was made before); a download started or
    // cancelled too (its progress is in the state's pulls)
    if (r.ok && ["gpus", "pull", "pull_cancel"].includes(what)) delete ui.pending[model];
    if (what === "enable" || what === "disable" || what === "gpus") void loadSpec();
  } catch (e) {
    ui.error = String(e);
    delete ui.pending[model];
  }
  render();
  void poll();
}

/** A drive action (measure, move, move_cancel): answered at once, its progress in the state's drives */
export async function driveAct(body: Record<string, unknown>): Promise<void> {
  try {
    const r = await fetch("/internal_api/action", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = (await r.json()) as { error?: string };
    if (!r.ok) ui.error = j.error ?? `HTTP ${r.status}`;
  } catch (e) {
    ui.error = String(e);
  }
  render();
  void poll();
}

/** NS_AUTO_PULL from the page's checkbox: a request for a model not downloaded fetches it (no restart needed) */
export async function autoPull(on: boolean): Promise<void> {
  try {
    const r = await fetch("/internal_api/action", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ do: "auto_pull", on }) });
    const j = (await r.json()) as { error?: string };
    if (!r.ok) ui.error = j.error ?? `HTTP ${r.status}`;
  } catch (e) {
    ui.error = String(e);
  }
  void poll();
}

/** Maintenance mode on (asking what to tell callers and for how long) or off */
export async function maintenance(on: boolean): Promise<void> {
  const body: Record<string, unknown> = { do: "maintenance", on };
  if (on) {
    const message = prompt("Maintenance: what should callers be told?", "development on the GPUs");
    if (message === null) return;
    const mins = prompt("About how many minutes? (empty: unknown)", "60");
    if (mins === null) return;
    body.message = message;
    if (mins.trim() && Number(mins) > 0) body.eta_s = Number(mins) * 60;
    body.unload = confirm("Unload the loaded models that are not answering now (free the cards)?");
  } else if (!confirm("End maintenance? Queued work starts again.")) {
    return;
  }
  try {
    const r = await fetch("/internal_api/action", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = (await r.json()) as { error?: string };
    if (!r.ok) ui.error = j.error ?? `HTTP ${r.status}`;
  } catch (e) {
    ui.error = String(e);
  }
  render();
  void poll();
}

export type Tab = "status" | "api" | "config" | "describe";

export async function loadConfig(): Promise<void> {
  try {
    ui.config = (await (await fetch("/internal_api/config")).json()) as Config;
  } catch (e) {
    ui.error = String(e);
  }
  render();
}

/** Save the edited settings (or the raw file); the answer says what to restart */
export async function saveConfig(raw: boolean): Promise<void> {
  const body = raw ? { do: "config", text: ui.raw ?? "" }
    : { do: "config", set: Object.fromEntries(Object.entries(ui.edits).map(([k, v]) => [k, v.trim() === "" ? null : v])) };
  try {
    const r = await fetch("/internal_api/action", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = (await r.json()) as ConfigSaved & { error?: string };
    if (!r.ok) throw new Error(j.error ?? `HTTP ${r.status}`);
    ui.saved = j;
    ui.edits = {};
    ui.raw = null;
    ui.error = null;
  } catch (e) {
    ui.error = String(e);
  }
  await loadConfig();
}

export async function restartService(service: string): Promise<void> {
  ui.restarting[service] = true;
  render();
  try {
    const r = await fetch("/internal_api/action", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ do: "restart", service }) });
    const j = (await r.json()) as { error?: string };
    if (!r.ok) throw new Error(j.error ?? `HTTP ${r.status}`);
    if (ui.saved) ui.saved.restart = ui.saved.restart.filter((x) => x !== service);
  } catch (e) {
    // this page restarting itself drops the connection: that is the answer
    if (service !== "serve") ui.error = `restart ${service}: ${String(e)}`;
  }
  // give a restarted service a moment before the next poll
  setTimeout(() => { delete ui.restarting[service]; render(); }, service === "serve" ? 4000 : 1500);
  render();
}

export function setTab(t: Tab): void {
  ui.tab = t;
  try { localStorage.setItem("ns-tab", t); } catch { /* no storage */ }
  if (t === "api" && !ui.spec) void loadSpec();
  if (t === "config") void loadConfig();
  render();
}

export async function copy(text: string, key: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = document.createElement("textarea");
    t.value = text;
    document.body.appendChild(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
  ui.copied = key;
  render();
  setTimeout(() => { if (ui.copied === key) { ui.copied = null; render(); } }, 1500);
}

render();
void poll();
if (ui.tab === "api") void loadSpec();
if (ui.tab === "config") void loadConfig();
