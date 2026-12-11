/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { Form, Gpu, HistoryItem, Info, Progress, Result } from "./types.js";
import type { Source } from "./util.js";

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  /** what this page's model made (the server's history, only depth maps) */
  history: HistoryItem[];
  /** false until the history's first answer */
  historyLoaded: boolean;
  form: Form;
  /** the picture to estimate (not kept across a reload: it is big) */
  source: Source | null;
  /** the depth map shown */
  result: Result | null;
  /** the result in the chosen colour map: a data: URL, and the key (url, map, invert) it was made for; null: the grey map as it is */
  colored: { key: string; url: string } | null;
  busy: boolean;
  /** when the click was (performance.now()), while a request runs */
  started: number | null;
  status: string;
  error: string | null;
  /** which collapsible regions are open, by panel id. Persisted. */
  panels: Record<string, boolean>;
}

export const state: AppState = {
  info: null,
  progress: null,
  gpu: null,
  history: [],
  historyLoaded: false,
  form: { map: "gray", invert: false, view: "depth" },
  source: null,
  result: null,
  colored: null,
  busy: false,
  started: null,
  status: "idle",
  error: null,
  panels: {},
};

type Listener = () => void;
let listener: Listener | null = null;

export function onRender(fn: Listener): void {
  listener = fn;
}

/** Ask for a repaint. Cheap to call; snabbdom diffs. */
export function render(): void {
  listener?.();
}

/* -- persistence: every read and write is wrapped (a private window throws on localStorage access) -------------- */

function load<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function save(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* private window */
  }
}

export function panelOpen(id: string): boolean {
  const v = state.panels[id];
  return v === undefined ? true : v;
}

export function togglePanel(id: string): void {
  state.panels[id] = !panelOpen(id);
  save("nsdepth.panels", state.panels);
  render();
}

/** The colour map survives a reload (not the picture). */
export function saveForm(): void {
  save("nsdepth.form", state.form);
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>("nsdepth.panels", {});
  const f = load<Partial<Form> | null>("nsdepth.form", null);
  if (f) state.form = { ...state.form, ...f };
}
