/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { Form, Gpu, HistoryItem, Info, Progress, Result } from "./types.js";
import type { Source } from "./util.js";

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  /** what this page's model made (the server's history, only upscales) */
  history: HistoryItem[];
  /** false until the history's first answer */
  historyLoaded: boolean;
  form: Form;
  /** the picture or clip to upscale (not kept across a reload: it is big) */
  source: Source | null;
  /** the last upscale */
  result: Result | null;
  /** a history item opened large */
  zoom: HistoryItem | null;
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
  form: { mode: "image", variant: "", scale: null, noise: null, tile: null, seed: null, crf: 16, options: {} },
  source: null,
  result: null,
  zoom: null,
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
  save("nsupscale.panels", state.panels);
  render();
}

/** The settings survive a reload (not the picture). */
export function saveForm(): void {
  save("nsupscale.form", state.form);
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>("nsupscale.panels", {});
  const f = load<Partial<Form> | null>("nsupscale.form", null);
  if (f) state.form = { ...state.form, ...f };
}
