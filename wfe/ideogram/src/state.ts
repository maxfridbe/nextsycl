/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { Form, Given, Gpu, Info, Picture, Progress } from "./types.js";

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  history: Picture[];
  /** false until the history's first answer */
  historyLoaded: boolean;
  form: Form;
  /** the last request's pictures */
  results: Picture[];
  /** the picture opened large */
  zoom: Picture | null;
  /** an edit's reference pictures: the first sets the canvas (not kept across a reload: they are big) */
  pictures: Given[];
  busy: boolean;
  /** when the click was (performance.now()), while a request runs */
  started: number | null;
  status: string;
  error: string | null;
  /** which collapsible regions are open, by panel id. Persisted. */
  panels: Record<string, boolean>;
  /** what "use as prompt" did to a picture (its url): the note beside its caption */
  used: string | null;
}

export const state: AppState = {
  info: null,
  progress: null,
  gpu: null,
  history: [],
  historyLoaded: false,
  form: { prompt: "", width: 1024, height: 1024, steps: null, n: 1, seed: null, magic: true },
  results: [],
  zoom: null,
  pictures: [],
  busy: false,
  started: null,
  status: "idle",
  error: null,
  panels: {},
  used: null,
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
  save("nsideo.panels", state.panels);
  render();
}

/** The form survives a reload (the prompt and every setting). */
export function saveForm(): void {
  save("nsideo.form", state.form);
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>("nsideo.panels", {});
  const f = load<Partial<Form> | null>("nsideo.form", null);
  if (f) state.form = { ...state.form, ...f };
}
