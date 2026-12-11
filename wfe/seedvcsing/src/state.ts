/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { ConvertAnswer, Gpu, Info, Made, Progress, SavedVoice } from "./types.js";

export interface Form {
  /** the recording to convert, a data: URL (not kept across reloads) */
  source: string;
  sourceName: string;
  /** a recording of the target voice, a data: URL */
  target: string;
  targetName: string;
  /** a saved voice's name ("": the recording above) */
  voice: string;
  seed: number | null;
  /** the model's own settings, as the user typed them ("": its default) */
  settings: Record<string, string>;
}

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  /** what this model made, newest first */
  history: Made[];
  historyLoaded: boolean;
  voices: SavedVoice[];
  form: Form;
  answer: ConvertAnswer | null;
  busy: boolean;
  status: string;
  error: string | null;
  panels: Record<string, boolean>;
}

export const state: AppState = {
  info: null, progress: null, gpu: null, history: [], historyLoaded: false, voices: [],
  form: { source: "", sourceName: "", target: "", targetName: "", voice: "", seed: null, settings: {} },
  answer: null, busy: false, status: "idle", error: null, panels: {},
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

const KEY = "nssvc";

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
  save(KEY + ".panels", state.panels);
  render();
}

/** The settings and the seed survive a reload (a recording is too big to keep). */
export function saveForm(): void {
  save(KEY + ".form", { seed: state.form.seed, settings: state.form.settings, voice: state.form.voice });
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>(KEY + ".panels", {});
  const f = load<Partial<Form> | null>(KEY + ".form", null);
  if (f) state.form = { ...state.form, seed: f.seed ?? null, settings: { ...(f.settings ?? {}) }, voice: f.voice ?? "" };
}
