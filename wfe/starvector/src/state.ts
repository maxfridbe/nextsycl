/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { Drawn, Form, Gpu, Info, Progress } from "./types.js";

export type View = "side" | "overlay" | "code";

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  form: Form;
  /** the picture given (a data URL) and its size */
  picture: { name: string; url: string; width: number; height: number } | null;
  /** the drawings made in this page, newest first (the first one shown unless another is picked) */
  drawn: Drawn[];
  shown: number;
  view: View;
  dragging: boolean;
  busy: boolean;
  started: number | null;
  error: string | null;
  panels: Record<string, boolean>;
}

export const state: AppState = {
  info: null,
  progress: null,
  gpu: null,
  form: { sample: true, beams: 2, topP: 0.9, temperature: 1, repetitionPenalty: 1, maxLength: 0, seed: 0 },
  picture: null,
  drawn: [],
  shown: 0,
  view: "side",
  dragging: false,
  busy: false,
  started: null,
  error: null,
  panels: {},
};

type Listener = () => void;
let listener: Listener | null = null;

export function onRender(fn: Listener): void {
  listener = fn;
}

export function render(): void {
  listener?.();
}

/* Every storage access is wrapped: a private window throws, and the page has to work there too. */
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
  return state.panels[id] ?? true;
}

export function togglePanel(id: string): void {
  state.panels[id] = !panelOpen(id);
  save("nssv.panels", state.panels);
  render();
}

export function saveForm(): void {
  save("nssv.form", state.form);
  save("nssv.view", state.view);
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>("nssv.panels", {});
  state.form = { ...state.form, ...load<Partial<Form>>("nssv.form", {}) };
  state.view = load<View>("nssv.view", "side");
}
