/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import { Trail } from "./layerkit/trail.js";
import type { Order } from "./layerkit/composite.js";
import type { HistoryRun } from "./history.js";
import type { Form, Gpu, Info, Layer, Level, Progress } from "./types.js";

export type Compare = "side" | "slider";

/** A past run opened in the viewer: its layers are fetched and decoded when it opens */
export interface Viewer {
  run: HistoryRun;
  layers: Layer[] | null;
  /** the layer shown large (an index into layers) */
  at: number;
  error: string | null;
  /** the viewer's own layer visibility is on its layers (visible) */
}

export interface AppState {
  /** past decompositions of this model (the server's history, grouped by run) */
  history: HistoryRun[];
  historyError: string | null;
  viewer: Viewer | null;
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  form: Form;
  /** the levels: the picture given, then each layer sent back in; the one shown is the trail's cursor */
  trail: Trail<Level>;
  /** how the engine's list is stacked: it returns the bottom layer first; flippable for another model's convention */
  order: Order;
  /** the layer shown alone in the preview (its id), none: the composite of the visible ones */
  selected: string | null;
  compare: Compare;
  /** the slider's place, 0..100 (the share of the preview that shows the original) */
  split: number;
  dragging: boolean;
  busy: boolean;
  started: number | null;
  error: string | null;
  panels: Record<string, boolean>;
}

export const state: AppState = {
  history: [],
  historyError: null,
  viewer: null,
  info: null,
  progress: null,
  gpu: null,
  form: { layers: 4, prompt: "", negative: "", steps: 50, cfg: 4, resolution: 640, seed: 777, cfgNormalize: true, useEn: true },
  trail: new Trail<Level>(),
  order: "bottom-first",
  selected: null,
  compare: "side",
  split: 50,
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
  save("nslayers.panels", state.panels);
  render();
}

/** The settings are kept; the caption and the negative prompt are the user's words about one picture, so they are not */
export function saveForm(): void {
  const { prompt: _p, negative: _n, ...keep } = state.form;
  save("nslayers.form", keep);
  save("nslayers.order", state.order);
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>("nslayers.panels", {});
  state.form = { ...state.form, ...load<Partial<Form>>("nslayers.form", {}) };
  state.order = load<Order>("nslayers.order", "bottom-first") === "top-first" ? "top-first" : "bottom-first";
}

/** The level shown */
export const level = (): Level | undefined => state.trail.current;
