/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { Form, Gpu, Info, Page, Progress, Reading } from "./types.js";

/** The reading shown: the rendered Markdown beside the model's own text, or either alone, or the text without markup */
export type View = "side" | "doc" | "raw" | "text";

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  history: Reading[];
  /** false until the history's first answer (a spinner stands in for the list) */
  historyLoaded: boolean;
  form: Form;
  pages: Page[];
  /** the reading shown (the last one, or one picked from the history) */
  result: Reading | null;
  view: View;
  /** the model's instruction, open to read */
  showPrompt: boolean;
  dragging: boolean;
  busy: boolean;
  /** what is being done besides the reading itself (rendering a PDF, page 3 of 12) */
  note: string | null;
  /** page by page: the pages read so far (with their <PAGE> marks), and which page is being read */
  partial: string;
  pageAt: number;
  started: number | null;
  error: string | null;
  panels: Record<string, boolean>;
}

export const state: AppState = {
  info: null,
  progress: null,
  gpu: null,
  history: [],
  historyLoaded: false,
  form: { columns: true, maxTokens: 8000, temperature: 0, seed: 0 },
  pages: [],
  result: null,
  view: "side",
  showPrompt: false,
  dragging: false,
  busy: false,
  note: null,
  partial: "",
  pageAt: 0,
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
  save("nsolm.panels", state.panels);
  render();
}

export function saveForm(): void {
  save("nsolm.form", state.form);
  save("nsolm.view", state.view);
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>("nsolm.panels", {});
  state.form = { ...state.form, ...load<Partial<Form>>("nsolm.form", {}) };
  state.view = load<View>("nsolm.view", "side");
}

/** The model's instruction as the server reports it (its only one); the engine uses its own when none is sent */
export function instruction(): string {
  return state.info?.prompts?.[0]?.prompt ?? "";
}
