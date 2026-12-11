/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { Answer, Form, Gpu, Info, Picture, Progress, Reading } from "./types.js";

/** Questions a chip fills in: what the describer is used for (the first is its own default) */
export const QUESTIONS: [string, string][] = [
  ["Describe", "Describe this picture in detail."],
  ["Write a prompt", "Write a detailed text-to-image prompt that would recreate this picture. Reply with the prompt only."],
  ["Read the text", "Read all the text in this picture exactly as written."],
  ["List what is in it", "List the objects, people and text you can see, one per line."],
  ["Style and mood", "Describe the style, lighting, colours and mood of this picture."],
];

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  /** the answers the server has kept (newest first), without their pictures */
  history: Reading[];
  /** false until the history's first answer (a spinner stands in for the list) */
  historyLoaded: boolean;
  form: Form;
  picture: Picture | null;
  /** the questions asked in this page, oldest first, each with its picture and answer */
  thread: Answer[];
  /** an answer picked from the history (shown in place of the thread's last) */
  shown: Reading | null;
  dragging: boolean;
  busy: boolean;
  started: number | null;
  error: string | null;
  panels: Record<string, boolean>;
  showSystem: boolean;
}

export const state: AppState = {
  info: null,
  progress: null,
  gpu: null,
  history: [],
  historyLoaded: false,
  form: { question: "", system: "", maxTokens: 512, temperature: 0, seed: 0 },
  picture: null,
  thread: [],
  shown: null,
  dragging: false,
  busy: false,
  started: null,
  error: null,
  panels: {},
  showSystem: false,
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
  save("nsq3vl.panels", state.panels);
  render();
}

export function saveForm(): void {
  save("nsq3vl.form", state.form);
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>("nsq3vl.panels", {});
  state.form = { ...state.form, ...load<Partial<Form>>("nsq3vl.form", {}) };
}
