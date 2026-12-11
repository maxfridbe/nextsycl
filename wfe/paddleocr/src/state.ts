/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { Form, Gpu, Info, Page, Progress, Reading } from "./types.js";

/** The elements PaddleOCR-VL reads, by the instructions it was trained on (the server's list is used when it sends one): id, instruction,
 *  title, and what comes back (a hint a chip carries) */
const ELEMENTS: [string, string, string][] = [
  ["ocr", "OCR:", "Text (the model's own)"],
  ["table", "Table Recognition:", "A table"],
  ["formula", "Formula Recognition:", "A formula → LaTeX"],
  ["chart", "Chart Recognition:", "A chart → its table"],
  ["seal", "Seal Recognition:", "A seal or stamp"],
  ["spotting", "Spotting:", "Text with its place"],
];

export const HINTS: Record<string, string> = {
  ocr: "the text of the page line by line, in reading order (no boxes, no Markdown)",
  table: "a table as HTML, spans kept - crop to the table (a whole page comes back as one table)",
  formula: "a formula as LaTeX - crop to the formula",
  chart: "a chart's data as a table - crop to the chart",
  seal: "the text of a seal or stamp, curved text too - crop to it",
  spotting: "each line of text with its box on the page (read up to 1.6 megapixels)",
};

export function elements(): [string, string, string][] {
  const p = state.info?.prompts;
  return p && p.length ? p.map((x) => [x.id, x.prompt, x.title]) : ELEMENTS;
}

/** The element a reading was made under (from its instruction), for the way it is shown */
export function elementOf(r: Reading | null): string {
  if (!r) return state.form.element;
  const hit = elements().find((e) => e[1] === (r.prompt ?? "").trim());
  return hit ? hit[0] : "ocr";
}

export type View = "doc" | "boxes" | "raw" | "text";

/** A rectangle being drawn on a page, in fractions of it */
export interface Crop {
  page: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  drawing: boolean;
}

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  history: Reading[];
  /** false until the history's first answer (a spinner stands in for the list) */
  historyLoaded: boolean;
  form: Form;
  pages: Page[];
  /** the page being cropped to an element, and the rectangle so far */
  crop: Crop | null;
  /** the reading shown (the last one, or one picked from the history), the pages it read and the element it was made for */
  result: Reading | null;
  resultPages: Page[];
  view: View;
  /** the page whose boxes are drawn (several pages) */
  boxPage: number;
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
  form: { element: "ocr", columns: true, guard: false, maxTokens: 4096, temperature: 0, seed: 0 },
  pages: [],
  crop: null,
  result: null,
  resultPages: [],
  view: "doc",
  boxPage: 0,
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
  save("nspocr.panels", state.panels);
  render();
}

export function saveForm(): void {
  save("nspocr.form", state.form);
  save("nspocr.view", state.view);
}

export function restorePreferences(): void {
  state.panels = load<Record<string, boolean>>("nspocr.panels", {});
  state.form = { ...state.form, ...load<Partial<Form>>("nspocr.form", {}) };
  state.view = load<View>("nspocr.view", "doc");
}

/** The instruction the form asks for: the element's own (the model takes no other); one this model does not have: its default */
export function promptText(): string {
  const all = elements();
  const p = all.find((x) => x[0] === state.form.element) ?? all[0];
  return p ? p[1] : "";
}
