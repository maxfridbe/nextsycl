/** What the server sends (glue/serve/src/image.rs) and what the page keeps. */

export interface Info {
  model: string;
  arch?: string;
  reads?: boolean;
  max_pages?: number;
  loading?: boolean;
  /** the instructions the model reads by (the first its default) */
  prompts?: { id: string; prompt: string; title: string }[];
}

export interface Progress {
  busy: boolean;
  reading?: boolean;
  pages?: number;
  text?: string;
  tokens?: number;
  seconds?: number;
  waiting?: number;
}

export interface Gpu {
  name: string;
  vram_used_mb: number;
  vram_total_mb: number;
  power_w?: number | null;
  temp_pkg?: number | null;
  temp_vram?: number | null;
}

/** A reading: what POST /internal_api/ocr answers (and /internal_api/history keeps) */
export interface Reading {
  text: string;
  prompt?: string;
  pages: number;
  tokens: number;
  prompt_tokens?: number;
  seconds: number;
  tok_s?: number;
  read_tok_s?: number;
  wh?: number | null;
  created?: number;
  kind?: string;
}

/** A page given: its name and data URL (kept for the boxes view) */
export interface Page {
  name: string;
  url: string;
  width: number;
  height: number;
  /** before a crop: the picture the page was cut from (the crop can be undone) */
  original?: string;
}

export interface Form {
  /** the element to read: an instruction the model was trained on (ids from the server; custom is not offered: the instruction is fixed) */
  element: string;
  /** find blocks set side by side and read each on its own */
  columns: boolean;
  /** no 35 tokens repeated (off by default: the model's own loop cut still runs) */
  guard: boolean;
  maxTokens: number;
  temperature: number;
  seed: number;
}
