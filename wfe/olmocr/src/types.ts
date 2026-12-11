/** What the server sends (glue/serve/src/image.rs) and what the page keeps. */

export interface Info {
  model: string;
  arch?: string;
  reads?: boolean;
  max_pages?: number;
  loading?: boolean;
  /** the instruction the model was trained on (its only one) */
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

/** A page given: its name and data URL */
export interface Page {
  name: string;
  url: string;
  width: number;
  height: number;
}

/** What olmOCR-2 takes: its instruction is fixed (the one it was trained on), so only these */
export interface Form {
  /** find blocks set side by side (a gutter between) and read each on its own */
  columns: boolean;
  /** tokens to write at most, a page (olmOCR's own: 8000) */
  maxTokens: number;
  temperature: number;
  seed: number;
}
