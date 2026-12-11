/** What the server sends (glue/serve/src/image.rs) and what the page keeps. */

export interface Info {
  model: string;
  arch?: string;
  reads?: boolean;
  loading?: boolean;
  /** the instruction it answers by when none is given (the describer's own) */
  prompts?: { id: string; prompt: string; title: string }[];
}

export interface Progress {
  busy: boolean;
  reading?: boolean;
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

/** An answer: what POST /internal_api/ocr answers for a describer (and /internal_api/history keeps) */
export interface Reading {
  text: string;
  prompt?: string;
  pages?: number;
  tokens: number;
  prompt_tokens?: number;
  seconds: number;
  tok_s?: number;
  read_tok_s?: number;
  wh?: number | null;
  created?: number;
  kind?: string;
}

/** The picture asked about: its name and data URL */
export interface Picture {
  name: string;
  url: string;
  width: number;
  height: number;
}

/** One question and its answer, kept in this page (the picture's thumbnail goes with it) */
export interface Answer extends Reading {
  question: string;
  system: string;
  picture: string | null;
}

export interface Form {
  /** the question; empty: the model's own "Describe this picture in detail." */
  question: string;
  /** an optional system turn */
  system: string;
  /** tokens to write at most (the engine's own default is 512) */
  maxTokens: number;
  temperature: number;
  seed: number;
}
