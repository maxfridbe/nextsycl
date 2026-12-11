/** What the server sends (glue/serve/src/image.rs) and what the page keeps. */

export interface Info {
  model: string;
  arch?: string;
  vectorize?: boolean;
  loading?: boolean;
}

export interface Progress {
  busy: boolean;
  phase?: string;
  /** the SVG so far (the image server's /internal_api/progress while a vectorizer writes) */
  text?: string;
  tokens?: number;
  of?: number;
  seconds?: number;
  waiting?: number;
}

export interface Gpu {
  name: string;
  vram_used_mb: number;
  vram_total_mb: number;
  power_w?: number | null;
  temp_pkg?: number | null;
}

/** One drawing: what POST /internal_api/svg answers */
export interface Drawn {
  svg: string;
  closed: boolean;
  truncated: boolean;
  repaired: boolean;
  valid: boolean;
  parse_error: string | null;
  tokens: number;
  /** the sequence length the engine held the request to */
  max_length?: number;
  prompt_tokens: number;
  prompt_seconds: number;
  seconds: number;
  tok_s: number;
  pp_tok_s: number;
  wh: number | null;
  /** the picture it was made from (a data URL), its size */
  picture: string;
  width: number;
  height: number;
}

export interface Form {
  temperature: number;
  maxTokens: number;
  seed: number;
}
