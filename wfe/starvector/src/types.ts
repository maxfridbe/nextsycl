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
  /** the model's own sampling: beams, sampled with top_p and temperature (false: the most likely tokens) */
  sample: boolean;
  beams: number;
  topP: number;
  temperature: number;
  repetitionPenalty: number;
  /** the sequence's length at most (the picture's 257 rows and the prompt counted in); 0: derived from the picture (4096 to 8192) */
  maxLength: number;
  seed: number;
}
