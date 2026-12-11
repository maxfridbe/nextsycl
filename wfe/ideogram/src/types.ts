/** What the image server answers (glue/serve/src/image.rs), the part this page uses. */

export interface Defaults {
  width: number;
  height: number;
  steps: number;
}

export interface Info {
  model: string;
  loading?: boolean;
  arch?: string;
  edits?: boolean;
  grid?: number;
  sizes?: { ratios: string[]; pixels: number[] } | null;
  defaults?: Defaults;
  /** the engine's own per-request options: `magic-prompt` is what makes this page the one served */
  options?: { name: string; value: string; help: string }[];
  /** the most pictures an edit takes */
  max_pictures?: number;
}

export interface Progress {
  busy: boolean;
  loading?: boolean;
  prompt?: string;
  picture?: number;
  pictures?: number;
  at?: number;
  of?: number;
  seconds?: number;
  waiting?: number;
}

export interface Gpu {
  name: string;
  vram_used_mb: number;
  vram_total_mb: number;
  power_w: number | null;
  temp_pkg: number | null;
  temp_vram: number | null;
}

export interface Picture {
  url: string;
  prompt: string;
  /** the JSON caption the model read when the magic prompt rewrote the request's prompt; null: it ran as written */
  caption: string | null;
  seed: number;
  steps: number;
  width: number;
  height: number;
  seconds: number;
  wh?: number | null;
  /** the pictures it was made from (an edit) */
  pictures?: number;
  created: number;
}

/** The history's items (GET history): what the server keeps of each picture */
export interface HistoryItem {
  url: string;
  prompt: string;
  revised_prompt?: string | null;
  modified_prompt?: string | null;
  seed: number;
  steps: number;
  width: number;
  height: number;
  seconds: number;
  wh?: number | null;
  pictures?: number;
  created: number;
}

export interface GenAnswer {
  created: number;
  data: { url?: string; seed: number; revised_prompt: string; modified_prompt?: string; magic_prompt?: boolean; width?: number; height?: number }[];
  nextsycl: { seconds: number; steps: number; seed: number; wh: number | null };
}

/** The form: what Ideogram takes. */
export interface Form {
  prompt: string;
  width: number;
  height: number;
  steps: number | null;
  n: number;
  seed: number | null;
  /** the magic prompt (text to image only) */
  magic: boolean;
}

/** A picture given to an edit: a data: URL and its size */
export interface Given {
  url: string;
  name: string;
  w: number;
  h: number;
}
