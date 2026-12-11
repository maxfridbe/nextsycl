/** What the image server answers (glue/serve/src/image.rs), the part this page uses. */
import type { Source } from "./util.js";

export interface Info {
  model: string;
  loading?: boolean;
  arch?: string;
  /** the engine removes backgrounds (what makes this page the one served) */
  remove_background?: boolean;
  /** the server keeps files (results are linked, not sent as base64) */
  saves?: boolean;
}

export interface Progress {
  busy: boolean;
  loading?: boolean;
  prompt?: string;
  at?: number;
  of?: number;
  phase?: string;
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

/** A cutout made: the RGBA picture, its mask, and the picture it came from */
export interface Result {
  /** the RGBA PNG (the picture's own colours, the mask as alpha) */
  url: string;
  /** the 8-bit mask */
  maskUrl: string;
  before: Source;
  width: number;
  height: number;
  /** the hard (0 / 255) mask was asked for */
  hard: boolean;
  seconds: number;
  created: number;
}

/** The history's items (GET history): what the server keeps of each cutout (the mask is its file's `-mask` twin) */
export interface HistoryItem {
  kind?: string;
  url: string;
  prompt: string;
  width: number;
  height: number;
  seconds: number;
  wh?: number | null;
  created: number;
}

export interface CutoutAnswer {
  created: number;
  data: { width: number; height: number; model: string; url?: string; b64_json?: string; mask_url?: string; mask_b64_json?: string }[];
  nextsycl: { seconds: number };
}

/** What the card is shown on, behind the cutout */
export type Backdrop = "checker" | "white" | "black" | "green";

/** Which view of the result */
export type View = "cutout" | "mask" | "compare";

/** The form: what a background remover takes. */
export interface Form {
  /** rembg's post_process_mask: a hard 0 / 255 mask (opening, blur, threshold) */
  hard: boolean;
  backdrop: Backdrop;
  view: View;
}
