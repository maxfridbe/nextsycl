/** What the image server answers (glue/serve/src/image.rs), the part this page uses. */
import type { MapName } from "./colormap.js";
import type { Source } from "./util.js";

export interface Info {
  model: string;
  loading?: boolean;
  arch?: string;
  /** the engine estimates depth (what makes this page the one served) */
  depth?: boolean;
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

/** A depth map made: the grey PNG (near bright), the depth range it was scaled over, the picture it came from (none: opened from the history) */
export interface Result {
  url: string;
  before: Source | null;
  width: number;
  height: number;
  /** the depth values (the model's own relative inverse depth) that became black and white */
  range: number[] | null;
  seconds: number | null;
  created: number;
}

/** The history's items (GET history): what the server keeps of each depth map */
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

export interface DepthAnswer {
  created: number;
  data: { width: number; height: number; model: string; range: number[]; url?: string; b64_json?: string }[];
  nextsycl: { seconds: number; wh?: number | null };
}

/** Which view of the result */
export type View = "depth" | "compare";

/** The form: what the depth model takes (a picture; the colour map is the page's own, applied to the grey map). */
export interface Form {
  map: MapName;
  /** far bright instead of near bright */
  invert: boolean;
  view: View;
}
