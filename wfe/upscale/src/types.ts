/** What the image server answers (glue/serve/src/image.rs), the part this page uses. */
import type { Source } from "./util.js";

/** One variant an upscaler offers: its scales and denoise levels (image.info's upscale list, from the engine) */
export interface UpscaleVariant {
  variant: string;
  about: string;
  scales: number[];
  /** the denoise levels it takes (empty: none) */
  noise?: number[];
}

export interface EngineOption {
  name: string;
  value: string;
  help: string;
}

export interface Info {
  model: string;
  loading?: boolean;
  arch?: string;
  /** the variants, scales and denoise levels this card offers */
  upscale?: UpscaleVariant[];
  /** the engine upscales a clip as one stream (FlashVSR, SeedVR2) */
  clips?: boolean;
  /** the engine's own per-request options (FlashVSR: sparse_ratio, local_range, color_fix) */
  options?: EngineOption[];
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

/** An upscale made: the picture or clip, and the source it came from (the "before") */
export interface Result {
  kind: "image" | "video";
  url: string;
  before: Source;
  width: number;
  height: number;
  variant: string;
  scale: number;
  noise: number | null;
  seconds: number;
  wh?: number | null;
  tiles?: number;
  tile?: number;
  frames?: number;
  fps?: string;
  created: number;
}

/** The history's items (GET history): what the server keeps of each result; `kind` names what made it */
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

export interface UpscaleAnswer {
  created: number;
  data: { width: number; height: number; variant: string; scale: number; noise?: number | null; url?: string; b64_json?: string; frames?: number; fps?: string }[];
  nextsycl: { seconds: number; wh?: number | null; tiles?: number; tile?: number; frames?: number };
}

/** The form: what this card's engine takes. `null` is the engine's own default. */
export interface Form {
  /** a picture, or a clip (video.upscale) */
  mode: "image" | "clip";
  variant: string;
  scale: number | null;
  noise: number | null;
  /** the tile's side in input pixels (a tile-based upscaler: Real-ESRGAN, waifu2x) */
  tile: number | null;
  /** the noise's seed (FlashVSR) */
  seed: number | null;
  /** the clip's H.264 quality: lower is better and bigger */
  crf: number;
  /** the engine's per-request options by name; empty: its default */
  options: Record<string, string>;
}
