/** What the server sends (glue/serve/src/image.rs) and what the page keeps. */
import type { Raster } from "./layerkit/composite.js";

export interface Info {
  model: string;
  arch?: string;
  /** the model decomposes a picture into layers (the engine's `decomposes()`) */
  layers?: boolean;
  loading?: boolean;
}

export interface Progress {
  busy: boolean;
  loading?: boolean;
  phase?: string;
  /** the denoising step and the steps of the run */
  at?: number;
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

/** A picture given to decompose: a user's file, or a layer sent back in */
export interface Picture {
  name: string;
  /** a data URL: what the request carries and the <img> shows */
  url: string;
  width: number;
  height: number;
}

/** One RGBA layer as the page holds it */
export interface Layer {
  id: string;
  /** the server's place in the stack: 1 = bottom */
  index: number;
  label: string;
  /** a blob: URL the <img> shows */
  url: string;
  blob: Blob;
  raster: Raster;
  width: number;
  height: number;
  visible: boolean;
}

/** What one decomposition made (docs/api/image-layers.md, normalised by api.ts) */
export interface Result {
  /** bottom first, as the engine returns them (the page's order flag says how they are stacked) */
  layers: Layer[];
  /** the picture as the model reads it back (item 0 of the answer), when it came */
  readback: Layer | null;
  caption: string;
  /** the model wrote the caption (none was given) */
  captioned: boolean;
  width: number;
  height: number;
  seed: number;
  steps: number;
  seconds: number;
  wh: number | null;
  /** the browser's own time, request to last layer decoded */
  took: number;
}

/** One level of the trail: an input and what it was taken apart into */
export interface Level {
  title: string;
  input: Picture;
  result: Result | null;
}

export interface Form {
  layers: number;
  prompt: string;
  negative: string;
  steps: number;
  cfg: number;
  resolution: 640 | 1024;
  seed: number;
  cfgNormalize: boolean;
  useEn: boolean;
}
