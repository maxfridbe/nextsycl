/** What the 3D server answers (glue/serve/src/model3d.rs): the shapes every 3D page shares. */
import type { EngineOpt, Gpu, Progress, StepError } from "../kit/types.js";

export type { EngineOpt, Gpu, Progress, StepError };

export interface Abilities {
  generate: boolean;
  texture: boolean;
  /** pictures it takes (several views of the object) */
  views: number;
  rig: boolean;
  animate: boolean;
  splats?: boolean;
  /** refines a coarse mesh (Hi3D) */
  refine?: boolean;
}

export interface Defaults {
  steps: number;
  cfg: number;
  resolution: number;
  faces: number;
  texture_size: number;
  frames: number;
  fps: number;
}

export interface Info {
  model: string;
  arch?: string;
  busy?: boolean;
  abilities?: Abilities;
  defaults?: Defaults;
  options?: EngineOpt[];
  report?: string[];
  saves?: boolean;
}

/** The camera a splatting model says the picture was seen from (the server's camera_json; the PLY's frame) */
export interface ResultCamera {
  yaw?: number;
  pitch?: number;
  radius?: number;
  fov?: number;
  projection?: string;
  eye?: number[];
  target?: number[];
  up?: number[];
}

/** A result made here (its settings from the sidecar JSON) */
export interface Made {
  url: string;
  picture?: string;
  model?: string;
  arch?: string;
  seed?: number;
  steps?: number;
  cfg?: number;
  resolution?: number;
  faces?: number;
  triangles?: number;
  /** splats made (a PLY) */
  gaussians?: number;
  kind?: "mesh" | "splats";
  camera?: ResultCamera | null;
  texture?: boolean;
  textured?: boolean;
  rigged?: number | null;
  animated?: number | null;
  prompt?: string | null;
  frames?: number;
  views?: (string | null)[];
  /** a splatting model's request options as given back */
  options?: Record<string, unknown>;
  bytes?: number;
  took?: number;
  wh?: number | null;
  created?: number;
}

export interface Answer {
  created: number;
  data: Made[];
}

/** A picture chosen for the request */
export interface Pic {
  name: string;
  data: string;
  side: string;
}

/** The viewer's toggles */
export interface ViewState {
  wire: boolean;
  flat: boolean;
  skeleton: boolean;
  playing: boolean;
}
