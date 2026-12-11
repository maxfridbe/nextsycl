/** What the converter's server answers (glue/serve/src/audio.rs). */

export interface Option {
  name: string;
  value: string;
  help: string;
}

export interface Converter {
  max_source_seconds: number;
  max_target_seconds: number;
  rate: number;
}

export interface Info {
  model: string;
  arch?: string;
  busy?: boolean;
  /** the engine's own per-request options (sent as `options`) */
  options?: Option[];
  /** the model's limits (none: it does not convert) */
  converter?: Converter | null;
}

/** POST internal_api/audio/styletransfer's answer */
export interface ConvertAnswer {
  created: number;
  data: { url: string; seconds?: number; rate?: number; format?: string }[];
  nextsycl: { took: number; seconds: number; rate: number; seed?: number; voice?: string | null };
}

/** One converted recording, from the history (every model's: the page keeps its own model's) */
export interface Made {
  url: string;
  prompt: string;
  model?: string;
  seed?: number;
  seconds: number;
  took?: number;
  voice?: string | null;
  created: number;
}

export interface Progress {
  busy: boolean;
  phase?: string;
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

export interface SavedVoice {
  name: string;
  seconds: number;
}
