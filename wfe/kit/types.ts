/** What the audio server answers (glue/serve/src/audio.rs): the shapes every audio page shares. */

export interface Defaults {
  seconds: number;
  max_seconds: number;
  /** the flow stage's steps (0: the engine has none) and guidance */
  steps: number;
  cfg: number;
  /** the most steps and guidance the server takes */
  max_steps?: number;
  max_cfg?: number;
  /** samples a second of what it returns */
  rate: number;
}

/** One of the engine's own per-request options (sent as `options`) */
export interface EngineOpt {
  name: string;
  value: string;
  help: string;
}

export interface Speech {
  voices: string[];
  languages: string[];
  /** styles the read by instructions */
  instructions: boolean;
  /** makes the voice from instructions alone */
  design: boolean;
  /** clones a recording */
  clone: boolean;
  clone_needs_text: boolean;
  /** a transcript of the recording makes a closer clone */
  clone_takes_text?: boolean;
  /** steers a cloned voice by instructions */
  direction?: boolean;
  /** the vocal events it reads inline in the text ("(laugh)", "[笑]" ...) */
  events?: string[];
  enrolled?: boolean;
  /** what a request must carry besides the text */
  requires?: "voice" | "instructions" | "reference" | null;
  speakers?: number;
}

export interface Info {
  model: string;
  /** the engine is running a request: what changes is not reported */
  busy?: boolean;
  arch?: string;
  /** whether it sings words */
  lyrics?: boolean;
  defaults?: Defaults;
  options?: EngineOpt[];
  report?: string[];
  saves?: boolean;
  /** a speech engine: its voices and what it takes (none: songs) */
  speech?: Speech | null;
  /** whether it hands its sound out as it is made */
  streams?: boolean;
  /** whether it makes a song from a recording (a cover, a repaint ...: `audio` in the request) */
  sources?: boolean;
  /** a speech recogniser (whisper): what it writes down (none: it does not transcribe) */
  recogniser?: Recogniser | null;
  /** a voice isolator: its look-ahead positions (a streaming model's) or its chunks (an offline one's) */
  isolator?: Isolator | null;
  /** a full-duplex speech model: a live conversation over /v1/realtime (none: it does not converse) */
  realtime?: Realtime | null;
}

/** what a recogniser takes (info.recogniser) */
export interface Recogniser {
  languages: string[];
  /** it times each word */
  words: boolean;
  /** it can write English whatever is spoken */
  translate: boolean;
}

export interface Isolator {
  lookahead_ms: number[];
  default_lookahead_ms: number | null;
  chunk_seconds: number | null;
  overlap_seconds: number | null;
}

/** POST internal_api/audio/isolate's answer */
export interface IsolateAnswer {
  created: number;
  data: { url: string; role: string; seconds?: number; rate?: number; format?: string }[];
  nextsycl: { took: number; seconds: number; rate: number; lookahead_ms: number | null };
}

/** what a live conversation model says of itself (info.realtime) */
export interface Realtime {
  input_rate: number;
  output_rate: number;
  /** a lockstep model's frame (one in, one out every frame_ms); 0: it answers when the user has finished */
  frame_ms: number;
  voices: string[];
  /** whether a saved voice can be spoken (cloned) */
  clone: boolean;
  languages: string[];
  tools: boolean;
}

/** A stretch or a word of a transcript, timed */
export interface Timed {
  start: number;
  end: number;
  text: string;
  probability?: number | null;
}

/** POST internal_api/v1/audio/transcriptions' answer */
export interface Transcript {
  model: string;
  text: string;
  language: string;
  duration: number;
  segments: Timed[];
  words: Timed[];
  created: number;
  nextsycl: { took: number; wh?: number | null; seconds: number };
  /** gap_s: the spoken stretches */
  spoken?: { start: number; end: number }[] | null;
}

export interface Progress {
  busy: boolean;
  prompt?: string;
  /** prompt | tokens | flow | decode */
  phase?: string;
  at?: number;
  of?: number;
  seconds?: number;
  want?: number;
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

/** A sound made here: a history entry (its WAV's settings) or a request's answer */
export interface Song {
  url: string;
  prompt: string;
  lyrics: string;
  seed: number;
  steps?: number;
  cfg?: number;
  /** seconds of sound */
  seconds: number;
  /** seconds it took to make */
  took?: number;
  wh?: number | null;
  model?: string;
  created: number;
  voice?: string | null;
  language?: string | null;
  instructions?: string | null;
  cloned?: boolean;
  /** the score (ABC) a song was sung over (YuE2) */
  score?: string | null;
}

export interface GenAnswer {
  created: number;
  data: Song[];
  nextsycl: { took: number; seconds: number; seed: number; steps: number; cfg: number; wh: number | null };
}

/** A saved voice (the server's voices library). */
export interface SavedVoice {
  name: string;
  /** what the sample says (none: an x-vector clone) */
  text?: string | null;
  description?: string | null;
  language?: string | null;
  kind: "clone" | "design";
  seconds: number;
  created: number;
  enrolled?: string[];
}

/** A failure that names the step it happened in ("loading the model", "speaking", "saving the voice") */
export interface StepError {
  step: string;
  message: string;
}
