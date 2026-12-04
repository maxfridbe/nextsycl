/** What the audio server answers (glue/serve/src/audio.rs). */

export interface Defaults {
  seconds: number;
  max_seconds: number;
  steps: number;
  cfg: number;
  /** the most steps and guidance the server takes */
  max_steps?: number;
  max_cfg?: number;
  /** samples a second of what it returns */
  rate: number;
}

export interface Info {
  model: string;
  /** the engine is running a request: what changes is not reported */
  busy?: boolean;
  arch?: string;
  /** whether it sings words */
  lyrics?: boolean;
  defaults?: Defaults;
  /** the engine's own per-request options (sent as `options`) */
  options?: { name: string; value: string; help: string }[];
  report?: string[];
  saves?: boolean;
  /** a speech engine: its voices and what it takes (none: songs) */
  speech?: Speech | null;
  /** whether it hands its sound out as it is made (a streamed answer plays before the end) */
  streams?: boolean;
  /** a full-duplex speech model: a live conversation over /v1/realtime (none: it does not converse) */
  realtime?: Realtime | null;
  /** a voice isolator: its look-ahead positions (a streaming model's) or its chunks (an offline one's) */
  isolator?: Isolator | null;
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
  /** steers a cloned voice by instructions (a recording and an instruction together: voice direction) */
  direction?: boolean;
  /** the vocal events it reads inline in the text ("(laugh)", "[笑]" ...) */
  events?: string[];
  /** speaks a saved voice enrolled for it (no encoder: the voice fitted beforehand - Voxtral TTS) */
  enrolled?: boolean;
  /** what a request must carry besides the text */
  requires?: "voice" | "instructions" | "reference" | null;
  /** the speakers a script may have, each its own saved voice ("Speaker 1: ...", "Speaker 2: ...": VibeVoice) */
  speakers?: number;
}

export interface Progress {
  busy: boolean;
  prompt?: string;
  /** prompt | tokens | flow | decode */
  phase?: string;
  at?: number;
  of?: number;
  seconds?: number;
  /** the length asked for */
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
  /** speech: the voice, language, instructions, whether it was cloned */
  voice?: string | null;
  language?: string | null;
  instructions?: string | null;
  cloned?: boolean;
}

export interface GenAnswer {
  created: number;
  data: Song[];
  nextsycl: { took: number; seconds: number; seed: number; steps: number; cfg: number; wh: number | null };
}

/** The form: every option a request can carry. */
export interface Form {
  prompt: string;
  lyrics: string;
  seconds: number;
  steps: number | null;
  cfg: number | null;
  seed: number | null;
  /** the engine's own options, by name (empty: not sent) */
  options: Record<string, string>;
  /** speech: the text to say, the voice, the language ("" auto), how to say it / the voice to make up */
  text: string;
  voice: string;
  language: string;
  instructions: string;
  /** speech: the recording to clone (not kept across reloads) and its transcript */
  refAudio: string;
  refName: string;
  refText: string;
  /** speech by a script of several speakers: the saved voice of each, in order (empty: one voice speaks) */
  voices?: string[];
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
  /** the architectures it is enrolled for (a model without an encoder speaks it: voxtral-tts) */
  enrolled?: string[];
}

/** An enrolment job (the front door's audio.voices.enroll), as audio.status answers it */
export interface EnrollJob {
  id: string;
  label: string;
  /** the saved voice it enrolls */
  voice?: string;
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  stage?: string;
  waiting_for?: string | null;
  progress?: { at?: number; of?: number; seconds?: number } | null;
  result?: { voice?: string; model?: string; gpu?: number; seconds?: number } | null;
  error?: { message: string } | null;
}

/** The front door's enrolments (none: the page is not opened through it) */
export interface EnrollState {
  models: { id: string; arch: string; title?: string; enabled: boolean }[];
  jobs: EnrollJob[];
}
