/** A live conversation with a full-duplex speech model (lifted from wfe/audio/src/converse.ts and made a class a page makes
 *  one of): the microphone streamed to the server's internal_api/v1/realtime WebSocket (OpenAI Realtime's events,
 *  docs/api/realtime.md), its spoken answers played as they come, the running transcript. Opened through the front door
 *  (/open/<id>/) the socket goes to /open/<id>/v1/realtime, which the door passes on; on the model's own server to /v1/realtime.
 *
 *  A lockstep model (frame_ms > 0: Haru-4B) answers every 133 ms frame of the microphone with one of its own, silence
 *  included, in one long response: nothing is stopped when the user speaks (the model hears it and stops itself), its audio
 *  plays behind a short jitter buffer that catches up after a burst (quiet frames dropped past 0.35 s queued, any past 1 s),
 *  and its text is split into lines where the user spoke.
 *
 *  What the session asks for is a SessionCfg (kit/realtime.ts), built by the page from its form. */
import { sessionUpdate, textTurn } from "./realtime.js";
import type { SessionCfg } from "./realtime.js";

export interface Line {
  role: "user" | "assistant" | "tool" | "note";
  text: string;
  id: string;
  /** an answer: in progress, done, cut short by the user */
  status?: "live" | "done" | "cut";
  /** seconds of the user's speech, or of the answer's audio */
  seconds?: number;
}

export interface Talk {
  on: boolean;
  connecting: boolean;
  /** listening | you are speaking | thinking | speaking */
  phase: string;
  lines: Line[];
  /** the microphone's level, 0..1 */
  level: number;
  error: string | null;
  /** first audio after the user stopped (s), the last answer's */
  latency: number | null;
}

const OUT_RATE = 24000;
/** a lockstep model's audio plays this far behind (s): its frames come every 133 ms, give or take the network */
const JITTER = 0.2;
/** lockstep: queued further ahead than this (s), its quiet frames are dropped; further than BACKLOG, any frame */
const CATCHUP = JITTER + 0.15;
const BACKLOG = 1.0;

const CAPTURE = `class Cap extends AudioWorkletProcessor {
  process(inputs) { const c = inputs[0] && inputs[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; }
}
registerProcessor("ns-capture", Cap);`;

function b64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function unb64(s: string): Uint8Array {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export class Conversation {
  readonly talk: Talk = { on: false, connecting: false, phase: "", lines: [], level: 0, error: null, latency: null };
  private ws: WebSocket | null = null;
  private ctx: AudioContext | null = null;
  private mic: MediaStream | null = null;
  private node: AudioWorkletNode | null = null;
  private pending: Float32Array[] = [];
  private pendingLen = 0;
  /** the answer playing: its sources, when it started, the samples scheduled */
  private sources: AudioBufferSourceNode[] = [];
  private playhead = 0;
  private playing: { id: string; start: number; samples: number } | null = null;
  private stoppedAt = 0;
  /** lockstep: the user spoke since the model's last text (its next text starts a new line), and the lines made */
  private splitNext = false;
  private part = 0;

  /** `render`: repaint the page; `lockstep`: whether the model answers a frame a frame; `session`: the session the page's
   *  form asks for now (called at the start with the microphone's rate, and when a setting changes while it runs) */
  constructor(private render: () => void, private lockstep: () => boolean, private session: (rate: number) => SessionCfg) {}

  private send(v: unknown): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(v));
  }

  private line(role: Line["role"], text: string, id: string, status?: Line["status"]): Line {
    const l: Line = { role, text, id, status };
    const lines = this.talk.lines;
    lines.push(l);
    if (lines.length > 200) lines.splice(0, lines.length - 200);
    return l;
  }

  private find(id: string): Line | undefined {
    const lines = this.talk.lines;
    for (let i = lines.length - 1; i >= 0; i--) {
      const l = lines[i];
      if (l && l.id === id) return l;
    }
    return undefined;
  }

  /** The microphone's frames: every ~80 ms one append (16-bit PCM at the context's rate) */
  private onFrame(f: Float32Array): void {
    let e = 0;
    for (const x of f) e += x * x;
    const lvl = Math.min(1, Math.sqrt(e / Math.max(f.length, 1)) * 6);
    this.talk.level = 0.8 * this.talk.level + 0.2 * lvl;
    this.pending.push(f);
    this.pendingLen += f.length;
    if (!this.ctx || this.pendingLen < this.ctx.sampleRate * 0.08) return;
    const pcm = new Int16Array(this.pendingLen);
    let o = 0;
    for (const p of this.pending) {
      for (const x of p) pcm[o++] = Math.max(-32768, Math.min(32767, Math.round(x * 32767)));
    }
    this.pending = [];
    this.pendingLen = 0;
    this.send({ type: "input_audio_buffer.append", audio: b64(new Uint8Array(pcm.buffer)) });
  }

  /** An answer's audio (16-bit PCM at 24 kHz), queued after what is playing */
  private play(id: string, delta: string): void {
    const ctx = this.ctx;
    if (!ctx) return;
    const bytes = unb64(delta);
    const pcm = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1);
    if (pcm.length === 0) return;
    const buf = ctx.createBuffer(1, pcm.length, OUT_RATE);
    const ch = buf.getChannelData(0);
    let e = 0;
    pcm.forEach((x, i) => { ch[i] = x / 32768; e += (ch[i] ?? 0) * (ch[i] ?? 0); });
    const lock = this.lockstep();
    // lockstep: the queue stays near the jitter buffer. Frames that came in a burst (the prompt's start, a stall on the
    // network or the server) would otherwise stay queued and delay everything it says afterwards by as much: past
    // CATCHUP a quiet frame is dropped, past BACKLOG any frame (as the release's client drops its oldest audio)
    if (lock && this.playhead > 0) {
      const ahead = this.playhead - ctx.currentTime;
      // quiet: under -40 dBFS
      const quiet = Math.sqrt(e / pcm.length) < 0.01;
      if (ahead > BACKLOG || (ahead > CATCHUP && quiet)) return;
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    // lockstep: a steady stream of frames, played behind a jitter buffer (again after an underrun)
    const at = lock ? (this.playhead < ctx.currentTime + 0.01 ? ctx.currentTime + JITTER : this.playhead) : Math.max(ctx.currentTime + 0.04, this.playhead);
    src.start(at);
    src.onended = () => {
      this.sources = this.sources.filter((s) => s !== src);
      if (this.sources.length === 0 && this.talk.phase === "speaking") {
        this.talk.phase = "listening";
        this.render();
      }
    };
    this.sources.push(src);
    this.playhead = at + buf.duration;
    if (!this.playing || this.playing.id !== id) {
      this.playing = { id, start: at, samples: 0 };
      if (this.stoppedAt > 0) {
        this.talk.latency = Math.max(0, at - this.stoppedAt);
        this.stoppedAt = 0;
      }
    }
    this.playing.samples += pcm.length;
    if (!lock) this.talk.phase = "speaking";
  }

  /** A lockstep model's text: a new line after the user spoke, else the running one */
  private lockstepText(id: string, delta: string): void {
    const talk = this.talk;
    // a silent frame after its words: it has stopped
    if (!delta.trim() && talk.phase === "it is speaking") talk.phase = "listening";
    let l = this.find(`${id}#${this.part}`);
    if (!l || this.splitNext) {
      if (!delta.trim()) return;
      if (l) l.status = "done";
      this.part += 1;
      this.splitNext = false;
      l = this.line("assistant", "", `${id}#${this.part}`, "live");
    }
    l.text += delta;
    if (delta.trim()) talk.phase = "it is speaking";
  }

  /** The user cut in: what plays stops, and the server hears how much of the answer was heard */
  private bargeIn(): void {
    const ctx = this.ctx;
    if (!ctx || !this.playing) return;
    const heard = Math.max(0, Math.min(ctx.currentTime - this.playing.start, this.playing.samples / OUT_RATE));
    const total = this.playing.samples / OUT_RATE;
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        /* already ended */
      }
    }
    this.sources = [];
    this.playhead = 0;
    if (heard < total - 0.05) {
      this.send({ type: "conversation.item.truncate", item_id: `msg_${this.playing.id}`, content_index: 0, audio_end_ms: Math.round(heard * 1000) });
      const l = this.find(this.playing.id);
      if (l) l.status = "cut";
    }
    this.playing = null;
  }

  private onEvent(v: Record<string, unknown>): void {
    const talk = this.talk;
    const lock = this.lockstep();
    const t = String(v.type ?? "");
    const id = String((v.response_id as string) ?? ((v.response as Record<string, unknown>)?.id as string) ?? "");
    switch (t) {
      case "session.created":
      case "session.updated":
        talk.connecting = false;
        talk.on = true;
        if (!talk.phase) talk.phase = "listening";
        break;
      case "input_audio_buffer.speech_started":
        // lockstep: the model heard it too and stops itself if it wants to; nothing is cut here
        if (!lock) this.bargeIn();
        talk.phase = "you are speaking";
        this.splitNext = true;
        this.line("user", "", String(v.item_id ?? `u${Date.now()}`), "live");
        break;
      case "input_audio_buffer.speech_stopped": {
        if (lock) {
          const l = this.find(String(v.item_id ?? ""));
          if (l) l.status = "done";
          talk.phase = "listening";
          break;
        }
        talk.phase = "thinking";
        if (this.ctx) this.stoppedAt = this.ctx.currentTime;
        break;
      }
      case "input_audio_buffer.committed": {
        const l = this.find(String(v.item_id ?? ""));
        if (l) l.status = "done";
        break;
      }
      case "response.created":
        if (lock) {
          talk.phase = "listening";
          this.splitNext = true;
        } else this.line("assistant", "", id, "live");
        break;
      case "response.audio_transcript.delta":
      case "response.output_audio_transcript.delta":
      case "response.text.delta":
      case "response.output_text.delta": {
        if (lock) {
          this.lockstepText(id, String(v.delta ?? ""));
          break;
        }
        const l = this.find(id) ?? this.line("assistant", "", id, "live");
        l.text += String(v.delta ?? "");
        break;
      }
      case "response.audio.delta":
      case "response.output_audio.delta":
        this.play(id, String(v.delta ?? ""));
        break;
      case "response.function_call_arguments.done":
        this.line("tool", `${String(v.name)}(${String(v.arguments)})`, String(v.call_id ?? ""), "done");
        break;
      case "response.done": {
        const r = v.response as Record<string, unknown>;
        const l = this.find(lock ? `${String(r?.id ?? "")}#${this.part}` : String(r?.id ?? ""));
        if (l) {
          l.status = r?.status === "completed" ? (l.status === "cut" ? "cut" : "done") : "cut";
          const ns = r?.nextsycl as Record<string, unknown> | undefined;
          if (ns?.audio_ms) l.seconds = Number(ns.audio_ms) / 1000;
        }
        if (talk.phase === "thinking") talk.phase = "listening";
        break;
      }
      case "error":
        talk.error = String((v.error as Record<string, unknown>)?.message ?? "error");
        break;
    }
    this.render();
  }

  /** The socket's address: beside the page (the door's /open/<id>/ or the server's own /) */
  private url(): string {
    const u = new URL("internal_api/v1/realtime", location.href);
    u.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    return u.toString();
  }

  async start(): Promise<void> {
    const talk = this.talk;
    if (talk.on || talk.connecting) return;
    talk.error = null;
    talk.connecting = true;
    this.render();
    try {
      // the context first, inside the click (a browser starts one made later, after the permission prompt, suspended)
      const ctx = new AudioContext();
      this.ctx = ctx;
      this.mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
      if (!this.ctx) throw new Error("stopped");
      if (ctx.state !== "running") await ctx.resume();
      const mod = URL.createObjectURL(new Blob([CAPTURE], { type: "text/javascript" }));
      await ctx.audioWorklet.addModule(mod);
      URL.revokeObjectURL(mod);
      const srcNode = ctx.createMediaStreamSource(this.mic);
      this.node = new AudioWorkletNode(ctx, "ns-capture");
      this.node.port.onmessage = (e: MessageEvent) => this.onFrame(e.data as Float32Array);
      srcNode.connect(this.node);
    } catch (e) {
      talk.connecting = false;
      talk.error = `the microphone: ${String(e)} (a page over plain http on another machine may not get one: open it as localhost or over https)`;
      this.stop();
      return;
    }
    this.ws = new WebSocket(this.url());
    this.ws.onopen = () => this.send({ type: "session.update", session: sessionUpdate(this.session(this.ctx?.sampleRate ?? 48000)) });
    this.ws.onmessage = (e: MessageEvent) => {
      try {
        this.onEvent(JSON.parse(String(e.data)) as Record<string, unknown>);
      } catch {
        /* not JSON */
      }
    };
    this.ws.onerror = () => {
      talk.error = "the conversation's connection failed";
      this.render();
    };
    this.ws.onclose = () => {
      if (talk.on || talk.connecting) this.stop();
    };
  }

  stop(): void {
    const talk = this.talk;
    this.splitNext = false;
    this.playhead = 0;
    talk.on = false;
    talk.connecting = false;
    talk.phase = "";
    talk.level = 0;
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        /* ended */
      }
    }
    this.sources = [];
    this.playing = null;
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        /* closed */
      }
    }
    this.ws = null;
    this.node?.disconnect();
    this.node = null;
    this.mic?.getTracks().forEach((t) => t.stop());
    this.mic = null;
    void this.ctx?.close();
    this.ctx = null;
    this.render();
  }

  /** The page's settings changed while it runs (a voice, the language: the model takes them at once; a lockstep model starts over) */
  update(): void {
    if (this.talk.on) this.send({ type: "session.update", session: sessionUpdate(this.session(this.ctx?.sampleRate ?? 48000)) });
  }

  /** A turn typed as text (a model that answers turns; not a lockstep one, which hears audio only) */
  say(text: string): void {
    if (!this.talk.on || !text.trim()) return;
    this.line("user", text.trim(), `t${Date.now()}`, "done");
    for (const ev of textTurn(text)) this.send(ev);
    this.render();
  }

  clear(): void {
    this.talk.lines = [];
    this.render();
  }
}
