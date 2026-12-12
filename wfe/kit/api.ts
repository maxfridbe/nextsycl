/** What every audio page asks of the server, beside its own generated client (src/gen/routes.ts, whose `routes()` has these
 *  methods): the typed client is passed in, the kit never imports a page. Plus the streamed speech and the player. */
import type { GenAnswer } from "./types.js";

/** The methods of a page's generated client the kit calls (method syntax: the client's own parameter types fit) */
export interface AudioRoutes {
  info(): Promise<unknown>;
  progress(): Promise<unknown>;
  gpu(): Promise<unknown>;
  history(): Promise<unknown>;
  cancel(req: Record<string, never>): Promise<unknown>;
  voices(): Promise<unknown>;
  voiceAdd(req: never): Promise<unknown>;
  voiceRemove(req: never): Promise<unknown>;
  speech(req: never): Promise<unknown>;
}

/** A link the server gave, made relative to the page (which may be served under the front door's /open/<id>/): a
 *  data: or blob: URL as it is; a file link (the door's public /v1/<kind>/files/<f>, or /v1/audio/voices/<v>) as
 *  this server serves it to its page, internal_api/files/<f> (internal_api/voices/<v>); anything else by its path,
 *  without the leading "/" */
export function here(u: string): string {
  if (/^(data|blob):/.test(u)) return u;
  const p = /^https?:\/\//.test(u) ? new URL(u).pathname : u;
  const f = /^\/?v1\/[^/]+\/files\/(.+)$/.exec(p);
  if (f) return `internal_api/files/${f[1]}`;
  const v = /^\/?v1\/audio\/voices\/(.+)$/.exec(p);
  if (v) return `internal_api/voices/${v[1]}`;
  return p.replace(/^\//, "");
}

/** Plays 16-bit PCM pieces as they come, one after the other (Web Audio) */
export class Player {
  private ctx: AudioContext;
  private at = 0;
  constructor(private rate: number) {
    this.ctx = new AudioContext({ sampleRate: rate });
  }
  /** a piece of base64 16-bit PCM, queued after the ones before */
  push(b64: string): void {
    const bin = atob(b64);
    const n = bin.length >> 1;
    const buf = this.ctx.createBuffer(1, n, this.rate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < n; i++) {
      const v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
      ch[i] = (v >= 0x8000 ? v - 0x10000 : v) / 32768;
    }
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    this.at = Math.max(this.at, this.ctx.currentTime + 0.05);
    src.start(this.at);
    this.at += buf.duration;
  }
  stop(): void {
    void this.ctx.close();
  }
}

/** The speech endpoint as server-sent events: each piece of sound to `piece` as it comes, then the answer (the
 *  file's link and the numbers); an error carries the server's message. */
export async function generateStreamed(body: Record<string, unknown>, piece: (b64: string) => void): Promise<GenAnswer> {
  const r = await fetch("internal_api/v1/audio/speech", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ ...body, response_format: "wav", stream_format: "sse" }),
  });
  if (!r.ok || !r.body) {
    const j = (await r.json().catch(() => ({}))) as { error?: { message: string } };
    throw new Error(j.error?.message ?? `HTTP ${r.status}`);
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let text = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (value) text += dec.decode(value, { stream: true });
    let i;
    while ((i = text.indexOf("\n\n")) >= 0) {
      const ev = text.slice(0, i);
      text = text.slice(i + 2);
      if (!ev.startsWith("data: ")) continue;
      const j = JSON.parse(ev.slice(6)) as { type: string; audio?: string; error?: { message: string } } & Partial<GenAnswer>;
      if (j.type === "speech.audio.delta" && j.audio) piece(j.audio);
      else if (j.type === "error") throw new Error(j.error?.message ?? "failed");
      else if (j.type === "speech.audio.done") {
        return { created: j.created ?? 0, data: (j.data ?? []).map((d) => (d.url ? { ...d, url: here(d.url) } : d)),
                 nextsycl: j.nextsycl ?? { took: 0, seconds: 0, seed: 0, steps: 0, cfg: 0, wh: null } };
      }
    }
    if (done) throw new Error("the answer ended early");
  }
}
