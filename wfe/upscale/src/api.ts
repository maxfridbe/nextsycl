/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { ImageUpscaleReq, VideoUpscaleReq } from "./gen/routes.js";
import type { Gpu, HistoryItem, Info, Progress, UpscaleAnswer } from "./types.js";

const r = routes();

/** The kinds of history entry this page's model makes (the server's history is already per model) */
const OWN = ["upscale", "upscale-video"];

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress() as unknown as Promise<Progress>,
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,
  /** this page's own results: upscales only */
  history: async (): Promise<HistoryItem[]> =>
    ((await r.history()) as { data: HistoryItem[] }).data.filter((p) => !p.kind || OWN.includes(p.kind)).map((p) => ({ ...p, url: here(p.url) })),

  /** A picture upscaled (POST images/upscale); an error carries the server's message. */
  async upscale(body: Record<string, unknown>): Promise<UpscaleAnswer> {
    return fix((await r.upscale(body as unknown as ImageUpscaleReq)) as unknown as UpscaleAnswer);
  },

  /** A clip upscaled (POST videos/upscale) */
  async upscaleVideo(body: Record<string, unknown>): Promise<UpscaleAnswer> {
    return fix((await r.upscaleVideo(body as unknown as VideoUpscaleReq)) as unknown as UpscaleAnswer);
  },
};

const fix = (j: UpscaleAnswer): UpscaleAnswer => ({ ...j, data: (j.data ?? []).map((d) => (d.url ? { ...d, url: here(d.url) } : d)) });

/** A link the server gave, made relative to the page (which may be served under the front door's /open/<id>/): a
 *  data: or blob: URL as it is; a file link (the door's public /v1/<kind>/files/<f>) as this server serves it to its
 *  page, internal_api/files/<f>; anything else by its path, without the leading "/" */
export function here(u: string): string {
  if (/^(data|blob):/.test(u)) return u;
  const p = /^https?:\/\//.test(u) ? new URL(u).pathname : u;
  const f = /^\/?v1\/[^/]+\/files\/(.+)$/.exec(p);
  if (f) return `internal_api/files/${f[1]}`;
  return p.replace(/^\//, "");
}
