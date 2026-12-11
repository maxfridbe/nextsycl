/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { ImageDepthBody } from "./gen/routes.js";
import type { DepthAnswer, Gpu, HistoryItem, Info, Progress } from "./types.js";

const r = routes();

/** The history entries a depth model makes here: one per picture (a clip's depth control video is a file of the front door's, not a picture) */
const OWN = ["depth"];

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress() as unknown as Promise<Progress>,
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,
  /** this page's own results: depth maps only (the server's history is already per model) */
  history: async (): Promise<HistoryItem[]> =>
    ((await r.history()) as { data: HistoryItem[] }).data.filter((p) => !p.kind || OWN.includes(p.kind)).map((p) => ({ ...p, url: here(p.url) })),

  /** A picture's depth map (POST images/depth); an error carries the server's message. */
  async depth(body: Record<string, unknown>): Promise<DepthAnswer> {
    const j = (await r.depthImage(body as unknown as ImageDepthBody)) as unknown as DepthAnswer;
    return { ...j, data: (j.data ?? []).map((d) => (d.url ? { ...d, url: here(d.url) } : d)) };
  },
};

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
