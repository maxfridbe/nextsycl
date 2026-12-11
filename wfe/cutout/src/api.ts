/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { ImageRemoveBackgroundReq } from "./gen/routes.js";
import type { CutoutAnswer, Gpu, HistoryItem, Info, Progress } from "./types.js";

const r = routes();

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress() as unknown as Promise<Progress>,
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,
  /** this page's own results: cutouts only (the server's history is already per model) */
  history: async (): Promise<HistoryItem[]> =>
    ((await r.history()) as { data: HistoryItem[] }).data.filter((p) => !p.kind || p.kind === "cutout").map((p) => ({ ...p, url: here(p.url) })),

  /** A background removed (POST images/remove-background); an error carries the server's message. */
  async removeBackground(body: Record<string, unknown>): Promise<CutoutAnswer> {
    const j = (await r.removeBackground(body as unknown as ImageRemoveBackgroundReq)) as unknown as CutoutAnswer;
    return { ...j, data: (j.data ?? []).map((d) => ({ ...d, url: d.url ? here(d.url) : d.url, mask_url: d.mask_url ? here(d.mask_url) : d.mask_url })) };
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
