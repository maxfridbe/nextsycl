/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { ImageEditsBody, ImageGenerationsBody } from "./gen/routes.js";
import type { GenAnswer, Gpu, HistoryItem, Info, Progress } from "./types.js";

const r = routes();

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress(),
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,
  history: async (): Promise<HistoryItem[]> => ((await r.history()) as { data: HistoryItem[] }).data.map((p) => ({ ...p, url: here(p.url) })),

  /** OpenAI's images endpoint (an edit: the edits one, its pictures as data URLs); an error carries the server's message. */
  async generate(body: Record<string, unknown>, edit = false): Promise<GenAnswer> {
    const j = (edit ? await r.edits(body as unknown as ImageEditsBody) : await r.generations(body as unknown as ImageGenerationsBody)) as unknown as GenAnswer;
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
