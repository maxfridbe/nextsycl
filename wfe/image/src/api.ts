/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts), and the front door's
 *  Describe calls. */
import { routes } from "./gen/routes.js";
import type { ImageEditsBody, ImageGenerationsBody } from "./gen/routes.js";
import type { DescribeJob, Describers, GenAnswer, Gpu, Info, Picture, Progress } from "./types.js";

const r = routes();

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress(),
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,
  history: async (): Promise<Picture[]> => ((await r.history()) as { data: Picture[] }).data.map((p) => ({ ...p, url: here(p.url) })),

  /** OpenAI's images endpoint (an edit: the edits one, its pictures as data URLs), with our fields; an error carries
   *  the server's message. */
  async generate(body: Record<string, unknown>, edit = false): Promise<GenAnswer> {
    const j = (edit ? await r.edits(body as unknown as ImageEditsBody) : await r.generations(body as unknown as ImageGenerationsBody)) as unknown as GenAnswer;
    return { ...j, data: (j.data ?? []).map((d) => (d.url ? { ...d, url: here(d.url) } : d)) };
  },

  /** The Describe panel's four calls: the front door answers them under /open/<id>/internal_api/describe (image.describers, image.describe as
   *  a job, image.status, image.cancel; a server run alone has no such route: the 404 says so). An error is thrown as
   *  the server's error object. */
  describers: () => rpc<Describers>("internal_api/describe"),
  describe: (body: Record<string, unknown>) => rpc<DescribeJob>("internal_api/describe", body),
  describeJob: (label: string) => rpc<DescribeJob>(`internal_api/describe/status?label=${encodeURIComponent(label)}`),
  describeCancel: (label: string) => rpc<{ cancelled?: number }>("internal_api/describe/cancel", { label }),
};

/** The error object a describe call carries (the /rpc envelope), thrown; `status` is the HTTP one (404: no such route). */
export class RpcError extends Error {
  constructor(public status: number, public code: string, message: string, public field: string | null = null) {
    super(message);
  }
}

/** A GET, or a POST with a body, answered as the front door's envelope {ok, result | error}. */
async function rpc<T>(path: string, body?: Record<string, unknown>): Promise<T> {
  const r = await fetch(path, body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const j = (await r.json().catch(() => ({}))) as { ok?: boolean; result?: T; error?: { code?: string; message?: string; field?: string | null } };
  if (!r.ok || j.ok === false) throw new RpcError(r.status, j.error?.code ?? "", j.error?.message ?? `${path}: HTTP ${r.status}`, j.error?.field ?? null);
  return j.result as T;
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

