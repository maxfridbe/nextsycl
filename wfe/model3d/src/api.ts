/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { Model3dGenerateReq, Model3dRigReq } from "./gen/routes.js";
import type { Answer, Gpu, Info, Made, Progress } from "./types.js";

const r = routes();

/** a request's answer, its links relative to the page (the page asks for url: JSON; an error carries the server's message) */
async function made(p: Promise<unknown>): Promise<Answer> {
  const j = (await p) as Answer;
  return Array.isArray(j.data) ? { ...j, data: j.data.map(local) } : j;
}

/** a mesh's links relative to the page */
const local = (m: Made): Made => ({ ...m, url: here(m.url), ...(m.picture ? { picture: here(m.picture) } : {}) });

export const api = {
  info: (): Promise<Info> => r.info(),
  progress: (): Promise<Progress> => r.progress(),
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,
  history: async (): Promise<Made[]> => ((await r.history()) as { data: Made[] }).data.map(local),
  cancel: async () => { await r.cancel({}); },
  /** a mesh from pictures; its answer links the GLB (an error carries the server's message) */
  generate: (body: Record<string, unknown>) => made(r.generate(body as unknown as Model3dGenerateReq)),
  /** a mesh rigged or animated */
  rig: (body: Record<string, unknown>) => made(r.rig(body as unknown as Model3dRigReq)),
};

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
