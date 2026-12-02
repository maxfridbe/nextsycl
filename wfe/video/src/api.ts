/** The only module that talks to the server. Every call is typed by Methods. */
import type {
  Envelope, Film, Gpu, Join, Job, JobDetail, ListRow, Methods, Plan, Scene, Status, Summary, TimelineClip,
} from "./types.js";
import { routes } from "./gen/routes.js";

// relative: the page is served at the studio's root or under the front door's /open/<id>/
const base = ".";

export async function rpc<M extends keyof Methods>(
  method: M,
  params: Methods[M][0],
): Promise<Methods[M][1]> {
  const r = await fetch(`${base}/internal_api/studio/${String(method)}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(params ?? {}),
  });
  const e = (await r.json()) as Envelope<Methods[M][1]>;
  if (!e.ok) throw new Error(`${e.error.code}: ${e.error.message}`);
  return e.result;
}

/** The studio's own routes: their typed client (src/gen/routes.ts, made from the server's #[route] table) */
const r = routes();

export const api = {
  status: (): Promise<Status> => r.status(),
  gpu: (): Promise<Gpu> => r.gpu(),
  summary: (): Promise<Summary> => r.summary(),
  list: (): Promise<ListRow[]> => r.list(),
  films: (): Promise<Film[]> => r.films(),
  joins: (): Promise<{ joins: Join[] }> => r.joins(),
  timeline: (project: string): Promise<{ clips: TimelineClip[] }> => r.timeline({ project }),
  job: (name: string): Promise<JobDetail> => r.job({ name }),
  clip: (label: string): Promise<Job> => r.clip({ label }),
  plan: (): Promise<Plan> => r.plan(),

  async post<T>(path: string, body: unknown): Promise<T> {
    const r = await fetch(base + path, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body ?? {}),
    });
    return (await r.json()) as T;
  },

  hold: (scope: { project?: string; batch?: string; on: boolean }) =>
    api.post<{ ok: boolean }>("/internal_api/queue/pause", scope),
  clearQueue: (scope: { project?: string; batch?: string } = {}) =>
    rpc("queue.clear", scope),
  join: (project: string) =>
    api.post<{ ok: boolean; join?: Join; error?: string }>("/internal_api/join", { project }),
  importScene: (scene: Scene, project: string, paused: boolean) =>
    api.post<{ imported?: number; project?: string; error?: string }>(
      "/internal_api/scene/import", { scene, project, paused }),
};
