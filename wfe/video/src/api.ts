/** The only module that talks to the server. Every call is typed by Methods. */
import type {
  Envelope, Film, Gpu, Join, Job, JobDetail, ListRow, Methods, Plan, Scene, Status, Summary, TimelineClip,
} from "./types.js";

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

async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(base + path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

export const api = {
  status: () => getJSON<Status>("/internal_api/status"),
  gpu: () => getJSON<Gpu>("/internal_api/gpu"),
  summary: () => getJSON<Summary>("/internal_api/summary"),
  list: () => getJSON<ListRow[]>("/internal_api/list"),
  films: () => getJSON<Film[]>("/internal_api/films"),
  joins: () => getJSON<{ joins: Join[] }>("/internal_api/join"),
  timeline: (project: string) =>
    getJSON<{ clips: TimelineClip[] }>(`/internal_api/timeline?project=${encodeURIComponent(project)}`),
  job: (name: string) => getJSON<JobDetail>(`/internal_api/job/${encodeURIComponent(name)}`),
  clip: (label: string) => getJSON<Job>(`/internal_api/clip?label=${encodeURIComponent(label)}`),
  plan: () => getJSON<Plan>("/internal_api/plan"),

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
