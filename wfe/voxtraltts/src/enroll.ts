/** The front door's voice enrolments (`internal_api/voices/enroll` under /open/<id>/): a saved voice is fitted on a GPU so the
 *  model, which has no audio encoder, can speak it. Only the door answers; opened as the server's own page there is none. */
export interface EnrollJob {
  id: string;
  label: string;
  /** the saved voice it enrolls */
  voice?: string;
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  stage?: string;
  waiting_for?: string | null;
  progress?: { at?: number; of?: number; seconds?: number } | null;
  error?: { message: string } | null;
}

export interface EnrollState {
  models: { id: string; arch: string; title?: string; enabled: boolean }[];
  jobs: EnrollJob[];
}

export const open = (j: EnrollJob): boolean => j.state === "queued" || j.state === "running";

/** The jobs of a voice: the one not ended, else the last */
export function jobOf(state: EnrollState | null, name: string): EnrollJob | undefined {
  const mine = (state?.jobs ?? []).filter((j) => j.voice === name);
  return mine.find(open) ?? mine[mine.length - 1];
}

/** What a running job says: the fit's percentage, what it waits for, or its stage */
export function saying(j: EnrollJob): string {
  const p = j.progress;
  return p?.at && p.of ? `fitting ${Math.round((100 * p.at) / p.of)}%` : j.waiting_for ?? j.stage ?? "queued";
}

/** The model an enrolment is for: the one of this page's architecture, else the first the door offers */
export function modelOf(state: EnrollState | null, arch: string | undefined): EnrollState["models"][number] | undefined {
  return state?.models.find((m) => m.arch === arch) ?? state?.models[0];
}

export async function enrollState(): Promise<EnrollState | null> {
  try {
    const r = await fetch("internal_api/voices/enroll");
    return r.ok ? ((await r.json()) as EnrollState) : null;
  } catch {
    return null;
  }
}

/** Queue an enrolment; an error carries the door's message */
export async function enroll(name: string, model: string): Promise<EnrollJob> {
  const r = await fetch("internal_api/voices/enroll", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ name, model }) });
  const j = (await r.json()) as EnrollJob & { error?: { message: string } | string };
  if (!r.ok || j.error) throw new Error(typeof j.error === "string" ? j.error : j.error?.message ?? `enrolling failed (${r.status})`);
  return j;
}
