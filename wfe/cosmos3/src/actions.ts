/** What the buttons do: make a clip (video.generate on this model), cancel it, follow it (video.status), and the
 *  history - this model's clips only (video.jobs.list rows of engine C3). */
import type { VideoGenerateReq } from "../../home/src/gen/nextsycl.js";
import { api } from "./api.js";
import { MODEL, render, say, state } from "./state.js";

async function act(what: string, f: () => Promise<unknown>): Promise<void> {
  state.busy = true;
  state.error = null;
  render();
  try {
    const r = await f();
    say(`${what}: ${JSON.stringify(r).slice(0, 240)}`);
  } catch (e) {
    state.error = `${what}: ${String(e)}`;
    say(state.error);
  }
  state.busy = false;
  render();
}

export function make(): Promise<void> {
  const [w, h] = state.size.split("x").map(Number);
  const label = `c3-${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "")}`;
  const req: VideoGenerateReq = { model: MODEL, prompt: state.prompt.trim(), width: w ?? 832, height: h ?? 480, seconds: state.seconds, steps: state.steps,
                                  seed: state.seed, label, queue: true };
  if (state.negative.trim()) req.negative_prompt = state.negative.trim();
  state.clip = label;
  state.status = null;
  return act("video.generate", () => api["video.generate"](req));
}

export function cancel(): Promise<void> {
  return state.clip ? act("video.cancel", () => api["video.cancel"]({ label: state.clip })) : Promise.resolve();
}

async function history(): Promise<void> {
  try {
    const r = (await api["video.jobs.list"]({ limit: 200 })) as { jobs?: Record<string, any>[] };
    state.history = (r.jobs ?? []).filter((j) => j.engine === "C3").slice(0, 24);
  } catch {
    // the studio may still be starting
  }
}

/** The clip's status by its label, every 2 s while it runs; the history every 15 s */
let tick = 0;
export async function follow(): Promise<void> {
  if (state.clip) {
    try {
      state.status = (await api["video.status"]({ label: state.clip })) as Record<string, any>;
    } catch (e) {
      if (!String(e).includes("not_found")) state.error = `video.status: ${String(e)}`;
    }
  }
  if (tick++ % 8 === 0 || state.status?.done) await history();
  render();
  setTimeout(() => void follow(), 2000);
}
