/** The page's logic (no DOM but the file reader): the recordings picked, the request, the answer kept. */
import { api } from "./api.js";
import { render, saveForm, state } from "./state.js";
import type { Made } from "./types.js";

/** a saved voice wins over a recording of the voice */
export function canConvert(): boolean {
  const f = state.form;
  return !!f.source && (!!f.voice || !!f.target);
}

/** The model's settings as `options`: only those it declares and the user changed from its default. */
export const DEFAULTS: Record<string, string> = { steps: "30", cfg_rate: "0.7", pitch_shift: "0", auto_f0_adjust: "true" };

export function options(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, d] of Object.entries(DEFAULTS)) {
    const v = (state.form.settings[k] ?? "").trim();
    if (v !== "" && v !== d) out[k] = v;
  }
  return out;
}

/** The styletransfer request: the source, the voice (a saved one, else the recording), the seed, the options. */
export function body(): Record<string, unknown> {
  const f = state.form;
  const b: Record<string, unknown> = { model: state.info?.model, source: f.source, response_format: "url" };
  if (f.voice) b.voice = f.voice;
  else if (f.target) b.target = f.target;
  if (f.seed !== null) b.seed = f.seed;
  const o = options();
  if (Object.keys(o).length) b.options = o;
  return b;
}

export function pickFile(which: "source" | "target", file: File | null): void {
  state.answer = null;
  const f = state.form;
  if (!file) {
    f[which] = "";
    f[which === "source" ? "sourceName" : "targetName"] = "";
    render();
    return;
  }
  const r = new FileReader();
  r.onload = () => {
    f[which] = String(r.result ?? "");
    f[which === "source" ? "sourceName" : "targetName"] = file.name;
    render();
  };
  r.readAsDataURL(file);
}

/** this model's own conversions (the server's history has every model's) */
export function mine(all: Made[], model: string | undefined): Made[] {
  return all.filter((s) => !!model && s.model === model);
}

export async function refreshHistory(): Promise<void> {
  try {
    state.history = mine(await api.history(), state.info?.model);
  } catch {
    /* transient */
  } finally {
    state.historyLoaded = true;
    render();
  }
}

export async function refreshVoices(): Promise<void> {
  try {
    state.voices = await api.voices();
    render();
  } catch {
    /* transient */
  }
}

export async function convert(): Promise<void> {
  if (state.busy || !canConvert()) return;
  saveForm();
  state.busy = true;
  state.error = null;
  state.status = "converting";
  state.answer = null;
  render();
  try {
    const j = await api.convert(body());
    state.answer = j;
    const n = j.nextsycl;
    state.status = `done: ${n.seconds.toFixed(1)} s converted in ${n.took.toFixed(2)} s (${(n.seconds / Math.max(n.took, 1e-6)).toFixed(1)}× real time)`;
    void refreshHistory();
  } catch (e) {
    const m = e instanceof Error ? e.message : String(e);
    state.error = m === "cancelled" ? null : m;
    state.status = m === "cancelled" ? "cancelled" : "failed";
  }
  state.busy = false;
  render();
}
