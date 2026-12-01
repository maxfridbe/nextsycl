/** A voice isolator's panel: a recording picked, its look-ahead (a streaming model's), then the voice and the
 *  background it gave, each with a player and a download (the server's float WAVs). */
import { jsx } from "../jsx.js";
import { api } from "../api.js";
import { render, state } from "../state.js";
import type { IsolateAnswer } from "../types.js";

/** what the panel holds between renders (not kept across reloads: a recording can be large) */
const local: { audio: string; name: string; lookahead: number | null; answer: IsolateAnswer | null } = { audio: "", name: "", lookahead: null, answer: null };

function pick(file: File | null): void {
  local.answer = null;
  if (!file) {
    local.audio = "";
    local.name = "";
    render();
    return;
  }
  const r = new FileReader();
  r.onload = () => {
    local.audio = String(r.result ?? "");
    local.name = file.name;
    render();
  };
  r.readAsDataURL(file);
}

async function run(): Promise<void> {
  if (state.busy || !local.audio) return;
  state.busy = true;
  state.error = null;
  state.status = "isolating";
  local.answer = null;
  render();
  try {
    const body: Record<string, unknown> = { audio: local.audio };
    if (local.lookahead !== null) body.lookahead_ms = local.lookahead;
    const j = await api.isolate(body);
    local.answer = j;
    const n = j.nextsycl;
    state.status = `done: ${n.seconds.toFixed(1)} s of recording in ${n.took.toFixed(2)} s (${(n.seconds / Math.max(n.took, 1e-6)).toFixed(1)}× real time)`
      + (n.lookahead_ms != null ? ` · look-ahead ${n.lookahead_ms} ms` : "");
  } catch (e) {
    const m = e instanceof Error ? e.message : String(e);
    state.error = m === "cancelled" ? null : m;
    state.status = m === "cancelled" ? "cancelled" : "failed";
  }
  state.busy = false;
  render();
}

export function Isolate() {
  const iso = state.info?.isolator;
  const choices = iso?.lookahead_ms ?? [];
  const la = local.lookahead ?? iso?.default_lookahead_ms ?? null;
  return (
    <div class="create">
      <div class="lab">the recording <span class="hint">any rate, WAV, MP3, FLAC, Ogg or M4A; stereo is mixed to mono. Speech, singing and laughter are voice; music and noise background</span></div>
      <div class="row">
        <input attrs={{ type: "file", accept: "audio/*,.wav,.mp3,.flac,.ogg,.m4a" }}
               on={{ change: (e: Event) => pick((e.target as HTMLInputElement).files?.[0] ?? null) }} />
        {local.audio ? <audio attrs={{ src: local.audio, controls: true, preload: "auto" }} /> : null}
        {local.audio ? <span class="hint">{local.name}</span> : null}
      </div>
      {choices.length
        ? <div class="row">
            <span class="lab">look-ahead</span>
            <span class="chips">{choices.map((ms) => (
              <button type="button" class={{ chip: true, on: la === ms }} on={{ click: () => { local.lookahead = ms; render(); } }}>{ms} ms</button>
            ))}</span>
            <span class="hint">rendered exactly as a live stream would give it; more look-ahead, a little cleaner and later</span>
          </div>
        : <div class="hint">offline: every frame sees its whole {iso?.chunk_seconds ?? 8} s chunk (chunks overlap by {iso?.overlap_seconds ?? 2} s)</div>}
      <div class="row">
        <button type="button" class="go" attrs={{ disabled: state.busy || !local.audio }} on={{ click: () => void run() }}>isolate</button>
        <span class="hint">{state.status}</span>
      </div>
      {local.answer
        ? <div>{local.answer.data.map((d) => (
            <div class="row">
              <span class="lab">{d.role}</span>
              <audio attrs={{ src: d.url, controls: true, preload: "auto" }} />
              <a attrs={{ href: d.url, download: d.url.split("/").pop() ?? `${d.role}.wav` }}>download</a>
              <span class="hint">{d.format ?? ""}</span>
            </div>
          ))}</div>
        : null}
    </div>
  );
}
