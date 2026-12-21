/** The page: a clip with its sound (prompt, negative prompt, size, length, steps, seed), the clip as it is made - its
 *  stage, steps and ETA - then played, and this model's earlier clips. */
import { jsx } from "../jsx.js";
import { cancel, make } from "../actions.js";
import { fileUrl } from "../api.js";
import { MODEL, SIZES, state } from "../state.js";

const val = (e: Event) => (e.target as HTMLInputElement).value;
const secs = (s: unknown) => (typeof s === "number" && isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}` : "-");

function Ask() {
  const running = state.status && state.status.done !== true && !state.status.error;
  return (
    <section class="panel">
      <h2>A clip with its sound</h2>
      <div class="ev">
        <textarea attrs={{ placeholder: "the scene, what happens, the camera - and what is heard" }} props={{ value: state.prompt }}
                  on={{ input: (e: Event) => { state.prompt = val(e); } }} />
      </div>
      <div class="ev">
        <textarea attrs={{ placeholder: "negative prompt (optional): what to keep out" }} props={{ value: state.negative }}
                  on={{ input: (e: Event) => { state.negative = val(e); } }} />
      </div>
      <div class="row">
        <label>size <select on={{ change: (e: Event) => { state.size = val(e); } }}>
          {SIZES.map((s) => <option attrs={{ value: s, selected: s === state.size }}>{s}</option>)}
        </select></label>
        <label>seconds <input attrs={{ type: "number", min: 1, max: 10, step: 0.5 }} props={{ value: String(state.seconds) }}
                              on={{ input: (e: Event) => { state.seconds = Number(val(e)) || 5; } }} /></label>
        <label>steps <input attrs={{ type: "number", min: 1, max: 100 }} props={{ value: String(state.steps) }}
                            on={{ input: (e: Event) => { state.steps = Number(val(e)) || 35; } }} /></label>
        <label>seed <input attrs={{ type: "number" }} props={{ value: String(state.seed) }} on={{ input: (e: Event) => { state.seed = Number(val(e)) || 0; } }} /></label>
      </div>
      <div class="row">
        <button attrs={{ disabled: state.busy || !!running || !state.prompt.trim() }} on={{ click: () => void make() }}>Make the clip</button>
        <button class="stop" attrs={{ disabled: state.busy || !running }} on={{ click: () => void cancel() }}>Cancel</button>
        <span class="hint">{`video.generate on ${MODEL}: 4k + 1 frames at 24 fps, sides multiples of 32, guidance 6 (two passes a step)`}</span>
      </div>
    </section>
  );
}

function Clip() {
  const s = state.status;
  if (!state.clip) return null;
  const pct = typeof s?.pct === "number" ? s.pct : 0;
  const file = fileUrl(s?.file);
  return (
    <section class="panel">
      <h2>{state.clip}</h2>
      <div class="stats">
        <div class="stat"><div class="k">stage</div><div class="v">{s?.stage ?? "asking"}</div><div class="s">{s?.waiting_for ?? ""}</div></div>
        <div class="stat"><div class="k">done</div><div class="v">{`${pct}%`}</div><div class="s">{s ? `${s.steps_done ?? 0} / ${s.steps_total ?? "?"} steps` : ""}</div></div>
        <div class="stat"><div class="k">eta</div><div class="v">{file ? "-" : secs(s?.eta_remaining_s ?? s?.eta)}</div><div class="s">{`elapsed ${secs(s?.elapsed)}`}</div></div>
        <div class="stat"><div class="k">card</div><div class="v">{s?.gpu ?? "-"}</div><div class="s">{s?.failure?.code ?? (s?.done ? "made" : "")}</div></div>
      </div>
      <div class="bar"><div class="fill" style={{ width: `${pct}%` }} /></div>
      {s?.error ? <pre>{String(s.error)}</pre> : null}
      {file ? <video key={file} attrs={{ controls: true, playsinline: true, src: file }} /> : <div class="hint">the clip plays here when it is made (with its sound)</div>}
    </section>
  );
}

function History() {
  if (!state.history.length) return null;
  return (
    <section class="panel">
      <h2>This model's clips</h2>
      {state.history.map((j) => (
        <details>
          <summary>{`${j.title ?? j.label ?? j.file} - ${j.size ?? ""}, ${j.seconds ?? "?"} s, ${j.steps ?? "?"} steps${typeof j.total === "number" ? `, made in ${secs(j.total)}` : ""}`}</summary>
          <video attrs={{ controls: true, playsinline: true, preload: "none", src: `internal_api/out/${j.file}` }} />
        </details>
      ))}
    </section>
  );
}

export function App() {
  return (
    <div id="app">
      <div class="top"><h1>Cosmos3-Nano</h1><span class="pill"><span class={{ dot: true, busy: state.busy }} />NVIDIA's omni world model: video and its sound from a prompt</span></div>
      <Ask />
      {state.error ? <pre>{state.error}</pre> : null}
      <Clip />
      <History />
      {state.said.length ? <details><summary>what the page asked</summary><div class="log">{state.said.join("\n")}</div></details> : null}
    </div>
  );
}
