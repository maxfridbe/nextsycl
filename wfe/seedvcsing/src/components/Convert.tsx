/** seed-vc-sing's panel: a sung recording → sung in the target voice: the melody is kept. */
import { jsx } from "../jsx.js";
import { canConvert, convert, pickFile } from "../actions.js";
import { render, saveForm, state } from "../state.js";

const ACCEPT = "audio/*,.wav,.mp3,.flac,.ogg,.m4a";

export function Convert() {
  const info = state.info;
  const conv = info?.converter;
  const f = state.form;
  const a = state.answer;
  const url = a?.data[0]?.url;
  const set = (k: string, v: string) => { state.form.settings[k] = v; saveForm(); render(); };
  void set;
  return (
    <div class="create">
      <div class="hint">a sung recording → sung in the target voice: the melody is kept</div>
      <div class="lab">the source <span class="hint">the singing to convert (WAV, MP3, FLAC, Ogg or M4A, up to {Math.round(conv?.max_source_seconds ?? 120)} s)</span></div>
      <div class="row">
        <input attrs={{ type: "file", accept: ACCEPT }} on={{ change: (e: Event) => pickFile("source", (e.target as HTMLInputElement).files?.[0] ?? null) }} />
        {f.source ? <audio attrs={{ src: f.source, controls: true, preload: "auto" }} /> : null}
        {f.source ? <span class="hint">{f.sourceName}</span> : null}
      </div>
      <div class="lab">the target voice <span class="hint">a few seconds of clean singing or speech of the voice to take on (the first {Math.round(conv?.max_target_seconds ?? 30)} s are used)</span></div>
      {state.voices.length
        ? <div class="row">
            <span class="lab">a saved voice</span>
            <select on={{ change: (e: Event) => { state.form.voice = (e.target as HTMLSelectElement).value; state.answer = null; saveForm(); render(); } }}>
              <option attrs={{ value: "" }} props={{ selected: !f.voice }}>— a recording below —</option>
              {state.voices.map((v) => <option attrs={{ value: v.name }} props={{ selected: f.voice === v.name }}>{v.name}</option>)}
            </select>
          </div>
        : null}
      <div class="row">
        <input attrs={{ type: "file", accept: ACCEPT }} on={{ change: (e: Event) => pickFile("target", (e.target as HTMLInputElement).files?.[0] ?? null) }} />
        {f.target ? <audio attrs={{ src: f.target, controls: true, preload: "auto" }} /> : null}
        {f.target ? <span class="hint">{f.targetName}</span> : null}
      </div>
      <div class="row">
        <span class="lab">steps</span>
        <input attrs={{ type: "number", min: 1, max: 100, placeholder: "30" }} props={{ value: f.settings["steps"] ?? "" }}
               on={{ change: (e: Event) => set("steps", (e.target as HTMLInputElement).value) }} />
        <span class="hint">the diffusion's Euler steps (30 is Seed-VC's demo; 10 its command line's)</span>
      </div>
      <div class="row">
        <span class="lab">guidance</span>
        <input attrs={{ type: "number", min: 0, max: 3, step: 0.1, placeholder: "0.7" }} props={{ value: f.settings["cfg_rate"] ?? "" }}
               on={{ change: (e: Event) => set("cfg_rate", (e.target as HTMLInputElement).value) }} />
        <span class="hint">cfg_rate: 0 off, 0.7 the reference's</span>
      </div>
      <div class="row">
        <span class="lab">pitch shift</span>
        <input attrs={{ type: "number", min: -24, max: 24, step: 1, placeholder: "0" }} props={{ value: f.settings["pitch_shift"] ?? "" }}
               on={{ change: (e: Event) => set("pitch_shift", (e.target as HTMLInputElement).value) }} />
        <span class="hint">semitones (-24 to 24), on top of the automatic register match</span>
      </div>
      <div class="row">
        <span class="lab">match register</span>
        <input attrs={{ type: "checkbox" }} props={{ checked: (f.settings["auto_f0_adjust"] ?? "true") !== "false" }}
               on={{ change: (e: Event) => set("auto_f0_adjust", (e.target as HTMLInputElement).checked ? "true" : "false") }} />
        <span class="hint">auto_f0_adjust: move the source's pitch to the target's median; off keeps the source's register (a pitch shift then does what it says)</span>
      </div>
      <div class="row">
        <span class="lab">seed</span>
        <input attrs={{ type: "number", placeholder: "0" }} props={{ value: f.seed ?? "" }}
               on={{ change: (e: Event) => { const v = (e.target as HTMLInputElement).value; state.form.seed = v === "" ? null : Number(v); saveForm(); render(); } }} />
      </div>
      <div class="row">
        <button type="button" class="go" attrs={{ disabled: state.busy || !canConvert() }} on={{ click: () => void convert() }}>Convert</button>
        <span class="hint">{state.status}</span>
      </div>
      {a && url
        ? <div>
            <div class="row">
              <span class="lab">converted</span>
              <audio attrs={{ src: url, controls: true, preload: "auto" }} />
              <a attrs={{ href: url, download: url.split("/").pop() ?? "converted.wav" }}>download</a>
              <span class="hint">{`${a.nextsycl.seconds.toFixed(1)} s · ${Math.round((a.data[0]?.rate ?? a.nextsycl.rate) / 100) / 10} kHz · took ${a.nextsycl.took.toFixed(2)} s`}</span>
            </div>
            <div class="row">
              <span class="lab">original</span>
              <audio attrs={{ src: f.source, controls: true, preload: "auto" }} />
              <span class="hint">{f.sourceName}</span>
            </div>
          </div>
        : null}
    </div>
  );
}
