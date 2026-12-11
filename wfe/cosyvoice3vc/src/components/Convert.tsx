/** cosyvoice3-vc's panel: a spoken recording → spoken in the target voice: its words, timing and delivery are kept; no text or transcript is needed. */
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
      <div class="hint">a spoken recording → spoken in the target voice: its words, timing and delivery are kept; no text or transcript is needed</div>
      <div class="lab">the source <span class="hint">the speech to convert (WAV, MP3, FLAC, Ogg or M4A, up to {Math.round(conv?.max_source_seconds ?? 30)} s)</span></div>
      <div class="row">
        <input attrs={{ type: "file", accept: ACCEPT }} on={{ change: (e: Event) => pickFile("source", (e.target as HTMLInputElement).files?.[0] ?? null) }} />
        {f.source ? <audio attrs={{ src: f.source, controls: true, preload: "auto" }} /> : null}
        {f.source ? <span class="hint">{f.sourceName}</span> : null}
      </div>
      <div class="lab">the target voice <span class="hint">a few seconds of clean speech of the voice to take on (the first {Math.round(conv?.max_target_seconds ?? 30)} s are used)</span></div>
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
