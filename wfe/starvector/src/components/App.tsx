/** Page shell (H3's layout): the title and the GPU pill, the metric strip, then the panels in the order they are used -
 *  the picture and the settings, the drawing (the picture beside its SVG, drawn live while it is written), the drawings
 *  made in this page. */
import { jsx } from "../jsx.js";
import { download, draw, preset, savePng, setForm, setPicture, stop } from "../actions.js";
import { closeLive, svgUrl } from "../close.js";
import { render, saveForm, state } from "../state.js";
import type { View } from "../state.js";
import { statsLine, svgStats } from "../stats.js";
import type { Drawn, Form } from "../types.js";
import { Panel } from "./Panel.js";
import { Spinner } from "./Spinner.js";

const fmtT = (x: number | null | undefined): string => {
  if (x === null || x === undefined) return "—";
  if (x >= 60) return `${Math.floor(x / 60)}m ${String(Math.round(x % 60)).padStart(2, "0")}s`;
  return x < 10 ? `${x.toFixed(1)}s` : `${Math.round(x)}s`;
};

function GpuPill() {
  const g = state.gpu;
  if (!g) return <div class="pill"><span class="dot off" /><span>GPU telemetry…</span></div>;
  const used = Math.round((g.vram_used_mb / Math.max(g.vram_total_mb, 1)) * 100);
  const chip = (k: string, v: string) => <span class="gc"><span class="gk">{k}</span> <b>{v}</b></span>;
  const parts = [
    chip("GPU", g.name.replace("Intel(R) Arc(TM) ", "").replace(" Graphics", "")),
    g.power_w != null ? chip("power", `${Math.round(g.power_w)} W`) : null,
    chip("VRAM", `${(g.vram_used_mb / 1024).toFixed(1)}/${(g.vram_total_mb / 1024).toFixed(0)} GB (${used}%)`),
    g.temp_pkg != null ? chip("temp", `${Math.round(g.temp_pkg)}°C`) : null,
  ].filter((x) => x != null);
  return (
    <div class="pill gpu" attrs={{ title: g.name }}>
      <span class={{ dot: true, busy: !!state.progress?.busy }} />
      {parts.flatMap((c, i) => (i ? [<span class="sep">|</span>, c] : [c]))}
    </div>
  );
}

const card = (icon: string, k: string, v: string, sub: string) => (
  <div class="stat">
    <div class="k"><span class="i dim" props={{ innerHTML: icon }} /> {k}</div>
    <div class="v">{v}</div>
    <div class="s">{sub}</div>
  </div>
);

function Stats() {
  const p = state.progress;
  const last = state.drawn[0];
  const live = !!p?.busy && p.phase === "tokens";
  return (
    <div class="stats">
      {card("&#xf04b;", "engine", state.info?.loading ? "Loading" : live ? "Writing" : "Idle",
            live ? `${p?.tokens ?? 0} tokens${p?.waiting ? ` · ${p.waiting} waiting` : ""}` : "ready")}
      {card("&#xf0e4;", "tg", live && p?.seconds ? `${((p.tokens ?? 0) / p.seconds).toFixed(0)} tok/s` : last ? `${last.tok_s.toFixed(0)} tok/s` : "—",
            live ? `${fmtT(p?.seconds)} so far` : last ? `pp ${last.pp_tok_s.toFixed(0)} tok/s (${last.prompt_tokens} tokens of picture and prompt)` : "nothing yet")}
      {card("&#xf017;", "last drawing", last ? fmtT(last.prompt_seconds + last.seconds) : "—",
            last ? `${last.tokens} tokens · ${last.valid ? "valid SVG" : "does not parse"}${last.wh != null ? ` · ${last.wh.toFixed(2)} Wh` : ""}` : "")}
      {card("&#xf03e;", "drawings", `${state.drawn.length}`, "in this page")}
    </div>
  );
}

function Picker() {
  return (
    <input class="pick" attrs={{ type: "file", accept: "image/png,image/jpeg,image/webp" }}
           on={{ change: (e: Event) => {
             const t = e.target as HTMLInputElement;
             if (t.files) void setPicture(t.files);
             t.value = "";
           } }} />
  );
}

/** The picture: dropped, chosen or pasted */
function Drop(describe: string) {
  return (
    <label class={{ drop: true, over: state.dragging }}
           on={{
             dragover: (e: DragEvent) => { e.preventDefault(); if (!state.dragging) { state.dragging = true; render(); } },
             dragleave: () => { state.dragging = false; render(); },
             drop: (e: DragEvent) => {
               e.preventDefault();
               state.dragging = false;
               if (e.dataTransfer?.files.length) void setPicture(e.dataTransfer.files);
               render();
             },
           }}>
      <Picker />
      {state.picture
        ? <span><img class="thumb" attrs={{ src: state.picture.url, alt: state.picture.name }} /> {state.picture.name} · {state.picture.width}×{state.picture.height} - tap to choose another</span>
        : <span><span class="i" props={{ innerHTML: "&#xf093;" }} /> {describe}</span>}
    </label>
  );
}

function Picture() {
  const f = state.form;
  const ready = !!state.info && !state.info.loading && state.info.vectorize !== false;
  const num = (label: string, title: string, k: keyof Form, min: number, max: number, step: number, dflt: number, whole = false) => (
    <label attrs={{ title }}>{label}
      <input attrs={{ type: "number", min, max, step }} props={{ value: String(f[k]) }}
             on={{ change: (e: Event) => { const v = Number((e.target as HTMLInputElement).value); setForm(k, Math.max(min, Math.min(max, whole ? Math.floor(Number.isFinite(v) ? v : dflt) : Number.isFinite(v) ? v : dflt))); } }} />
    </label>
  );
  return (
    <div class="read">
      {Drop("Tap or click to choose a picture (PNG, JPEG, WebP), or drop or paste one - a logo, an icon, a simple illustration")}
      <div class="row">
        <div class="chips">
          <button type="button" class={{ chip: true, on: f.sample && f.beams === 2 && f.topP === 0.9 && f.temperature === 1 }} attrs={{ title: "The model's own: 2 beams, sampled with top_p 0.9" }} on={{ click: () => preset("own") }}>the model's own (2 beams sampled)</button>
          <button type="button" class={{ chip: true, on: !f.sample && f.beams === 1 }} attrs={{ title: "One beam, the most likely token each time: the same SVG every time" }} on={{ click: () => preset("greedy") }}>greedy (the same every time)</button>
        </div>
      </div>
      <div class="row">
        <label class="inline" attrs={{ title: "Sample with top_p and temperature (off: take the most likely tokens)" }}>
          <input attrs={{ type: "checkbox" }} props={{ checked: f.sample }} on={{ change: () => setForm("sample", !f.sample) }} /> sample
        </label>
        {num("beams", "Beams searched (1: no beam search); the model's own is 2", "beams", 1, 8, 1, 2, true)}
        {f.sample ? num("top_p", "Nucleus sampling's top_p (the model's own: 0.9)", "topP", 0.05, 1, 0.05, 0.9) : null}
        {f.sample ? num("temperature", "Sampling temperature (the model's own: 1)", "temperature", 0.05, 2, 0.05, 1) : null}
        {num("repetition penalty", "Above 1 discourages repeating a token (1: none)", "repetitionPenalty", 1, 2, 0.05, 1)}
        {num("max length", "The sequence's length at most, the picture's 257 rows and the prompt counted in (0: derived from the picture, 4096 for a plain logo up to 8192, StarCoder's positions)", "maxLength", 0, 8192, 256, 0, true)}
        {num("seed", "A seed makes a sampled run repeatable", "seed", 0, 4294967295, 1, 0, true)}
        <button type="button" attrs={{ id: "go", disabled: !ready || !state.picture || state.busy }} on={{ click: () => void draw() }}>
          <span class="i" props={{ innerHTML: state.busy ? "&#xf110;" : "&#xf1fc;" }} />{state.busy ? "Drawing…" : "Draw as SVG"}
        </button>
        {state.busy ? <button type="button" class="tbtn" on={{ click: () => void stop() }}>Stop</button> : null}
      </div>
      <div class="hint">StarVector writes icons, logos and simple illustrations (flat shapes, few colours); a picture is flattened on white, padded to a square and seen at 224 x 224, so a square one with the subject filling it works best. Photographs and diagrams come out as long, approximate paths.</div>
    </div>
  );
}

/** The picture and its SVG: live while it is written (the progress's text, closed here), else the drawing picked */
function Drawing() {
  const live = state.busy && state.progress?.busy ? state.progress.text ?? "" : null;
  const d: Drawn | undefined = live === null ? state.drawn[state.shown] : undefined;
  const pic = live !== null ? state.picture?.url : d?.picture;
  const svg = live !== null ? closeLive(live) : d?.svg ?? "";
  const tab = (v: View, label: string) => (
    <button type="button" class={{ tab: true, on: state.view === v }} on={{ click: () => { state.view = v; saveForm(); render(); } }}>{label}</button>
  );
  const elapsed = state.started ? (Date.now() - state.started) / 1000 : 0;
  return (
    <div>
      <div class="tabs">{tab("side", "Side by side")}{tab("overlay", "Over the picture")}{tab("code", "SVG code")}</div>
      {live !== null
        ? <div class="live">{state.progress?.phase === "tokens"
            ? `writing: ${state.progress?.tokens ?? 0} tokens, ${live.length.toLocaleString()} characters in ${fmtT(state.progress?.seconds)}`
            : `seeing the picture (224 x 224) and reading the prompt… ${fmtT(elapsed)}`}</div>
        : d
          ? <div class={{ live: true, bad: !d.valid }}>
              {`${d.tokens} tokens in ${fmtT(d.seconds)} (tg ${d.tok_s.toFixed(0)} tok/s) after ${fmtT(d.prompt_seconds)} for the picture and prompt (pp ${d.pp_tok_s.toFixed(0)} tok/s) · `}
              {d.valid ? "valid SVG" : `does not parse: ${d.parse_error ?? "?"}`}
              {d.truncated ? " · stopped at max tokens (closed)" : ""}{d.repaired ? " · repaired" : ""}
              {d.max_length ? ` · length limit ${d.max_length}` : ""}{` · ${statsLine(svgStats(d.svg))}`}
              {" "}<button type="button" class="tbtn" on={{ click: () => download(d.svg, "drawing.svg") }}>Save .svg</button>
              <button type="button" class="tbtn" on={{ click: () => void savePng(d.svg, "drawing.png") }}>Save .png</button>
              <button type="button" class="tbtn" on={{ click: () => void navigator.clipboard?.writeText(d.svg) }}>copy SVG</button>
            </div>
          : null}
      {state.view === "code"
        ? <pre class="raw">{live !== null ? live : svg}</pre>
        : state.view === "overlay"
          ? <div class="svgbox stack">
              {pic ? <img class="under" attrs={{ src: pic, alt: "the picture" }} /> : null}
              {svg ? <img class="over" attrs={{ src: svgUrl(svg), alt: "the SVG" }} /> : null}
            </div>
          : <div class="out split">
              <figure class="svgbox">{pic ? <img attrs={{ src: pic, alt: "the picture" }} /> : null}<figcaption>the picture</figcaption></figure>
              <figure class="svgbox">{svg ? <img attrs={{ src: svgUrl(svg), alt: "the SVG" }} /> : null}<figcaption>{live !== null ? "the SVG so far" : "the SVG"}</figcaption></figure>
            </div>}
    </div>
  );
}

function Drawings() {
  if (!state.drawn.length) return <div class="hint">Nothing drawn yet in this page.</div>;
  return (
    <div class="pages">
      {state.drawn.map((d, i) => (
        <figure class={{ page: true, sel: i === state.shown }} on={{ click: () => { state.shown = i; render(); } }}>
          <img attrs={{ src: svgUrl(d.svg), alt: `drawing ${i + 1}` }} />
          <figcaption><span class="cap">{d.tokens} tokens · {d.valid ? "valid" : "invalid"}</span></figcaption>
        </figure>
      ))}
    </div>
  );
}

export function App() {
  const info = state.info;
  return (
    <div id="app">
      <div class="top">
        <h1><span class="i" props={{ innerHTML: "&#xf1fc;" }} /> {info ? info.model : "StarVector-1B"}</h1>
        <GpuPill />
      </div>
      {!info ? <Spinner label="Connecting to the model…" /> : info.loading ? <Spinner label="Loading the model…" /> : null}
      <Stats />
      {state.error && !state.busy ? <pre class="err">{state.error}</pre> : null}
      {info && !info.loading && info.vectorize === false ? <pre class="err">{`${info.model} does not write SVG; this page draws pictures as SVG (serve starvector-1b-im2svg)`}</pre> : null}
      <Panel id="picture" icon="&#xf03e;" title="Picture" hint={state.picture ? state.picture.name : "none yet"}><Picture /></Panel>
      {state.busy || state.drawn.length
        ? <Panel id="drawing" icon="&#xf1fc;" title="Drawing" hint={state.busy ? "writing…" : `${state.drawn[state.shown]?.tokens ?? 0} tokens`}><Drawing /></Panel>
        : null}
      <Panel id="drawings" icon="&#xf1da;" title="Drawings" hint={`${state.drawn.length} in this page, newest first`}><Drawings /></Panel>
    </div>
  );
}
