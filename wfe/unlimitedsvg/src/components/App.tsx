/** Page shell (H3's layout): the title and the GPU pill, the metric strip, then the panels in the order they are used -
 *  the picture and the settings, the drawing (the picture beside its SVG, drawn live while it is written), the drawings
 *  made in this page. */
import { jsx } from "../jsx.js";
import { download, draw, savePng, setForm, setPicture, stop } from "../actions.js";
import { closeLive, svgUrl } from "../close.js";
import { render, saveForm, state } from "../state.js";
import type { View } from "../state.js";
import { statsLine, svgStats } from "../stats.js";
import type { Drawn } from "../types.js";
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
  const preset = (t: number, label: string, title: string) => (
    <button type="button" class={{ chip: true, on: f.temperature === t }} attrs={{ title }} on={{ click: () => setForm("temperature", t) }}>{label}</button>
  );
  return (
    <div class="read">
      {Drop("Tap or click to choose a picture (PNG, JPEG, WebP), or drop or paste one - a diagram, a chart, a logo, a photo")}
      <div class="row">
        <div class="chips">
          {preset(0, "exact (0)", "Greedy, as the model's own inference: CAD, diagrams, charts - exact geometry and text")}
          {preset(0.3, "diagram (0.3)", "A little sampling for drawings that loop")}
          {preset(0.6, "photo (0.6)", "Natural scenes and photos: fewer loops, more varied strokes (the model's advice: 0.5 - 0.8)")}
        </div>
      </div>
      <div class="row">
        <label>temperature
          <input attrs={{ type: "number", min: 0, max: 2, step: 0.05 }} props={{ value: String(f.temperature) }}
                 on={{ change: (e: Event) => setForm("temperature", Math.max(0, Math.min(2, Number((e.target as HTMLInputElement).value) || 0))) }} />
        </label>
        <label>max tokens
          <input attrs={{ type: "number", min: 256, max: 31700, step: 256 }} props={{ value: String(f.maxTokens) }}
                 on={{ change: (e: Event) => setForm("maxTokens", Math.max(256, Math.min(31700, Number((e.target as HTMLInputElement).value) || 30000))) }} />
        </label>
        <label>seed
          <input attrs={{ type: "number", min: 0, step: 1 }} props={{ value: String(f.seed) }}
                 on={{ change: (e: Event) => setForm("seed", Math.max(0, Math.floor(Number((e.target as HTMLInputElement).value) || 0))) }} />
        </label>
        <button type="button" attrs={{ id: "go", disabled: !ready || !state.picture || state.busy }} on={{ click: () => void draw() }}>
          <span class="i" props={{ innerHTML: state.busy ? "&#xf110;" : "&#xf1fc;" }} />{state.busy ? "Drawing…" : "Draw as SVG"}
        </button>
        {state.busy ? <button type="button" class="tbtn" on={{ click: () => void stop() }}>Stop</button> : null}
      </div>
      <div class="hint">Unlimited-SVG redraws a picture as a structured, editable SVG (groups with ids, paths, text as text): diagrams, charts, CAD, logos, and photos as layered strokes. The picture is seen whole at 2048 x 2048 (flattened on white, padded with grey to a square); the SVG's coordinates are that square at 1024. A long one runs past 10,000 tokens.</div>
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
            : `seeing the picture (2048 x 2048) and reading the prompt… ${fmtT(elapsed)}`}</div>
        : d
          ? <div class={{ live: true, bad: !d.valid }}>
              {`${d.tokens} tokens in ${fmtT(d.seconds)} (tg ${d.tok_s.toFixed(0)} tok/s) after ${fmtT(d.prompt_seconds)} for the picture and prompt (pp ${d.pp_tok_s.toFixed(0)} tok/s) · `}
              {d.valid ? "valid SVG" : `does not parse: ${d.parse_error ?? "?"}`}
              {d.truncated ? " · stopped at max tokens (closed)" : ""}{d.repaired ? " · repaired" : ""}
              {` · ${statsLine(svgStats(d.svg))}`}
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
        <h1><span class="i" props={{ innerHTML: "&#xf1fc;" }} /> {info ? info.model : "Unlimited-SVG"}</h1>
        <GpuPill />
      </div>
      {!info ? <Spinner label="Connecting to the model…" /> : info.loading ? <Spinner label="Loading the model…" /> : null}
      <Stats />
      {state.error && !state.busy ? <pre class="err">{state.error}</pre> : null}
      {info && !info.loading && info.vectorize === false ? <pre class="err">{`${info.model} does not write SVG; this page draws pictures as SVG (serve unlimited-svg or unlimited-svg-q8)`}</pre> : null}
      <Panel id="picture" icon="&#xf03e;" title="Picture" hint={state.picture ? state.picture.name : "none yet"}><Picture /></Panel>
      {state.busy || state.drawn.length
        ? <Panel id="drawing" icon="&#xf1fc;" title="Drawing" hint={state.busy ? "writing…" : `${state.drawn[state.shown]?.tokens ?? 0} tokens`}><Drawing /></Panel>
        : null}
      <Panel id="drawings" icon="&#xf1da;" title="Drawings" hint={`${state.drawn.length} in this page, newest first`}><Drawings /></Panel>
    </div>
  );
}
