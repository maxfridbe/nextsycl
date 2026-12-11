/** The result: the depth map in a colour map of the user's choice (a toggle), a before / after slider, the depth range, downloads;
 *  the page's own history (this model's depth maps). */
import { jsx } from "../jsx.js";
import { openItem, setInvert, setMap, setView, shown } from "../actions.js";
import { MAPS, gradient } from "../colormap.js";
import { state } from "../state.js";
import type { HistoryItem, View } from "../types.js";
import { fmtT, saveName } from "../util.js";
import { Compare } from "./Compare.js";
import { Spinner } from "./Spinner.js";

const VIEWS: [View, string][] = [["depth", "Depth map"], ["compare", "Before / after"]];

const num = (x: number): string => (Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(2));

export function Result() {
  const r = state.result;
  if (!r) return <div class="hint">No depth map yet.</div>;
  const f = state.form;
  const url = shown();
  const compare = f.view === "compare" && !!r.before;
  const plainName = r.before ? saveName(r.before.name, "depth", "png") : r.url.split("/").pop() ?? "depth.png";
  return (
    <div>
      <div class="tabs views">
        {VIEWS.filter(([v]) => v !== "compare" || !!r.before).map(([v, t]) => <button type="button" class={{ tab: true, on: f.view === v }} on={{ click: () => setView(v) }}>{t}</button>)}
      </div>
      <div class="row">
        <span class="chips" attrs={{ role: "group", "aria-label": "colour map" }}>
          {MAPS.map((m) => <button type="button" class={{ chip: true, on: f.map === m }} on={{ click: () => setMap(m) }}>{m}</button>)}
        </span>
        <label class="inline" attrs={{ title: "far bright instead of near bright" }}>
          <input type="checkbox" props={{ checked: f.invert }} on={{ change: (e: Event) => setInvert((e.target as HTMLInputElement).checked) }} />
          far bright
        </label>
        <span class="legend" style={{ background: gradient(f.map, f.invert) }} attrs={{ title: "the colour of far (left) to near (right)" }} />
        <span class="hint">far → near</span>
      </div>
      {compare && r.before
        ? <Compare id="cmp" kind="image" before={r.before.url} after={url ?? r.url} w={r.width} h={r.height} beforeLabel="picture" afterLabel="depth" />
        : url
          ? <img class="viewimg" attrs={{ src: url, alt: "the depth map" }} />
          : <Spinner label="Colouring the map…" />}
      <div class="facts">
        <span>size <b>{`${r.width}×${r.height}`}</b></span>
        {r.range ? <span>depth range <b>{`${num(r.range[0] ?? 0)} to ${num(r.range[1] ?? 0)}`}</b> <span class="hint">(black to white)</span></span> : null}
        {r.seconds !== null ? <span>took <b>{fmtT(r.seconds)}</b></span> : null}
      </div>
      <div class="btns">
        <a class="tbtn" attrs={{ href: r.url, download: plainName }}>save the depth map (grey PNG, near bright)</a>
        {url && !(f.map === "gray" && !f.invert)
          ? <a class="tbtn" attrs={{ href: url, download: saveName(r.before?.name, `depth-${f.map}${f.invert ? "-far-bright" : ""}`, "png") }}>{`save the ${f.map} map`}</a>
          : null}
      </div>
    </div>
  );
}

function Card(props: { h: HistoryItem }) {
  const h = props.h;
  return (
    <figure class="pic">
      <img class="thumb" attrs={{ src: h.url, alt: h.prompt, loading: "lazy", title: "open it above" }} on={{ click: () => openItem(h) }} />
      <figcaption>
        <span class="cap" attrs={{ title: h.prompt }}>{`${h.prompt} · ${h.width}×${h.height}`}</span>
        <span class="acts"><a class="tbtn" attrs={{ href: h.url, download: h.url.split("/").pop() ?? "depth.png" }}>save</a></span>
      </figcaption>
    </figure>
  );
}

export function Gallery() {
  if (!state.historyLoaded) return <Spinner label="Loading what was made…" />;
  if (!state.history.length) return <div class="hint">No depth maps made here yet.</div>;
  return <div class="pics small">{state.history.map((h) => <Card h={h} />)}</div>;
}
