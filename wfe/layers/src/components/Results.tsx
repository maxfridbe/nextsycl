/** The result of the level shown: the breadcrumb of levels, the caption, the preview (the original beside the composite of
 *  the visible layers, or a slider between them), the layer list with its actions. */
import { jsx } from "../jsx.js";
import { decomposeAgain, downloadAll, downloadComposite, downloadLayer, downloadPsd, flipOrder, goTo, select, showAll, toggle } from "../actions.js";
import { Checkerboard } from "../layerkit/Checkerboard.js";
import { Compositor } from "../layerkit/Compositor.js";
import type { CompositorLayer } from "../layerkit/Compositor.js";
import { LayerStack } from "../layerkit/LayerStack.js";
import type { StackLayer } from "../layerkit/LayerStack.js";
import { level, render, saveForm, state } from "../state.js";
import type { Compare } from "../state.js";
import type { Layer, Result } from "../types.js";
import { fmtT } from "../util.js";

export function Trail() {
  const t = state.trail;
  if (t.length < 2) return null;
  return (
    <nav class="crumbs" attrs={{ "aria-label": "levels" }}>
      {t.all.map((lv, i) => (
        <span class="crumb">
          {i ? <span class="sepc" attrs={{ "aria-hidden": "true" }}>›</span> : null}
          <button type="button" class={{ tbtn: true, cur: i === t.index }} attrs={{ "aria-current": i === t.index ? "page" : "false", disabled: state.busy }}
                  on={{ click: () => goTo(i) }}>{i === 0 ? "picture" : lv.title.split(" > ").pop() ?? lv.title}</button>
        </span>
      ))}
      {t.index > 0 ? <button type="button" class="tbtn back" attrs={{ disabled: state.busy }} on={{ click: () => goTo(t.index - 1) }}>back</button> : null}
    </nav>
  );
}

function Caption(props: { r: Result }) {
  const r = props.r;
  return (
    <div class="caption">
      <span class="hint">caption{r.captioned ? " (written by the model)" : " (yours)"}:</span> {r.caption || "—"}
    </div>
  );
}

const asItems = (r: Result): CompositorLayer[] => r.layers.map((l) => ({ id: l.id, raster: l.raster, visible: l.visible }));
const asStack = (r: Result): StackLayer[] => r.layers.map((l) => ({ id: l.id, label: l.label, src: l.url, visible: l.visible, width: l.width, height: l.height }));

function Preview(props: { r: Result; original: string }) {
  const { r, original } = props;
  const sel = r.layers.find((l) => l.id === state.selected);
  const one = (l: Layer) => (
    <Checkerboard class="comp"><img attrs={{ src: l.url, alt: l.label }} /></Checkerboard>
  );
  const comp = sel
    ? one(sel)
    : <Compositor layers={asItems(r)} width={r.width} height={r.height} order={state.order} label="the visible layers composited" />;
  const tab = (v: Compare, label: string) => (
    <button type="button" class={{ tab: true, on: state.compare === v }} attrs={{ "aria-pressed": String(state.compare === v) }}
            on={{ click: () => { state.compare = v; render(); } }}>{label}</button>
  );
  const right = sel ? `${sel.label} alone` : "composite of the visible layers";
  return (
    <div>
      <div class="tabs">{tab("side", "Side by side")}{tab("slider", "Slider")}</div>
      {state.compare === "slider"
        ? <div class="slidebox">
            <div class="under">{comp}</div>
            <div class="over" style={{ clipPath: `inset(0 ${100 - state.split}% 0 0)` }}>
              <Checkerboard class="comp"><img attrs={{ src: original, alt: "the original picture" }} /></Checkerboard>
            </div>
            <input class="slider" attrs={{ type: "range", min: 0, max: 100, step: 1, "aria-label": "original on the left, composite on the right" }}
                   props={{ value: String(state.split) }} on={{ input: (e: Event) => { state.split = Number((e.target as HTMLInputElement).value); render(); } }} />
          </div>
        : <div class="out split">
            <figure class="svgbox pv"><Checkerboard class="comp"><img attrs={{ src: original, alt: "the original picture" }} /></Checkerboard><figcaption>the original</figcaption></figure>
            <figure class="svgbox pv">{comp}<figcaption>{right}</figcaption></figure>
          </div>}
    </div>
  );
}

export function Results() {
  const lv = level();
  const r = lv?.result;
  if (!lv || !r) return null;
  const stack = asStack(r);
  const actions = (s: StackLayer) => {
    const l = r.layers.find((x) => x.id === s.id);
    if (!l) return [];
    return [
      <button type="button" class="tbtn" attrs={{ title: `download ${l.label} as a PNG` }} on={{ click: () => downloadLayer(l) }}>PNG</button>,
      <button type="button" class="tbtn" attrs={{ title: `take ${l.label} apart again`, disabled: state.busy }} on={{ click: () => void decomposeAgain(l) }}>decompose again</button>,
    ];
  };
  return (
    <div>
      <Trail />
      <Caption r={r} />
      <div class="split2">
        <Preview r={r} original={lv.input.url} />
        <div>
          <div class="row tight">
            <button type="button" class="tbtn" on={{ click: () => showAll(true) }}>show all</button>
            <button type="button" class="tbtn" on={{ click: () => showAll(false) }}>hide all</button>
            <button type="button" class="tbtn" attrs={{ title: "the engine returns the bottom layer first; flip it for a model that does the other way", "aria-pressed": String(state.order === "top-first") }}
                    on={{ click: () => { flipOrder(); saveForm(); } }}>
              {state.order === "bottom-first" ? "order: bottom first" : "order: top first"}
            </button>
          </div>
          <LayerStack layers={stack} order={state.order} selected={state.selected} onToggle={toggle} onSelect={select} actions={actions} />
          <div class="row tight">
            <button type="button" attrs={{ id: "zip" }} on={{ click: () => void downloadAll() }}>Download all (zip)</button>
            <button type="button" attrs={{ id: "psd", title: "every layer in place, as Photoshop layers (hidden ones hidden)" }} on={{ click: () => downloadPsd() }}>Download PSD</button>
            <button type="button" class="tbtn" on={{ click: () => void downloadComposite() }}>composite PNG</button>
          </div>
        </div>
      </div>
      <div class="hint timing">
        {`${r.layers.length} layers at ${r.width}×${r.height} · seed ${r.seed} · ${r.steps} steps · ${fmtT(r.seconds)} on the card (${fmtT(r.took)} with the transfer)${r.wh != null ? ` · ${r.wh.toFixed(2)} Wh` : ""}`}
      </div>
    </div>
  );
}
