/** Past decompositions of this model (the server's history, grouped by run) and the viewer that opens one. The server keeps
 *  them, so a run survives a failed page and a reload. */
import { jsx } from "../jsx.js";
import { closeViewer, downloadViewerAll, downloadViewerPsd, downloadViewerLayer, loadHistory, openInEditor, openRun, viewerStep, viewerToggle } from "../actions.js";
import { Checkerboard } from "../layerkit/Checkerboard.js";
import { Compositor } from "../layerkit/Compositor.js";
import { fileUrl } from "../api.js";
import type { HistoryRun } from "../history.js";
import { state } from "../state.js";
import { fmtT } from "../util.js";
import { Panel } from "./Panel.js";

export const when = (created: number): string => (created ? new Date(created * 1000).toLocaleString() : "—");

function RunCard(props: { run: HistoryRun }) {
  const r = props.run;
  return (
    <button type="button" class="hrun" attrs={{ title: "open this run in the viewer", "aria-label": `open the run of ${when(r.created)}` }} on={{ click: () => void openRun(r) }}>
      <div class="hthumbs">
        {r.layers.map((l) => <Checkerboard class="mini"><img attrs={{ src: fileUrl(l.url), alt: `layer ${l.index}`, loading: "lazy" }} /></Checkerboard>)}
      </div>
      <div class="hmeta">
        <div class="hcap">{r.caption || "(no caption)"}</div>
        <div class="hint">{`${when(r.created)} · seed ${r.seed} · ${r.steps} steps · ${fmtT(r.seconds)} · ${r.layers.length} layers · ${r.width}×${r.height}`}</div>
      </div>
    </button>
  );
}

export function History() {
  const hs = state.history;
  return (
    <Panel id="history" icon="&#xf1da;" title="History" hint={`${hs.length} run${hs.length === 1 ? "" : "s"} of this model`}
           tools={[<button type="button" class="tbtn" on={{ click: () => void loadHistory() }}>refresh</button>]}>
      {state.historyError ? <pre class="err">{`the history could not be read: ${state.historyError}`}</pre> : null}
      {hs.length === 0 && !state.historyError ? <div class="hint">No decompositions kept by the server yet.</div> : null}
      <div class="hruns">{hs.map((r) => <RunCard run={r} />)}</div>
    </Panel>
  );
}

/** The modal: the composite, the layer shown large on the checkerboard with prev/next (arrow keys), a toggle a layer, the facts */
export function Viewer() {
  const v = state.viewer;
  if (!v) return null;
  const r = v.run;
  const ls = v.layers;
  const cur = ls?.[v.at];
  return (
    <div class="modal" attrs={{ role: "dialog", "aria-modal": "true", "aria-label": "a past run" }} on={{ click: (e: Event) => { if (e.target === e.currentTarget) closeViewer(); } }}>
      <div class="mbox">
        <div class="mhead">
          <b>{when(r.created)}</b>
          <span class="hint">{`seed ${r.seed} · ${r.steps} steps · ${fmtT(r.seconds)} · ${r.width}×${r.height}`}</span>
          <button type="button" class="tbtn mclose" attrs={{ "aria-label": "close", title: "close (Esc)" }} on={{ click: closeViewer }}>close</button>
        </div>
        <div class="caption"><span class="hint">caption:</span> {r.caption || "—"}</div>
        {v.error ? <pre class="err">{v.error}</pre> : null}
        {!ls && !v.error ? <div class="hint">Loading the layers…</div> : null}
        {ls && cur
          ? <div class="vgrid">
              <figure class="svgbox pv">
                <Compositor layers={ls.map((l) => ({ id: l.id, raster: l.raster, visible: l.visible }))} width={cur.width} height={cur.height} order={state.order} label="the visible layers composited" />
                <figcaption>composite of the visible layers</figcaption>
              </figure>
              <figure class="svgbox pv">
                <Checkerboard class="comp"><img attrs={{ src: cur.url, alt: cur.label }} /></Checkerboard>
                <figcaption>
                  <button type="button" class="tbtn" attrs={{ "aria-label": "previous layer", title: "previous (left arrow)" }} on={{ click: () => viewerStep(-1) }}>prev</button>
                  {` ${cur.label} (${v.at + 1}/${ls.length}) `}
                  <button type="button" class="tbtn" attrs={{ "aria-label": "next layer", title: "next (right arrow)" }} on={{ click: () => viewerStep(1) }}>next</button>
                </figcaption>
              </figure>
            </div>
          : null}
        {ls
          ? <div class="vlayers">
              {ls.map((l, i) => (
                <label class={{ vl: true, cur: i === v.at }}>
                  <input attrs={{ type: "checkbox", checked: l.visible, "aria-label": `show ${l.label} in the composite` }} props={{ checked: l.visible }} on={{ change: () => viewerToggle(i) }} />
                  <button type="button" class="thumbbtn" on={{ click: (e: Event) => { e.preventDefault(); v.at = i; state.viewer = v; viewerStep(0); } }}>
                    <Checkerboard class="mini"><img attrs={{ src: l.url, alt: l.label }} /></Checkerboard>
                  </button>
                  <span>{l.label}</span>
                  <button type="button" class="tbtn" on={{ click: (e: Event) => { e.preventDefault(); downloadViewerLayer(i); } }}>PNG</button>
                </label>
              ))}
            </div>
          : null}
        <div class="row tight">
          <button type="button" attrs={{ disabled: !ls }} on={{ click: () => void downloadViewerAll() }}>Download all (zip)</button>
          <button type="button" attrs={{ disabled: !ls, title: "every layer in place, as Photoshop layers (hidden ones hidden)" }} on={{ click: () => downloadViewerPsd() }}>Download PSD</button>
          <button type="button" class="tbtn" attrs={{ disabled: !ls || state.busy }} on={{ click: () => void openInEditor() }}>Open in editor</button>
        </div>
      </div>
    </div>
  );
}
