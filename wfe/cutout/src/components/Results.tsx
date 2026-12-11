/** The result: the cutout over a checkerboard (or a plain backdrop), the mask, a before / after slider, downloads; the page's own
 *  history (this model's cutouts); one opened large. */
import { jsx } from "../jsx.js";
import { maskOf, open, setBackdrop, setView } from "../actions.js";
import { state } from "../state.js";
import type { Backdrop, HistoryItem, View } from "../types.js";
import { fmtT, saveName } from "../util.js";
import { Compare } from "./Compare.js";
import { Spinner } from "./Spinner.js";

const BACKDROPS: [Backdrop, string][] = [["checker", "checkerboard"], ["white", "white"], ["black", "black"], ["green", "green screen"]];
const VIEWS: [View, string][] = [["cutout", "Cutout"], ["mask", "Mask"], ["compare", "Before / after"]];

const bgClass = (b: Backdrop): string => (b === "checker" ? "checker" : `bg-${b}`);

function Swatches() {
  return (
    <span class="swatches">
      {BACKDROPS.map(([b, t]) => (
        <button type="button" class={{ sw: true, on: state.form.backdrop === b, [bgClass(b)]: true }} attrs={{ title: t, "aria-label": t }} on={{ click: () => setBackdrop(b) }} />
      ))}
    </span>
  );
}

export function Result() {
  const r = state.result;
  if (!r) return <div class="hint">Nothing cut out yet.</div>;
  const f = state.form;
  const bg = bgClass(f.backdrop);
  return (
    <div>
      <div class="tabs views">
        {VIEWS.map(([v, t]) => <button type="button" class={{ tab: true, on: f.view === v }} on={{ click: () => setView(v) }}>{t}</button>)}
        {f.view !== "mask" ? <Swatches /> : null}
      </div>
      {f.view === "cutout"
        ? <div class={`stage3 ${bg}`}><img class="viewimg flat" attrs={{ src: r.url, alt: "the cutout" }} /></div>
        : f.view === "mask"
          ? <div class="stage3 bg-black"><img class="viewimg flat" attrs={{ src: r.maskUrl, alt: "the mask" }} /></div>
          : <Compare id="cmp" kind="image" before={r.before.url} after={r.url} w={r.width} h={r.height} bg={bg} beforeLabel="picture" afterLabel="cutout" />}
      <div class="facts">
        <span>size <b>{`${r.width}×${r.height}`}</b></span>
        <span>mask <b>{r.hard ? "hard (post-processed)" : "soft"}</b></span>
        <span>took <b>{fmtT(r.seconds)}</b></span>
      </div>
      <div class="btns">
        <a class="tbtn" attrs={{ href: r.url, download: saveName(r.before.name, "cutout", "png") }}>save the cutout (PNG with alpha)</a>
        <a class="tbtn" attrs={{ href: r.maskUrl, download: saveName(r.before.name, "mask", "png") }}>save the mask</a>
      </div>
    </div>
  );
}

function Card(props: { h: HistoryItem }) {
  const h = props.h;
  return (
    <figure class="pic">
      <div class="checker"><img class="thumb contain" attrs={{ src: h.url, alt: h.prompt, loading: "lazy" }} on={{ click: () => open(h) }} /></div>
      <figcaption>
        <span class="cap" attrs={{ title: h.prompt }}>{`${h.prompt} · ${h.width}×${h.height}`}</span>
        <span class="acts">
          <a class="tbtn" attrs={{ href: h.url, download: h.url.split("/").pop() ?? "cutout.png" }}>save</a>
          <a class="tbtn" attrs={{ href: maskOf(h.url), download: maskOf(h.url).split("/").pop() ?? "mask.png" }}>mask</a>
        </span>
      </figcaption>
    </figure>
  );
}

export function Gallery() {
  if (!state.historyLoaded) return <Spinner label="Loading what was made…" />;
  if (!state.history.length) return <div class="hint">Nothing cut out here yet.</div>;
  return <div class="pics small">{state.history.map((h) => <Card h={h} />)}</div>;
}

export function Zoom() {
  const h = state.zoom;
  if (!h) return <div />;
  return (
    <div class="zoom" on={{ click: () => open(null) }}>
      <div class="checker zimg"><img attrs={{ src: h.url, alt: h.prompt }} /></div>
      <div class="zcap">{h.prompt}<br /><span class="hint">{`${h.width}×${h.height} · ${fmtT(h.seconds)}`}</span></div>
    </div>
  );
}
