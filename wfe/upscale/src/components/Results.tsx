/** The result: before / after slider, its facts, download; the page's own history (this model's upscales); one opened large. */
import { jsx } from "../jsx.js";
import { isClip, open } from "../actions.js";
import { state } from "../state.js";
import type { HistoryItem, Result } from "../types.js";
import { fmtT, saveName } from "../util.js";
import { Compare } from "./Compare.js";
import { Spinner } from "./Spinner.js";

export function Facts(props: { r: Result }) {
  const r = props.r;
  const bits: [string, string][] = [
    ["variant", r.variant],
    ["scale", `${r.scale}x`],
    ["from", `${r.before.w}×${r.before.h}`],
    ["to", `${r.width}×${r.height}`],
    ["took", fmtT(r.seconds)],
  ];
  if (r.noise !== null) bits.push(["denoise", r.noise < 0 ? "none" : String(r.noise)]);
  if (r.tiles) bits.push(["tiles", `${r.tiles}${r.tile ? ` of ${r.tile}px` : ""}`]);
  if (r.frames) bits.push(["frames", `${r.frames}${r.fps ? ` at ${r.fps}` : ""}${r.seconds > 0 ? ` · ${(r.frames / r.seconds).toFixed(2)} frames/s` : ""}`]);
  if (r.wh != null) bits.push(["energy", `${r.wh.toFixed(2)} Wh`]);
  return <div class="facts">{bits.map(([k, v]) => <span>{k} <b>{v}</b></span>)}</div>;
}

export function Result() {
  const r = state.result;
  if (!r) return <div class="hint">Nothing upscaled yet.</div>;
  const name = saveName(r.before.name, `${r.variant}-x${r.scale}`, r.kind === "video" ? "mp4" : "png");
  return (
    <div>
      <Compare id="cmp" kind={r.kind} before={r.before.url} after={r.url} w={r.width} h={r.height} beforeLabel={`before ${r.before.w}×${r.before.h}`} afterLabel={`after ${r.width}×${r.height}`} />
      <Facts r={r} />
      <div class="btns">
        <a class="tbtn" attrs={{ href: r.url, download: name }}>{`save the upscaled ${r.kind === "video" ? "clip" : "picture"}`}</a>
      </div>
    </div>
  );
}

function Card(props: { h: HistoryItem }) {
  const h = props.h;
  const clip = isClip(h);
  return (
    <figure class="pic">
      {clip
        ? <video class="thumb" attrs={{ src: h.url, controls: true, muted: true, preload: "metadata" }} />
        : <img class="thumb" attrs={{ src: h.url, alt: h.prompt, loading: "lazy" }} on={{ click: () => open(h) }} />}
      <figcaption>
        <span class="cap" attrs={{ title: h.prompt }}>{`${h.prompt} · ${h.width}×${h.height}`}</span>
        <span class="acts"><a class="tbtn" attrs={{ href: h.url, download: h.url.split("/").pop() ?? "upscaled" }}>save</a></span>
      </figcaption>
    </figure>
  );
}

export function Gallery() {
  if (!state.historyLoaded) return <Spinner label="Loading what was made…" />;
  if (!state.history.length) return <div class="hint">Nothing upscaled here yet.</div>;
  return <div class="pics small">{state.history.map((h) => <Card h={h} />)}</div>;
}

export function Zoom() {
  const h = state.zoom;
  if (!h) return <div />;
  return (
    <div class="zoom" on={{ click: () => open(null) }}>
      <img attrs={{ src: h.url, alt: h.prompt }} />
      <div class="zcap">{h.prompt}<br /><span class="hint">{`${h.width}×${h.height} · ${fmtT(h.seconds)}`}</span></div>
    </div>
  );
}
