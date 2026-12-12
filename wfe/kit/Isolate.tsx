/** A voice isolator's controls and its answer, model-agnostic (lifted from wfe/audio's Isolate panel): the settings its
 *  info.isolator says it has - a streaming model's look-ahead positions, an offline model's chunk and crossfade - plus
 *  the answer's rate and whether the background file is wanted, and the before/after players. Controlled: the page owns
 *  the values and builds the request (its request.ts). */
import { jsx } from "./jsx.js";
import { baseName, fmtT } from "./fmt.js";
import { NumberField } from "./Fields.js";
import type { IsolateAnswer, Isolator } from "./types.js";

export interface IsolateValues {
  /** a streaming model's look-ahead (ms); null: the model's default */
  lookahead: number | null;
  /** an offline model's chunk and crossfade (s); null: the checkpoint's own */
  chunk: number | null;
  overlap: number | null;
  /** the answer's rate (Hz); null: the recording's own */
  rate: number | null;
  /** the background file too */
  background: boolean;
}

export interface IsolateSetters {
  lookahead: (v: number) => void;
  chunk: (v: number | null) => void;
  overlap: (v: number | null) => void;
  rate: (v: number | null) => void;
  background: (v: boolean) => void;
}

/** What this model's settings are: only those its info.isolator has (a streaming one has look-ahead positions and no
 *  chunks; an offline one the reverse) */
export function IsolateSettings(props: { iso: Isolator; values: IsolateValues; set: IsolateSetters }) {
  const { iso, values: v, set } = props;
  const streaming = iso.lookahead_ms.length > 0;
  const la = v.lookahead ?? iso.default_lookahead_ms;
  return (
    <div>
      {streaming
        ? <div class="row">
            <span class="lab">look-ahead</span>
            <span class="chips">{iso.lookahead_ms.map((ms) => (
              <button type="button" class={{ chip: true, on: la === ms }} on={{ click: () => set.lookahead(ms) }}>{`${ms} ms`}</button>
            ))}</span>
            <span class="hint">the recording is rendered exactly as a live stream would give it; more look-ahead is a little cleaner and later (a live session's latency: 42.7 ms + the look-ahead)</span>
          </div>
        : <div class="hint">{`offline: every frame sees its whole ${iso.chunk_seconds ?? 8} s chunk (chunks overlap by ${iso.overlap_seconds ?? 2} s)`}</div>}
      <div class="row">
        {!streaming
          ? <NumberField label="chunk (s)" value={v.chunk} min={0.05} max={60} step={0.5} nullable placeholder={String(iso.chunk_seconds ?? 8)}
                         title="the render's chunk; the checkpoint's own is the best" onChange={set.chunk} />
          : null}
        {!streaming
          ? <NumberField label="crossfade (s)" value={v.overlap} min={0} max={30} step={0.5} nullable placeholder={String(iso.overlap_seconds ?? 2)}
                         title="the chunks' overlap; at most half a chunk" onChange={set.overlap} />
          : null}
        <NumberField label="answer rate (Hz)" value={v.rate} min={8000} max={192000} step={1000} nullable placeholder="the recording's"
                     title="the voice and the background resampled to this; empty: the recording's own rate" onChange={set.rate} />
        <label attrs={{ title: "off: the voice alone (no background file)" }}>background
          <input attrs={{ type: "checkbox" }} props={{ checked: v.background }} on={{ change: (e: Event) => set.background((e.target as HTMLInputElement).checked) }} />
        </label>
      </div>
    </div>
  );
}

/** The recording and what came of it: before / voice / background, each with a player and a download */
export function IsolateResult(props: { source: { url: string; name: string } | null; answer: IsolateAnswer }) {
  const a = props.answer;
  const n = a.nextsycl;
  return (
    <div class="isoresult">
      {props.source
        ? <div class="row"><span class="lab">before</span><audio attrs={{ src: props.source.url, controls: true, preload: "auto" }} /><span class="hint">{props.source.name}</span></div>
        : null}
      {a.data.map((d) => (
        <div class="row">
          <span class="lab">{d.role}</span>
          <audio attrs={{ src: d.url, controls: true, preload: "auto" }} />
          <a class="tbtn" attrs={{ href: d.url, download: baseName(d.url, `${d.role}.wav`) }}>save</a>
          <span class="hint">{d.format ?? ""}</span>
        </div>
      ))}
      <div class="hint">
        {`${n.seconds.toFixed(1)} s of recording in ${fmtT(n.took)} (${(n.seconds / Math.max(n.took, 1e-6)).toFixed(1)}× real time)${n.lookahead_ms != null ? ` · look-ahead ${n.lookahead_ms} ms` : ""}${n.rate ? ` · ${n.rate / 1000} kHz` : ""}`}
      </div>
    </div>
  );
}
