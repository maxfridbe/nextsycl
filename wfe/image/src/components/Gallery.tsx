/** Pictures: the last request's, large; the session's, a grid; one opened over the page. */
import { jsx } from "../jsx.js";
import { describeMade, editPicture, reuse } from "../actions.js";
import { render, state } from "../state.js";
import type { Picture } from "../types.js";
import { fmtT } from "../util.js";
import { Spinner } from "./Spinner.js";

function meta(p: Picture): string {
  return `${p.pictures ? `edit of ${p.pictures} · ` : ""}seed ${p.seed} · ${p.steps} steps · ${p.width}×${p.height} · ${fmtT(p.seconds)}` +
    (p.loras.length ? ` · ${p.loras.join(", ")}` : "");
}

/** The prompt a model wrote from the request's (Ideogram's magic prompt), folded away until asked for */
function Revised(props: { p: Picture }) {
  const r = props.p.revised_prompt;
  return r ? <details class="revised"><summary>magic prompt (the caption the model read)</summary><pre>{r}</pre></details> : null;
}

function Card(props: { p: Picture; big: boolean }) {
  const p = props.p;
  return (
    <figure class={{ pic: true, big: props.big }}>
      <img attrs={{ src: p.url, alt: p.prompt, loading: "lazy" }} on={{ click: () => { state.zoom = p; render(); } }} />
      <figcaption>
        <span class="cap" attrs={{ title: p.prompt }}>{props.big ? meta(p) : p.prompt}</span>
        <span class="acts">
          <button type="button" class="tbtn" attrs={{ title: "use this prompt and seed again" }} on={{ click: () => reuse(p) }}>reuse</button>
          {state.info?.edits
            ? <button type="button" class="tbtn" attrs={{ title: "add this picture to an edit" }} on={{ click: () => void editPicture(p) }}>edit</button>
            : null}
          {typeof state.describe.list === "object" && state.describe.list !== null
            ? <button type="button" class="tbtn" attrs={{ title: "the prompt that would draw this picture (Describe panel)" }} on={{ click: () => void describeMade(p) }}>describe</button>
            : null}
          <a class="tbtn" attrs={{ href: p.url, download: p.url.split("/").pop() ?? "picture.png" }}>save</a>
        </span>
      </figcaption>
      {props.big ? <Revised p={p} /> : null}
    </figure>
  );
}

export function Results() {
  const one = state.results.length === 1;
  return <div class={{ pics: true, one }}>{state.results.map((p) => <Card p={p} big={true} />)}</div>;
}

export function Gallery() {
  if (!state.historyLoaded) return <Spinner label="Loading what was made…" />;
  if (!state.history.length) return <div class="hint">Nothing made yet. Ctrl+Enter in the prompt generates.</div>;
  return <div class="pics small">{state.history.map((p) => <Card p={p} big={false} />)}</div>;
}

export function Zoom() {
  const p = state.zoom;
  if (!p) return <div />;
  const close = () => { state.zoom = null; render(); };
  return (
    <div class="zoom" on={{ click: close }}>
      <img attrs={{ src: p.url, alt: p.prompt }} />
      <div class="zcap" on={{ click: (e: Event) => e.stopPropagation() }}>{p.prompt}<br /><span class="hint">{meta(p)}</span><Revised p={p} /></div>
    </div>
  );
}
