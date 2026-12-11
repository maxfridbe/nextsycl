/** The questions asked in this page, oldest first, each with its picture and answer; the one being written streams in at the end. An
 *  answer picked from the history stands alone. */
import { jsx } from "../jsx.js";
import { state } from "../state.js";
import type { Answer, Reading } from "../types.js";
import { fmtT } from "../util.js";

function Stats(r: Reading) {
  return `${r.prompt_tokens ?? "?"} read${r.read_tok_s ? ` (pp ${r.read_tok_s.toFixed(0)} tok/s)` : ""} · ${r.tokens} written in ${fmtT(r.seconds)}${r.tok_s ? ` (tg ${r.tok_s.toFixed(0)} tok/s)` : ""}`;
}

function Bubble(a: Answer | Reading) {
  const q = "question" in a ? a.question : a.prompt ?? "";
  const pic = "picture" in a ? a.picture : null;
  return (
    <div class="qa">
      <div class="q">
        {pic ? <img class="thumb" attrs={{ src: pic, alt: "the picture asked about" }} /> : null}
        <div>{q}{"system" in a && a.system ? <div class="hint">{`system: ${a.system}`}</div> : null}</div>
      </div>
      <div class="a">
        <pre class="ans">{a.text.trim() || "(the model wrote nothing)"}</pre>
        <div class="row">
          <span class="hint">{Stats(a)}</span>
          <button type="button" class="tbtn" on={{ click: () => void navigator.clipboard?.writeText(a.text.trim()) }}>copy</button>
        </div>
      </div>
    </div>
  );
}

export function Answers() {
  const p = state.progress;
  const live = state.busy
    ? (
      <div class="qa">
        <div class="q">{state.picture ? <img class="thumb" attrs={{ src: state.picture.url, alt: "the picture asked about" }} /> : null}<div>{state.form.question.trim() || "Describe this picture in detail."}</div></div>
        <div class="a">
          <div class="live">{p?.reading ? `${p.tokens ?? 0} tokens · ${fmtT(p.seconds)} · ${p.seconds ? ((p.tokens ?? 0) / p.seconds).toFixed(0) : "—"} tok/s` : "looking at the picture…"}</div>
          <pre class="ans">{p?.reading ? p.text ?? "" : ""}<span class="cursor" /></pre>
        </div>
      </div>
    )
    : null;
  if (state.shown && !state.busy) return <div class="thread">{Bubble(state.shown)}</div>;
  return <div class="thread">{state.thread.map(Bubble)}{live}</div>;
}
