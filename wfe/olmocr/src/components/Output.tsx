/** The reading: the page as Markdown rendered beside the model's own text, either alone, or the text without markup; while it is
 *  written, the text so far. */
import { jsx } from "../jsx.js";
import { download } from "../actions.js";
import { plain } from "../md.js";
import { Doc } from "../mdview.js";
import { render, saveForm, state, type View } from "../state.js";
import { fmtT } from "../util.js";

const VIEWS: [View, string][] = [["side", "Rendered beside the text"], ["doc", "Rendered"], ["raw", "Markdown"], ["text", "Text"]];

export function Output() {
  const r = state.result;
  const p = state.progress;
  if (!r) {
    const so = p?.reading ? p.text ?? "" : "";
    const at = state.pageAt ? `page ${state.pageAt} of ${state.pages.length} · ` : "";
    return (
      <div>
        <div class="live">{at}{p?.reading ? `${p.tokens ?? 0} tokens · ${fmtT(p.seconds)} · ${p.seconds ? ((p.tokens ?? 0) / p.seconds).toFixed(0) : "—"} tok/s` : "seeing the page…"}</div>
        <pre class="raw">{state.partial}{state.pageAt ? `<PAGE>` : ""}{so}<span class="cursor" /></pre>
      </div>
    );
  }
  const raw = r.text;
  const tools = (
    <div class="row">
      <div class="tabs">
        {VIEWS.map(([v, t]) => (
          <button type="button" class={{ tab: true, on: state.view === v }} on={{ click: () => { state.view = v; saveForm(); render(); } }}>{t}</button>
        ))}
      </div>
      <span class="hint">{`${r.pages} page${r.pages === 1 ? "" : "s"} · ${r.prompt_tokens ?? "?"} read${r.read_tok_s ? ` (pp ${r.read_tok_s.toFixed(0)} tok/s)` : ""} · ${r.tokens} written in ${fmtT(r.seconds)}${r.tok_s ? ` (tg ${r.tok_s.toFixed(0)} tok/s)` : ""}`}</span>
      <button type="button" class="tbtn" on={{ click: () => void navigator.clipboard?.writeText(state.view === "text" ? plain(raw) : raw) }}>copy</button>
      <button type="button" class="tbtn" on={{ click: () => download(raw, "page.md") }}>.md</button>
      <button type="button" class="tbtn" on={{ click: () => download(plain(raw), "page.txt") }}>.txt</button>
    </div>
  );
  const body =
    state.view === "raw" ? <pre class="raw">{raw}</pre>
    : state.view === "text" ? <pre class="raw">{plain(raw)}</pre>
    : state.view === "doc" ? Doc(raw)
    : <div class="out split">{Doc(raw)}<pre class="raw">{raw}</pre></div>;
  const empty = !raw.trim()
    ? <pre class="err">{"The model wrote nothing for this (it ended at once). A picture that is not a page can do this; a sharper, upright page helps."}</pre>
    : null;
  return <div>{tools}{empty}{body}</div>;
}
