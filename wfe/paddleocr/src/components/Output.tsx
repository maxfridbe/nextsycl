/** The reading, shown as the element it is: text lines, a table drawn as a table (and copied as tab-separated rows or HTML), a formula as
 *  LaTeX to copy, a chart as its table, a seal's text, or spotted lines on the page with their boxes; the model's raw text beside. While
 *  it is written, the text so far. */
import { jsx } from "../jsx.js";
import { download } from "../actions.js";
import { blocks, colour, pages, plain, render as block } from "../ocr.js";
import { elementOf, render, saveForm, state, type View } from "../state.js";
import { fmtT } from "../util.js";

const TITLES: Record<string, string> = { ocr: "Text", table: "Table", formula: "Formula", chart: "Chart table", seal: "Seal text", spotting: "Lines" };

function Boxes(raw: string) {
  const all = pages(raw);
  const n = Math.min(all.length, state.resultPages.length);
  if (!n) return <div class="hint">The boxes are drawn over the pages read here (a reading from the history has no pictures).</div>;
  const at = Math.min(state.boxPage, n - 1);
  const page = state.resultPages[at];
  const text = all[at] ?? "";
  if (!page) return null;
  return (
    <div>
      {n > 1
        ? <div class="tabs">{Array.from({ length: n }, (_, i) => (
            <button type="button" class={{ tab: true, on: i === at }} on={{ click: () => { state.boxPage = i; render(); } }}>{`page ${i + 1}`}</button>
          ))}</div>
        : null}
      <div class="boxes">
        <img attrs={{ src: page.url, alt: page.name }} />
        {blocks(text).filter((b) => b.box).map((b) => {
          const [x1, y1, x2, y2] = b.box as [number, number, number, number];
          const c = colour(b.label);
          return (
            <div class="bx" attrs={{ title: `${b.label}: ${b.text.replace(/<[^>]+>/g, " ").slice(0, 300)}` }}
                 style={{ left: `${(x1 / 999) * 100}%`, top: `${(y1 / 999) * 100}%`, width: `${((x2 - x1) / 999) * 100}%`,
                          height: `${((y2 - y1) / 999) * 100}%`, borderColor: c }}>
              <span style={{ background: c }}>{b.text.replace(/\s+/g, " ").slice(0, 24) || b.label}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/** A formula: its LaTeX as the model wrote it, one block a page */
function Formula(raw: string) {
  return (
    <div class="doc">
      {pages(raw).flatMap((p, i, all) => [
        all.length > 1 ? <div class="pagehead">{`Page ${i + 1}`}</div> : null,
        <pre class="tex">{p.trim()}</pre>,
      ]).filter((x) => x !== null)}
    </div>
  );
}

/** The element as what it is: a table, its blocks, the spotted lines */
function Doc(raw: string, el: string) {
  if (el === "formula") return Formula(raw);
  const all = pages(raw);
  if (all.length === 1) return <div class="doc">{blocks(raw).map(block)}</div>;
  return (
    <div class="doc">
      {all.flatMap((p, i) => [<div class="pagehead">{`Page ${i + 1}`}</div>, ...blocks(p).map(block)])}
    </div>
  );
}

export function Output() {
  const r = state.result;
  const p = state.progress;
  if (!r) {
    const so = p?.reading ? p.text ?? "" : "";
    const at = state.pageAt ? `page ${state.pageAt} of ${state.resultPages.length} · ` : "";
    return (
      <div>
        <div class="live">{at}{p?.reading ? `${p.tokens ?? 0} tokens · ${fmtT(p.seconds)} · ${p.seconds ? ((p.tokens ?? 0) / p.seconds).toFixed(0) : "—"} tok/s` : "seeing the picture…"}</div>
        <pre class="raw">{state.partial}{state.pageAt ? `<PAGE>` : ""}{so}<span class="cursor" /></pre>
      </div>
    );
  }
  const raw = r.text;
  const el = elementOf(r);
  const spotted = raw.includes("<|det|>");
  const views: [View, string][] = [["doc", TITLES[el] ?? "Text"], ...(spotted ? [["boxes", "On the page"] as [View, string]] : []), ["raw", "Raw"], ["text", "Plain text"]];
  const view: View = state.view === "boxes" && !spotted ? "doc" : state.view;
  const asTable = el === "table" || el === "chart";
  const tools = (
    <div class="row">
      <div class="tabs">
        {views.map(([v, t]) => (
          <button type="button" class={{ tab: true, on: view === v }} on={{ click: () => { state.view = v; saveForm(); render(); } }}>{t}</button>
        ))}
      </div>
      <span class="hint">{`${r.pages} page${r.pages === 1 ? "" : "s"} · ${r.prompt_tokens ?? "?"} read${r.read_tok_s ? ` (pp ${r.read_tok_s.toFixed(0)} tok/s)` : ""} · ${r.tokens} written in ${fmtT(r.seconds)}${r.tok_s ? ` (tg ${r.tok_s.toFixed(0)} tok/s)` : ""}`}</span>
      <button type="button" class="tbtn" on={{ click: () => void navigator.clipboard?.writeText(view === "raw" || el === "formula" ? raw.trim() : plain(raw)) }}>{el === "formula" ? "copy LaTeX" : asTable ? "copy as rows" : "copy"}</button>
      {asTable ? <button type="button" class="tbtn" on={{ click: () => download(raw, "table.html") }}>.html</button> : null}
      {el === "formula" ? <button type="button" class="tbtn" on={{ click: () => download(raw.trim(), "formula.tex") }}>.tex</button> : null}
      <button type="button" class="tbtn" on={{ click: () => download(plain(raw), "reading.txt") }}>.txt</button>
    </div>
  );
  const body =
    view === "raw" ? <pre class="raw">{raw}</pre>
    : view === "text" ? <pre class="raw">{plain(raw)}</pre>
    : view === "boxes" ? Boxes(raw)
    : Doc(raw, el);
  const empty = !raw.trim()
    ? <pre class="err">{`The model wrote nothing for this (it ended at once). ${el === "ocr" ? "A tiny picture or one without text can do this; a larger, sharper one helps." : "Crop the picture to the element (a table, a formula, a chart) and read it again."}`}</pre>
    : null;
  return <div>{tools}{empty}{body}</div>;
}
