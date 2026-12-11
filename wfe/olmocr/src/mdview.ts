/** The reading's Markdown drawn as nodes (md.ts's blocks): headings, paragraphs, lists, code, equations as LaTeX source, figures as
 *  labelled boxes, and HTML tables kept as a safe tree (only table tags and colspan / rowspan pass; everything else becomes text). */
import { h } from "../../vendor/snabbdom/h.js";
import type { VNode } from "../../vendor/snabbdom/vnode.js";
import { pages, parse, type Inline, type MdBlock } from "./md.js";

type Kid = VNode | string;

const KEEP = new Set(["table", "thead", "tbody", "tfoot", "tr", "td", "th", "b", "i", "br", "sup", "sub", "p", "span", "strong", "em"]);

function tree(n: Node): Kid[] {
  if (n.nodeType === Node.TEXT_NODE) return [n.textContent ?? ""];
  if (n.nodeType !== Node.ELEMENT_NODE) return [];
  const el = n as Element;
  const kids = Array.from(el.childNodes).flatMap(tree);
  const tag = el.tagName.toLowerCase();
  if (!KEEP.has(tag)) return kids;
  const attrs: Record<string, string> = {};
  for (const a of ["colspan", "rowspan"]) {
    const v = el.getAttribute(a);
    if (v && /^\d{1,2}$/.test(v)) attrs[a] = v;
  }
  return [h(tag, { attrs }, kids)];
}

function inl(k: Inline[]): Kid[] {
  return k.flatMap((x): Kid[] => {
    switch (x.t) {
      case "text": return [x.s];
      case "code": return [h("code", {}, x.s)];
      case "bold": return [h("strong", {}, inl(x.kids))];
      case "em": return [h("em", {}, inl(x.kids))];
      case "math": return [h("code.tex", {}, x.s)];
      case "br": return [h("br")];
      case "fig": {
        // the model's label for a figure: its description and where it sat on the page (page_x_y_w_h.png)
        const at = /^page_(\d+)_(\d+)_(\d+)_(\d+)/.exec(x.ref);
        return [h("span.figbox", {}, [h("b", {}, "figure"), ` ${x.alt}`, at ? h("small", {}, ` at ${at[1]},${at[2]} · ${at[3]}×${at[4]}`) : ""])];
      }
    }
  });
}

function block(b: MdBlock): VNode {
  switch (b.t) {
    case "h": return h(`h${Math.min(4, b.level)}`, {}, inl(b.kids));
    case "p": return h("p", {}, inl(b.kids));
    case "list": return h(b.ordered ? "ol" : "ul", {}, b.items.map((it) => h("li", {}, inl(it))));
    case "code": return h("pre.code", {}, b.s);
    case "math": return h("pre.tex", {}, b.s);
    case "quote": return h("blockquote", {}, inl(b.kids));
    case "hr": return h("hr");
    case "table": {
      const d = new DOMParser().parseFromString(b.html, "text/html");
      return h("div.tbl", {}, Array.from(d.body.childNodes).flatMap(tree));
    }
  }
}

/** The reading as a document: page by page when there are several */
export function Doc(raw: string): VNode {
  const all = pages(raw);
  if (all.length === 1) return h("div.doc", {}, parse(raw).map(block));
  return h("div.doc", {}, all.flatMap((p, i) => [h("div.pagehead", {}, `Page ${i + 1}`), ...parse(p).map(block)]));
}
