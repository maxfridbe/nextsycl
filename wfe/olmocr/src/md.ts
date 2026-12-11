/** olmOCR-2's output, read: Markdown with HTML tables, LaTeX equations and figures labelled
 *  `![Alt text](page_startx_starty_width_height.png)`. Pure (no DOM, no snabbdom): the block structure and the inline
 *  pieces, which mdview.ts draws and the tests run. */

/** A reading of several pages, page by page (each starts at a `<PAGE>` mark; one page: the whole) */
export function pages(raw: string): string[] {
  if (!raw.includes("<PAGE>")) return [raw];
  return raw.split("<PAGE>").filter((p, i) => i > 0 || p.trim() !== "");
}

export type Inline =
  | { t: "text"; s: string }
  | { t: "code"; s: string }
  | { t: "bold"; kids: Inline[] }
  | { t: "em"; kids: Inline[] }
  | { t: "math"; s: string }
  | { t: "fig"; alt: string; ref: string }
  | { t: "br" };

export type MdBlock =
  | { t: "h"; level: number; kids: Inline[] }
  | { t: "p"; kids: Inline[] }
  | { t: "list"; ordered: boolean; items: Inline[][] }
  | { t: "code"; s: string; lang: string }
  | { t: "table"; html: string }
  | { t: "math"; s: string }
  | { t: "quote"; kids: Inline[] }
  | { t: "hr" };

const INLINE = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(!\[[^\]]*\]\([^)\n]*\))|(\*[^*\s][^*\n]*\*)|(\$\$[^$]+\$\$|\$[^$\n]+\$|\\\([^\n]*?\\\))|(<br\s*\/?>)/g;

/** Inline pieces: code, bold, italic, figures, math, line breaks; links keep their text */
export function inline(src: string): Inline[] {
  const s = src.replace(/(^|[^!])\[([^\]\n]+)\]\([^)\n]*\)/g, "$1$2");
  const out: Inline[] = [];
  let last = 0;
  for (const m of s.matchAll(INLINE)) {
    const at = m.index ?? 0;
    if (at > last) out.push({ t: "text", s: s.slice(last, at) });
    last = at + m[0].length;
    if (m[1]) out.push({ t: "code", s: m[1].slice(1, -1) });
    else if (m[2]) out.push({ t: "bold", kids: inline(m[2].slice(2, -2)) });
    else if (m[3]) {
      const f = /^!\[([^\]]*)\]\(([^)]*)\)$/.exec(m[3]);
      out.push({ t: "fig", alt: f?.[1] ?? "", ref: f?.[2] ?? "" });
    } else if (m[4]) out.push({ t: "em", kids: inline(m[4].slice(1, -1)) });
    else if (m[5]) out.push({ t: "math", s: m[5] });
    else out.push({ t: "br" });
  }
  if (last < s.length) out.push({ t: "text", s: s.slice(last) });
  return out;
}

const LIST = /^\s*([-*+]|\d+[.)])\s+(.*)$/;
const HR = /^\s*(-{3,}|\*{3,}|_{3,})\s*$/;
const startsBlock = (l: string): boolean => /^\s*(#{1,6}\s|```|>|<table|\$\$|\\\[)/i.test(l) || HR.test(l) || LIST.test(l);

/** The blocks of one page's Markdown */
export function parse(md: string): MdBlock[] {
  const lines = md.replace(/\r\n?/g, "\n").split("\n");
  const out: MdBlock[] = [];
  let i = 0;
  while (i < lines.length) {
    const l = lines[i] ?? "";
    if (!l.trim()) { i++; continue; }
    const fence = /^\s*```\s*(\w*)/.exec(l);
    if (fence) {
      const body: string[] = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i] ?? ""); i++) body.push(lines[i] ?? "");
      i++;
      out.push({ t: "code", s: body.join("\n"), lang: fence[1] ?? "" });
      continue;
    }
    if (/^\s*<table/i.test(l)) {
      const body: string[] = [];
      for (; i < lines.length; i++) {
        body.push(lines[i] ?? "");
        if (/<\/table>/i.test(lines[i] ?? "")) { i++; break; }
      }
      out.push({ t: "table", html: body.join("\n") });
      continue;
    }
    if (/^\s*(\$\$|\\\[)/.test(l)) {
      const t = l.trim();
      const close = t.startsWith("$$") ? "$$" : "\\]";
      // all on one line: $$ x $$
      if (t.length > 4 && t.endsWith(close)) {
        out.push({ t: "math", s: t.slice(2, -2).trim() });
        i++;
        continue;
      }
      const body: string[] = [t.slice(2)];
      for (i++; i < lines.length; i++) {
        const u = (lines[i] ?? "").trim();
        if (u.endsWith(close)) { body.push(u.slice(0, -close.length)); i++; break; }
        body.push(lines[i] ?? "");
      }
      out.push({ t: "math", s: body.join("\n").trim() });
      continue;
    }
    const hd = /^\s*(#{1,6})\s+(.*?)\s*#*\s*$/.exec(l);
    if (hd) { out.push({ t: "h", level: hd[1]?.length ?? 1, kids: inline(hd[2] ?? "") }); i++; continue; }
    if (HR.test(l)) { out.push({ t: "hr" }); i++; continue; }
    if (/^\s*>/.test(l)) {
      const body: string[] = [];
      for (; i < lines.length && /^\s*>/.test(lines[i] ?? ""); i++) body.push((lines[i] ?? "").replace(/^\s*>\s?/, ""));
      out.push({ t: "quote", kids: inline(body.join("\n")) });
      continue;
    }
    const li = LIST.exec(l);
    if (li) {
      const ordered = /\d/.test(li[1] ?? "");
      const items: Inline[][] = [];
      for (; i < lines.length; i++) {
        const cur = lines[i] ?? "";
        const m = LIST.exec(cur);
        if (m) { items.push(inline(m[2] ?? "")); continue; }
        // a wrapped line continues the last item
        const last = items[items.length - 1];
        if (cur.trim() && /^\s{2,}\S/.test(cur) && last) { last.push(...inline(" " + cur.trim())); continue; }
        break;
      }
      out.push({ t: "list", ordered, items });
      continue;
    }
    const body: string[] = [];
    for (; i < lines.length && (lines[i] ?? "").trim() && (body.length === 0 || !startsBlock(lines[i] ?? "")); i++) body.push((lines[i] ?? "").trim());
    out.push({ t: "p", kids: inline(body.join("\n")) });
  }
  return out;
}

/** An inline run as plain text: markup gone, a figure as its label */
export function inlineText(k: Inline[]): string {
  return k.map((x): string => {
    switch (x.t) {
      case "text": case "code": case "math": return x.s;
      case "bold": case "em": return inlineText(x.kids);
      case "fig": return `[figure: ${x.alt}]`;
      case "br": return "\n";
    }
  }).join("");
}

/** A table's HTML as tab-separated rows (no DOM: the tags read by hand) */
export function tableText(html: string): string {
  const rows = [...html.matchAll(/<tr[^>]*>([\s\S]*?)<\/tr>/gi)];
  return rows.map((r) => [...(r[1] ?? "").matchAll(/<t[dh][^>]*>([\s\S]*?)<\/t[dh]>/gi)]
    .map((c) => (c[1] ?? "").replace(/<br\s*\/?>/gi, " ").replace(/<[^>]+>/g, "").replace(/&nbsp;/g, " ").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").trim())
    .join("\t")).join("\n");
}

/** One page's text without markup: headings and paragraphs as lines, tables tab-separated */
function pagePlain(md: string): string {
  return parse(md).map((b): string => {
    switch (b.t) {
      case "h": case "p": case "quote": return inlineText(b.kids);
      case "list": return b.items.map((it, n) => `${b.ordered ? `${n + 1}.` : "-"} ${inlineText(it)}`).join("\n");
      case "code": case "math": return b.s;
      case "table": return tableText(b.html);
      case "hr": return "";
    }
  }).filter(Boolean).join("\n\n");
}

/** The reading's text alone (several pages: each under a line saying which) */
export function plain(raw: string): string {
  const all = pages(raw);
  if (all.length > 1) return all.map((p, i) => `--- page ${i + 1} ---\n${pagePlain(p)}`).join("\n\n");
  return pagePlain(raw);
}
