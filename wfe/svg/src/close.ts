/** An SVG still being written, closed enough to draw: cut back to the last whole tag, every element still open closed in
 *  order. The server's answer is closed properly (nextsycl_image::svg, checked as XML); this is only the live preview. */
export function closeLive(text: string): string {
  const start = text.indexOf("<svg");
  if (start < 0) return "";
  let s = text.slice(start);
  // up to the last whole tag
  const lt = s.lastIndexOf("<");
  const gt = s.lastIndexOf(">");
  if (lt > gt) s = s.slice(0, lt);
  if (s.trimEnd().endsWith("</svg>")) return s;
  // the elements still open: a stack over the tags (comments, declarations and self-closed tags skipped)
  const open: string[] = [];
  const re = /<(\/?)([A-Za-z][\w:.-]*)[^>]*?(\/?)>/g;
  for (let m = re.exec(s); m; m = re.exec(s)) {
    const [, close, name, self] = m;
    if (!name || self) continue;
    if (close) {
      const i = open.lastIndexOf(name);
      if (i >= 0) open.length = i;
    } else open.push(name);
  }
  // text inside an element the model was writing (a <text> or <style>) is kept; the rest closed
  return s + open.reverse().map((n) => `</${n}>`).join("");
}

/** A data URL that draws an SVG text in an <img> (scripts in it never run there) */
export function svgUrl(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}
