/** What an SVG is made of, counted by its tags (no DOM: the page shows it beside the drawing, the tests run it) */
export interface SvgStats {
  groups: number;
  paths: number;
  shapes: number;
  texts: number;
  images: number;
  total: number;
}

export function svgStats(svg: string): SvgStats {
  const n = (names: string[]) => names.reduce((a, t) => a + (svg.match(new RegExp(`<${t}[\\s>/]`, "g"))?.length ?? 0), 0);
  const total = (svg.match(/<[A-Za-z][\w:.-]*[\s>/]/g) ?? []).length;
  return { groups: n(["g"]), paths: n(["path"]), shapes: n(["rect", "circle", "ellipse", "line", "polygon", "polyline"]), texts: n(["text"]), images: n(["image"]), total };
}

export function statsLine(s: SvgStats): string {
  const parts: [number, string][] = [[s.groups, "group"], [s.paths, "path"], [s.shapes, "shape"], [s.texts, "text"], [s.images, "image"]];
  return parts.filter(([c]) => c > 0).map(([c, w]) => `${c} ${w}${c === 1 ? "" : "s"}`).join(" · ") || `${s.total} elements`;
}
