/** Formatting. */
export { fmtT, baseName } from "../kit/fmt.js";

/** 123456 -> "123k" */
export const kilo = (n: number | null | undefined): string =>
  n === null || n === undefined ? "—" : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n);

/** The status line after a request: how long, and what came out */
export const doneWords = (m: { triangles?: number; gaussians?: number; rigged?: number | null; animated?: number | null; wh?: number | null } | undefined, secs: number): string =>
  `done in ${secs.toFixed(1)} s` + (m?.triangles ? ` · ${m.triangles} triangles` : "") + (m?.gaussians ? ` · ${m.gaussians} Gaussian splats` : "") +
  (m?.rigged ? ` · ${m.rigged} bones` : "") + (m?.animated ? ` · ${m.animated} frames` : "") + (m?.wh != null ? ` · ${m.wh.toFixed(2)} Wh` : "");

export const bytes =(n: number | undefined): string =>
  n === undefined ? "" : n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.round(n / 1024)} KB`;
