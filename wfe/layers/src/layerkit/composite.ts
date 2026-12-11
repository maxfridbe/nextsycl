/** Straight-alpha "over" compositing of RGBA layers, pure (no canvas, no DOM): the page decodes each layer to a Raster
 *  once and recomposites here whenever a visibility toggle or the order changes. Knows nothing of any model. */

export interface Raster {
  width: number;
  height: number;
  /** RGBA, 4 bytes a pixel, not premultiplied (what a canvas's getImageData and a PNG decoder give) */
  data: Uint8ClampedArray;
}

/** The order a list of layers is given in. A layer-decomposing model returns them bottom first (the background, then each
 *  layer above the one before); another model may answer top first - the page lets the user flip it. */
export type Order = "bottom-first" | "top-first";

export const flip = (o: Order): Order => (o === "bottom-first" ? "top-first" : "bottom-first");

/** Composites `src` over `dst` in place (both RGBA, straight alpha, the same length). `opacity` scales src's alpha.
 *  Porter-Duff over: ao = as + ad (1 - as); co = (cs as + cd ad (1 - as)) / ao. */
export function alphaOver(dst: Uint8ClampedArray, src: ArrayLike<number>, opacity: number = 1): void {
  const n = Math.min(dst.length, src.length) & ~3;
  for (let i = 0; i < n; i += 4) {
    const as = ((src[i + 3] ?? 0) / 255) * opacity;
    if (as <= 0) continue;
    const ad = (dst[i + 3] ?? 0) / 255;
    const ao = as + ad * (1 - as);
    const wd = (ad * (1 - as)) / ao;
    const ws = as / ao;
    dst[i] = (src[i] ?? 0) * ws + (dst[i] ?? 0) * wd;
    dst[i + 1] = (src[i + 1] ?? 0) * ws + (dst[i + 1] ?? 0) * wd;
    dst[i + 2] = (src[i + 2] ?? 0) * ws + (dst[i + 2] ?? 0) * wd;
    dst[i + 3] = ao * 255;
  }
}

export interface Item {
  raster: Raster;
  visible: boolean;
}

/** The visible layers composited onto a transparent canvas of width x height. A layer of another size is skipped (the
 *  caller decides what to do about it; `fits` says). `items` are in `order`. */
export function composite(items: readonly Item[], width: number, height: number, order: Order = "bottom-first"): Raster {
  const out = new Uint8ClampedArray(width * height * 4);
  const seq = order === "bottom-first" ? items : [...items].reverse();
  for (const it of seq) if (it.visible && fits(it.raster, width, height)) alphaOver(out, it.raster.data);
  return { width, height, data: out };
}

export const fits = (r: Raster, width: number, height: number): boolean => r.width === width && r.height === height && r.data.length === width * height * 4;
