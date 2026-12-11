/** The depth map's colour maps: a grey value 0..255 (near bright) to a colour, from a few stops each (ours: a short list of colours
 *  per map, interpolated linearly). Pure, no DOM. */

export type MapName = "gray" | "turbo" | "viridis" | "inferno" | "magma";

export const MAPS: MapName[] = ["gray", "turbo", "viridis", "inferno", "magma"];

/** Each map's stops from the lowest value to the highest, as [r, g, b] */
const STOPS: Record<MapName, [number, number, number][]> = {
  gray: [[0, 0, 0], [255, 255, 255]],
  turbo: [[48, 18, 59], [70, 98, 215], [54, 170, 249], [26, 228, 182], [114, 254, 94], [199, 239, 52], [250, 186, 57], [246, 107, 25], [202, 42, 4], [122, 4, 3]],
  viridis: [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
  inferno: [[0, 0, 4], [66, 10, 104], [147, 38, 103], [221, 81, 58], [252, 165, 10], [252, 255, 164]],
  magma: [[0, 0, 4], [59, 15, 112], [140, 41, 129], [222, 73, 104], [254, 159, 109], [252, 253, 191]],
};

/** The 256 colours of a map, r g b a row of 768 bytes. `invert` runs it far-bright instead of near-bright. */
export function lut(name: MapName, invert = false): Uint8Array {
  const s = STOPS[name];
  const out = new Uint8Array(256 * 3);
  for (let v = 0; v < 256; v++) {
    const x = ((invert ? 255 - v : v) / 255) * (s.length - 1);
    const i = Math.min(s.length - 2, Math.floor(x));
    const t = x - i;
    const a = s[i] as [number, number, number];
    const b = s[i + 1] as [number, number, number];
    for (let c = 0; c < 3; c++) out[v * 3 + c] = Math.round((a[c] as number) + ((b[c] as number) - (a[c] as number)) * t);
  }
  return out;
}

/** RGBA pixels of a grey picture (the red channel is the value) mapped through a colour map, in place; alpha is left as it is */
export function paint(rgba: Uint8ClampedArray, map: Uint8Array): void {
  for (let i = 0; i < rgba.length; i += 4) {
    const v = (rgba[i] as number) * 3;
    rgba[i] = map[v] as number;
    rgba[i + 1] = map[v + 1] as number;
    rgba[i + 2] = map[v + 2] as number;
  }
}

/** A CSS gradient of a map from far to near (the legend bar) */
export function gradient(name: MapName, invert = false): string {
  const m = lut(name, invert);
  const stops = [0, 64, 128, 192, 255].map((v) => `rgb(${m[v * 3]},${m[v * 3 + 1]},${m[v * 3 + 2]}) ${Math.round((v / 255) * 100)}%`);
  return `linear-gradient(90deg,${stops.join(",")})`;
}
