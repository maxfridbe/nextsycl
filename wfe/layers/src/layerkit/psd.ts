/** A Photoshop document writer (PSD version 1, 8-bit RGB, uncompressed), our own from Adobe's published file format
 *  description: every layer a pixel layer in its place (cropped to what it covers, with its offset), its name and
 *  visibility kept, and the merged picture (the visible layers composited) for readers that do not read layers. Pure
 *  (no DOM): Rasters in, bytes out. Knows nothing of any model. */
import type { Raster } from "./composite.js";

export interface PsdLayer {
  name: string;
  raster: Raster;
  visible: boolean;
}

/** The area a layer covers (alpha > 0): [top, left, bottom, right), all zero when it covers nothing */
export function coverage(r: Raster): [number, number, number, number] {
  let top = r.height, left = r.width, bottom = 0, right = 0;
  for (let y = 0; y < r.height; y++) {
    const row = y * r.width * 4;
    for (let x = 0; x < r.width; x++) {
      if ((r.data[row + x * 4 + 3] ?? 0) === 0) continue;
      if (y < top) top = y;
      if (y >= bottom) bottom = y + 1;
      if (x < left) left = x;
      if (x >= right) right = x + 1;
    }
  }
  return bottom === 0 ? [0, 0, 0, 0] : [top, left, bottom, right];
}

/** A layer's name as a Pascal string padded to a multiple of 4 (with its length byte); Latin-1, at most 255 bytes */
function pascal(name: string): Uint8Array {
  const b = Array.from(name.slice(0, 255), (c) => { const k = c.charCodeAt(0); return k < 32 || k > 255 ? 63 : k; });
  const out = new Uint8Array(Math.ceil((b.length + 1) / 4) * 4);
  out[0] = b.length;
  out.set(b, 1);
  return out;
}

/** The layer's name as UTF-16 ('luni' additional layer information), for names beyond Latin-1 */
function luni(name: string): Uint8Array {
  const n = name.length;
  const out = new Uint8Array(12 + 4 + n * 2 + ((n * 2) % 4 === 0 ? 0 : 2));
  const v = new DataView(out.buffer);
  out.set([56, 66, 73, 77, 108, 117, 110, 105], 0); // "8BIM" "luni"
  v.setUint32(8, out.length - 12);
  v.setUint32(12, n);
  for (let i = 0; i < n; i++) v.setUint16(16 + i * 2, name.charCodeAt(i));
  return out;
}

/** One channel of `r` inside `rect` (c: 0 R, 1 G, 2 B, 3 A), row by row */
function plane(r: Raster, c: number, [top, left, bottom, right]: readonly number[]): Uint8Array {
  const w = right! - left!, h = bottom! - top!;
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const src = ((top! + y) * r.width + left!) * 4 + c;
    for (let x = 0; x < w; x++) out[y * w + x] = r.data[src + x * 4] ?? 0;
  }
  return out;
}

class Out {
  parts: Uint8Array[] = [];
  size = 0;
  bytes(b: Uint8Array): void { this.parts.push(b); this.size += b.length; }
  num(n: number, len: 1 | 2 | 4, signed = false): void {
    const b = new Uint8Array(len), v = new DataView(b.buffer);
    if (len === 1) v.setUint8(0, n);
    else if (len === 2) signed ? v.setInt16(0, n) : v.setUint16(0, n);
    else signed ? v.setInt32(0, n) : v.setUint32(0, n);
    this.bytes(b);
  }
  ascii(s: string): void { this.bytes(Uint8Array.from(s, (c) => c.charCodeAt(0))); }
  join(): Uint8Array {
    const out = new Uint8Array(this.size);
    let at = 0;
    for (const p of this.parts) { out.set(p, at); at += p.length; }
    return out;
  }
}

/** The document: `layers` bottom first, every raster width x height (one of another size is refused), `merged` the
 *  picture shown by readers that do not read layers (the caller composites the visible layers) */
export function writePsd(width: number, height: number, layers: readonly PsdLayer[], merged: Raster): Uint8Array {
  if (width < 1 || height < 1 || width > 30000 || height > 30000) throw new Error(`a PSD is 1 to 30000 pixels a side, not ${width}x${height}`);
  for (const l of [...layers.map((x) => x.raster), merged]) {
    if (l.width !== width || l.height !== height || l.data.length !== width * height * 4) throw new Error(`a layer of ${l.width}x${l.height} in a ${width}x${height} document`);
  }
  if (layers.length > 32767) throw new Error("too many layers");

  // layer records, then each layer's channels (alpha first, as Photoshop writes them)
  const records = new Out(), channels = new Out();
  for (const l of layers) {
    const rect = coverage(l.raster);
    const [top, left, bottom, right] = rect;
    const n = (bottom - top) * (right - left);
    records.num(top, 4, true); records.num(left, 4, true); records.num(bottom, 4, true); records.num(right, 4, true);
    records.num(4, 2);
    for (const id of [-1, 0, 1, 2]) {
      records.num(id, 2, true);
      records.num(2 + n, 4);
      channels.num(0, 2); // raw
      if (n) channels.bytes(plane(l.raster, id < 0 ? 3 : id, rect));
    }
    records.ascii("8BIMnorm");
    records.num(255, 1); // opacity
    records.num(0, 1); // clipping: base
    records.num(l.visible ? 0 : 2, 1); // flags: bit 1 = hidden
    records.num(0, 1); // filler
    const name = pascal(l.name), uni = luni(l.name);
    records.num(4 + 4 + name.length + uni.length, 4); // extra data
    records.num(0, 4); // no layer mask
    records.num(0, 4); // no blending ranges
    records.bytes(name);
    records.bytes(uni);
  }
  const info = new Out();
  // a negative count: the merged picture's first alpha channel is its transparency
  info.num(-layers.length, 2, true);
  info.bytes(records.join());
  info.bytes(channels.join());
  if (info.size % 2) info.num(0, 1);

  const f = new Out();
  f.ascii("8BPS"); f.num(1, 2); f.bytes(new Uint8Array(6));
  f.num(4, 2); f.num(height, 4); f.num(width, 4); f.num(8, 2); f.num(3, 2); // RGB + alpha, 8 bits
  f.num(0, 4); // color mode data
  f.num(0, 4); // image resources
  f.num(4 + info.size + 4, 4); // layer and mask information
  f.num(info.size, 4);
  f.bytes(info.join());
  f.num(0, 4); // global layer mask
  f.num(0, 2); // merged picture, raw, planar
  const all: [number, number, number, number] = [0, 0, height, width];
  for (const c of [0, 1, 2, 3]) f.bytes(plane(merged, c, all));
  return f.join();
}
