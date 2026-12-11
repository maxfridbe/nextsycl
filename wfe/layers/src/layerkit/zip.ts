/** A store-only ZIP writer (no compression, no zip64, UTF-8 names): enough to hand several PNGs over as one file. PNGs are
 *  compressed already, so storing loses nothing. Pure: bytes in, bytes out. */

export interface ZipEntry {
  name: string;
  data: Uint8Array;
  /** the file's time (default: now) */
  date?: Date;
}

const TABLE = ((): Uint32Array => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

/** CRC-32 (IEEE 802.3, the zip's) */
export function crc32(data: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i++) c = (TABLE[(c ^ (data[i] ?? 0)) & 0xff] ?? 0) ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** MS-DOS date and time words (2 s resolution, 1980 ..2107) */
export function dosTime(d: Date): { time: number; date: number } {
  const y = Math.min(2107, Math.max(1980, d.getFullYear()));
  return {
    time: (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1),
    date: ((y - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate(),
  };
}

export function zipStore(entries: readonly ZipEntry[]): Uint8Array {
  if (entries.length > 0xffff) throw new Error("a zip holds at most 65535 files here");
  const enc = new TextEncoder();
  const names = entries.map((e) => enc.encode(e.name));
  let size = 22;
  entries.forEach((e, i) => {
    size += 30 + (names[i]?.length ?? 0) + e.data.length + 46 + (names[i]?.length ?? 0);
    if (e.data.length > 0xffffffff) throw new Error(`${e.name}: too large for a plain zip`);
  });
  if (size > 0xffffffff) throw new Error("the zip would pass 4 GiB");
  const out = new Uint8Array(size);
  const v = new DataView(out.buffer);
  let p = 0;
  const offsets: number[] = [];
  const crcs: number[] = [];
  const stamp = dosTime(new Date());
  entries.forEach((e, i) => {
    const name = names[i] ?? new Uint8Array(0);
    const t = e.date ? dosTime(e.date) : stamp;
    const crc = crc32(e.data);
    crcs.push(crc);
    offsets.push(p);
    v.setUint32(p, 0x04034b50, true);
    v.setUint16(p + 4, 20, true); // version needed
    v.setUint16(p + 6, 0x0800, true); // flags: UTF-8 names
    v.setUint16(p + 8, 0, true); // method: stored
    v.setUint16(p + 10, t.time, true);
    v.setUint16(p + 12, t.date, true);
    v.setUint32(p + 14, crc, true);
    v.setUint32(p + 18, e.data.length, true);
    v.setUint32(p + 22, e.data.length, true);
    v.setUint16(p + 26, name.length, true);
    v.setUint16(p + 28, 0, true);
    out.set(name, p + 30);
    out.set(e.data, p + 30 + name.length);
    p += 30 + name.length + e.data.length;
  });
  const dir = p;
  entries.forEach((e, i) => {
    const name = names[i] ?? new Uint8Array(0);
    const t = e.date ? dosTime(e.date) : stamp;
    v.setUint32(p, 0x02014b50, true);
    v.setUint16(p + 4, 20, true); // made by
    v.setUint16(p + 6, 20, true); // needed
    v.setUint16(p + 8, 0x0800, true);
    v.setUint16(p + 10, 0, true);
    v.setUint16(p + 12, t.time, true);
    v.setUint16(p + 14, t.date, true);
    v.setUint32(p + 16, crcs[i] ?? 0, true);
    v.setUint32(p + 20, e.data.length, true);
    v.setUint32(p + 24, e.data.length, true);
    v.setUint16(p + 28, name.length, true);
    // extra, comment, disk, internal attrs, external attrs: zero
    v.setUint32(p + 42, offsets[i] ?? 0, true);
    out.set(name, p + 46);
    p += 46 + name.length;
  });
  v.setUint32(p, 0x06054b50, true);
  v.setUint16(p + 8, entries.length, true);
  v.setUint16(p + 10, entries.length, true);
  v.setUint32(p + 12, p - dir, true);
  v.setUint32(p + 16, dir, true);
  return out;
}
