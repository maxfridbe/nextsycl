// The layers page's pure logic, run on the compiled modules: ./build.sh --test (node --test; no DOM, no canvas).
import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const kit = new URL("../../build/layers/src/layerkit/", import.meta.url);
const { alphaOver, composite, flip, fits } = await import(new URL("composite.js", kit));
const { crc32, zipStore, dosTime } = await import(new URL("zip.js", kit));
const { Trail } = await import(new URL("trail.js", kit));

const px = (r, g, b, a) => new Uint8ClampedArray([r, g, b, a]);
const raster = (w, h, ...p) => ({ width: w, height: h, data: new Uint8ClampedArray(p.flat()) });

test("alphaOver: opaque source replaces, transparent source leaves, half over opaque mixes", () => {
  const d = px(10, 20, 30, 255);
  alphaOver(d, px(200, 100, 0, 0));
  assert.deepEqual([...d], [10, 20, 30, 255]);
  alphaOver(d, px(200, 100, 0, 255));
  assert.deepEqual([...d], [200, 100, 0, 255]);
  const m = px(0, 0, 0, 255);
  alphaOver(m, px(255, 255, 255, 128));
  assert.deepEqual([...m], [128, 128, 128, 255]);
});

test("alphaOver: over a transparent pixel keeps the source colour (straight alpha) and its alpha", () => {
  const d = px(0, 0, 0, 0);
  alphaOver(d, px(255, 0, 0, 64));
  assert.deepEqual([...d], [255, 0, 0, 64]);
});

test("alphaOver: two half-transparent layers: alpha 1-(1-a)^2, colour weighted", () => {
  const d = px(0, 0, 255, 128);
  alphaOver(d, px(255, 0, 0, 128));
  const a = 128 / 255;
  const ao = a + a * (1 - a);
  assert.equal(d[3], Math.round(ao * 255));
  const ws = a / ao;
  assert.equal(d[0], Math.round(255 * ws));
  assert.equal(d[2], Math.round(255 * (1 - ws)));
});

test("alphaOver: opacity scales the source's alpha", () => {
  const d = px(0, 0, 0, 255);
  alphaOver(d, px(255, 255, 255, 255), 0.5);
  assert.equal(d[0], 128);
});

test("composite: order and visibility", () => {
  const red = raster(1, 1, [255, 0, 0, 255]);
  const blue = raster(1, 1, [0, 0, 255, 255]);
  const items = [{ raster: red, visible: true }, { raster: blue, visible: true }];
  // bottom first: the last one is on top
  assert.deepEqual([...composite(items, 1, 1, "bottom-first").data], [0, 0, 255, 255]);
  assert.deepEqual([...composite(items, 1, 1, "top-first").data], [255, 0, 0, 255]);
  items[1].visible = false;
  assert.deepEqual([...composite(items, 1, 1, "bottom-first").data], [255, 0, 0, 255]);
  items[0].visible = false;
  assert.deepEqual([...composite(items, 1, 1).data], [0, 0, 0, 0]);
  assert.equal(flip("bottom-first"), "top-first");
  assert.equal(flip("top-first"), "bottom-first");
});

test("composite: a layer of another size is skipped, the input is not changed", () => {
  const a = raster(2, 1, [1, 2, 3, 255], [4, 5, 6, 255]);
  const before = [...a.data];
  const small = raster(1, 1, [9, 9, 9, 255]);
  assert.equal(fits(small, 2, 1), false);
  const out = composite([{ raster: a, visible: true }, { raster: small, visible: true }], 2, 1);
  assert.deepEqual([...out.data], before);
  assert.deepEqual([...a.data], before);
});

test("crc32 of the check string is the standard value", () => {
  assert.equal(crc32(new TextEncoder().encode("123456789")), 0xcbf43926);
  assert.equal(crc32(new Uint8Array(0)), 0);
});

test("dosTime packs the date and time words", () => {
  const t = dosTime(new Date(2026, 11, 11, 13, 45, 30));
  assert.equal(t.date, ((2026 - 1980) << 9) | (12 << 5) | 11);
  assert.equal(t.time, (13 << 11) | (45 << 5) | 15);
});

test("zipStore: a zip the system's unzip reads back byte for byte", (t) => {
  const files = [
    { name: "layer-01.png", data: Uint8Array.from({ length: 5000 }, (_, i) => (i * 7) & 255) },
    { name: "caption.txt", data: new TextEncoder().encode("a red barn - ü\n") },
    { name: "empty.bin", data: new Uint8Array(0) },
  ];
  const z = zipStore(files);
  // the structure: local headers, then the directory, then the end record with the count
  const v = new DataView(z.buffer, z.byteOffset, z.byteLength);
  assert.equal(v.getUint32(0, true), 0x04034b50);
  assert.equal(v.getUint32(z.length - 22, true), 0x06054b50);
  assert.equal(v.getUint16(z.length - 22 + 10, true), 3);
  const dir = v.getUint32(z.length - 22 + 16, true);
  assert.equal(v.getUint32(dir, true), 0x02014b50);
  let unzip = true;
  try { execFileSync("unzip", ["-v"], { stdio: "ignore" }); } catch { unzip = false; }
  if (!unzip) { t.diagnostic("no unzip on this box: structure checked only"); return; }
  const d = mkdtempSync(join(tmpdir(), "nszip-"));
  try {
    writeFileSync(join(d, "a.zip"), z);
    execFileSync("unzip", ["-tqq", join(d, "a.zip")]);
    for (const f of files) {
      const got = execFileSync("unzip", ["-p", join(d, "a.zip"), f.name]);
      assert.deepEqual(new Uint8Array(got), f.data, f.name);
    }
  } finally { rmSync(d, { recursive: true, force: true }); }
});

test("Trail: push, go back, push drops what was ahead, reset starts over", () => {
  const t = new Trail("root");
  assert.equal(t.current, "root");
  t.push("child");
  t.push("grand");
  assert.deepEqual([...t.all], ["root", "child", "grand"]);
  assert.equal(t.index, 2);
  assert.equal(t.goTo(0), true);
  assert.equal(t.current, "root");
  assert.equal(t.goTo(2), true); // forward again: the levels left of are kept
  assert.equal(t.back(), true);
  assert.equal(t.current, "child");
  t.push("other"); // a child of "child": "grand" is dropped
  assert.deepEqual([...t.all], ["root", "child", "other"]);
  assert.equal(t.goTo(7), false);
  assert.equal(t.goTo(-1), false);
  assert.equal(t.index, 2);
  t.replace("other2");
  assert.equal(t.current, "other2");
  t.reset("fresh");
  assert.deepEqual([...t.all], ["fresh"]);
  assert.equal(new Trail().current, undefined);
  assert.equal(new Trail().back(), false);
});

const { writePsd, coverage } = await import(new URL("psd.js", kit));

test("psd: coverage is the box of the pixels with alpha, all zero when none", () => {
  assert.deepEqual(coverage(raster(3, 2, [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [9, 9, 9, 1], [0, 0, 0, 0])), [1, 1, 2, 2]);
  assert.deepEqual(coverage(raster(1, 1, [5, 5, 5, 0])), [0, 0, 0, 0]);
});

test("psd: header, negative layer count (merged alpha), each layer in place, merged planes at the end", () => {
  const W = 4, H = 3;
  const bg = { width: W, height: H, data: new Uint8ClampedArray(W * H * 4).fill(255) };
  const dot = { width: W, height: H, data: new Uint8ClampedArray(W * H * 4) };
  dot.data.set([1, 2, 3, 200], (1 * W + 2) * 4);
  const f = writePsd(W, H, [{ name: "bg", raster: bg, visible: true }, { name: "dot", raster: dot, visible: false }], bg);
  const v = new DataView(f.buffer, f.byteOffset, f.byteLength);
  assert.equal(String.fromCharCode(...f.slice(0, 4)), "8BPS");
  assert.deepEqual([v.getUint16(4), v.getUint16(12), v.getUint32(14), v.getUint32(18), v.getUint16(22), v.getUint16(24)], [1, 4, H, W, 8, 3]);
  const lm = 26 + 4 + 4; // after color mode data and image resources (both empty)
  const info = lm + 4 + 4;
  assert.equal(v.getUint32(lm), v.getUint32(lm + 4) + 8);
  assert.equal(v.getUint32(lm + 4) % 2, 0);
  assert.equal(v.getInt16(info), -2);
  // second record: the dot's box (top, left, bottom, right) and hidden flag
  let at = info + 2;
  const skipRecord = () => { at += 16; const n = v.getUint16(at); at += 2 + n * 6 + 12; at += 4 + v.getUint32(at); };
  skipRecord();
  assert.deepEqual([v.getInt32(at), v.getInt32(at + 4), v.getInt32(at + 8), v.getInt32(at + 12)], [1, 2, 2, 3]);
  assert.equal(f[at + 18 + 4 * 6 + 10], 2, "hidden");
  // the merged picture: raw, planar R G B A, the file's last W*H*4 bytes
  assert.equal(v.getUint16(f.length - W * H * 4 - 2), 0);
  assert.ok(f.slice(f.length - W * H * 4).every((b) => b === 255));
  assert.throws(() => writePsd(W, H, [{ name: "x", raster: { width: 2, height: 2, data: new Uint8ClampedArray(16) }, visible: true }], bg));
});
