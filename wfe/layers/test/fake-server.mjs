// A stand-in for the image server of a model that decomposes pictures (no GPU): serves the built page the way
// glue/serve/src/image.rs does (index.html with the stylesheet inlined, /ui/..., /static/...) and the routes it calls,
// answering POST /internal_api/images/layers with made-up RGBA layers (docs/api/image-layers.md's shape, links as
// /v1/images/files/<name>.png). For looking at the page and for check.mjs's NS_WFE, never for the model.
//   node fake-server.mjs [port] [dist/wfe dir]       (default 8199, ../../../dist/wfe)
import http from "node:http";
import { readFile } from "node:fs/promises";
import { deflateSync } from "node:zlib";
import { join, extname } from "node:path";
import { fileURLToPath } from "node:url";

const port = Number(process.argv[2] ?? 8199);
const dist = process.argv[3] ?? fileURLToPath(new URL("../../../dist/wfe", import.meta.url));
const STEP_MS = Number(process.env.FAKE_STEP_MS ?? 60);

// ---- a PNG writer (RGBA, no filter) ----
const crcT = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
const crc = (b) => { let c = 0xffffffff; for (const x of b) c = crcT[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
const chunk = (t, d) => { const b = Buffer.alloc(12 + d.length); b.writeUInt32BE(d.length, 0); b.write(t, 4); d.copy(b, 8); b.writeUInt32BE(crc(b.subarray(4, 8 + d.length)), 8 + d.length); return b; };
function png(w, h, px) {
  const raw = Buffer.alloc((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) { raw[y * (w * 4 + 1)] = 0; px.copy(raw, y * (w * 4 + 1) + 1, y * w * 4, (y + 1) * w * 4); }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 6;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}

// ---- made-up layers: sky, hills, a barn, a sun, a sign (every one RGBA, the rest transparent) ----
const W = 640, H = 448;
function draw(fn) { const px = Buffer.alloc(W * H * 4); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const c = fn(x, y); if (c) px.set(c, (y * W + x) * 4); } return px; }
const layerFns = [
  (x, y) => [90 + y / 6, 150 + y / 8, 235, 255],
  (x, y) => (y > 300 + 30 * Math.sin(x / 70) ? [60, 150 - (y - 300) / 4, 70, 255] : null),
  (x, y) => (x > 220 && x < 420 && y > 190 && y < 340 ? [(y < 235 && Math.abs(x - 320) < 100 - (235 - y) * 1.6) || y >= 235 ? 180 : 0, 40, 40, 255] : null),
  (x, y) => ((x - 500) ** 2 + (y - 90) ** 2 < 2500 ? [255, 210, 60, 230 - Math.hypot(x - 500, y - 90)] : null),
  (x, y) => (x > 40 && x < 200 && y > 330 && y < 400 && ((x >> 3) + (y >> 3)) % 5 ? [250, 250, 250, 255] : null),
];
const files = new Map();
let seq = 0;
const make = (n) => {
  const tag = `fake${Date.now() % 100000}-${seq++}`;
  const names = [];
  // item 0 is the picture read back; 1..n the layers bottom first
  const all = [(x, y) => layerFns.map((f) => f(x, y)).reduce((d, s) => (s ? mix(d, s) : d), [0, 0, 0, 0]), ...Array.from({ length: n }, (_, i) => layerFns[i % layerFns.length])];
  all.forEach((f, i) => { const name = `${tag}-${i}.png`; files.set(name, png(W, H, draw(f))); names.push(name); });
  return names;
};
const mix = (d, s) => { const a = s[3] / 255, ad = d[3] / 255, ao = a + ad * (1 - a); return ao ? [0, 1, 2].map((k) => (s[k] * a + d[k] * ad * (1 - a)) / ao).concat(ao * 255) : [0, 0, 0, 0]; };

// ---- state of the one run ----
let prog = { busy: false };
let cancelled = false;
const json = (res, code, v) => { res.writeHead(code, { "content-type": "application/json" }); res.end(JSON.stringify(v)); };
const body = (req) => new Promise((ok) => { const c = []; req.on("data", (d) => c.push(d)); req.on("end", () => ok(Buffer.concat(c).toString())); });
const types = { ".js": "text/javascript; charset=utf-8", ".css": "text/css", ".woff2": "font/woff2", ".svg": "image/svg+xml" };

http.createServer(async (req, res) => {
  const u = new URL(req.url, "http://x");
  const p = u.pathname.replace(/^\/api\//, "/internal_api/"); // check.mjs asks /api/info and /api/gpu
  if (req.method === "GET" && (p === "/" || p === "/index.html")) {
    const h = (await readFile(join(dist, "layers/index.html"), "utf8")).replace("__CSS__", await readFile(join(dist, "layers/style.css"), "utf8"));
    res.writeHead(200, { "content-type": "text/html; charset=utf-8" }); return void res.end(h);
  }
  if (req.method === "GET" && (p.startsWith("/ui/") || p.startsWith("/static/"))) {
    try { const b = await readFile(join(dist, p.replace(/^\/ui\//, "").replace(/^\//, ""))); res.writeHead(200, { "content-type": types[extname(p)] ?? "application/octet-stream" }); return void res.end(b); }
    catch { return json(res, 404, { error: { message: "no such file" } }); }
  }
  if (p === "/internal_api/info") return json(res, 200, { model: "qwen-image-layered-fake", arch: "qwen-image-layered", layers: true, loading: false });
  if (p === "/internal_api/gpu") return json(res, 200, { name: "Intel(R) Arc(TM) Pro B70 Graphics", vram_used_mb: 21000, vram_total_mb: 32768, power_w: 88, temp_pkg: 61 });
  if (p === "/internal_api/progress") return json(res, 200, prog);
  if (p === "/internal_api/history") return json(res, 200, { data: [] });
  if (p === "/internal_api/cancel") { cancelled = true; return json(res, 200, { cancelled: prog.busy }); }
  const f = /^\/internal_api\/files\/([\w.-]+)$/.exec(p);
  if (f) { const b = files.get(f[1]); if (!b) return json(res, 404, { error: { message: "no picture" } }); res.writeHead(200, { "content-type": "image/png" }); return void res.end(b); }
  if (req.method === "POST" && p === "/internal_api/images/layers") {
    const b = JSON.parse((await body(req)) || "{}");
    if (!b.image) return json(res, 400, { error: { message: "image: the picture is required" } });
    const n = b.layers ?? 4, steps = b.steps ?? 50, t0 = Date.now();
    cancelled = false;
    const caption = (b.prompt ?? "").trim() || "A red barn on a green hill under a blue sky, a yellow sun and a white sign.";
    prog = { busy: true, phase: "caption", at: 0, of: steps, seconds: 0 };
    await new Promise((r) => setTimeout(r, 600));
    for (let i = 1; i <= steps && !cancelled; i++) { prog = { busy: true, phase: "layers", at: i, of: steps, seconds: (Date.now() - t0) / 1000 }; await new Promise((r) => setTimeout(r, STEP_MS)); }
    prog = { busy: false };
    if (cancelled) return json(res, 499, { error: { message: "cancelled" } });
    const names = make(n);
    return json(res, 200, { created: 0, model: "qwen-image-layered-fake", data: names.map((name, i) => ({ index: i, width: W, height: H, url: `/v1/images/files/${name}` })),
      caption, captioned: !(b.prompt ?? "").trim(), layers: n, width: W, height: H, steps, cfg: b.cfg ?? 4, resolution: b.resolution ?? 640, seed: b.seed ?? 0,
      nextsycl: { seconds: (Date.now() - t0) / 1000, wh: 0.4, steps, seed: b.seed ?? 0 } });
  }
  json(res, 404, { error: { message: `no route ${req.method} ${p}` } });
}).listen(port, "127.0.0.1", () => console.log(`fake layers server on http://127.0.0.1:${port}/`));
