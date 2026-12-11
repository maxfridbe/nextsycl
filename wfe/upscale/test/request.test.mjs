// The upscale page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/upscale/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));

const waifu = { model: "waifu2x", arch: "waifu2x", saves: true, clips: false, options: [], upscale: [
  { variant: "models-cunet", about: "illustration", scales: [1, 2, 4, 8, 16, 32], noise: [-1, 0, 1, 2, 3] },
  { variant: "models-upconv_7_photo", about: "photographs", scales: [2, 4, 8, 16, 32], noise: [-1, 0, 1, 2, 3] },
] };
const esrgan = { model: "real-esrgan", arch: "realesrgan", saves: true, clips: false, options: [], upscale: [
  { variant: "realesrgan-x4plus", about: "photographs", scales: [4], noise: [] },
  { variant: "realesr-animevideov3", about: "video frames", scales: [2, 3, 4], noise: [] },
] };
const flash = { model: "flashvsr", arch: "flashvsr", saves: true, clips: true, upscale: [{ variant: "flashvsr-v1.1", about: "real footage", scales: [2, 3, 4], noise: [] }],
  options: [{ name: "sparse_ratio", value: "R", help: "top-k" }, { name: "local_range", value: "N", help: "window" }, { name: "color_fix", value: "0|1", help: "adain" }] };
const svr = { model: "seedvr2", arch: "seedvr2", saves: true, clips: true, options: [], upscale: [
  { variant: "seedvr2-3b", about: "3B", scales: [1, 2, 3, 4], noise: [] }, { variant: "seedvr2-7b", about: "7B", scales: [1, 2, 3, 4], noise: [] }] };

const pic = { url: "data:image/png;base64,AA==", name: "a.png", w: 100, h: 50, kind: "image" };
const clip = { url: "data:video/mp4;base64,AA==", name: "a.mp4", w: 640, h: 360, kind: "video" };
const reset = (info, source = pic) => {
  state.info = info;
  state.form = { mode: "image", variant: "", scale: null, noise: null, tile: null, seed: null, crf: 16, options: {} };
  state.source = source;
  A.adoptDefaults();
};

test("waifu2x opens on its first variant at 2x with denoise 0 and sends exactly those", () => {
  reset(waifu);
  assert.equal(state.form.variant, "models-cunet");
  const b = A.body();
  assert.deepEqual(Object.keys(b).sort(), ["image", "model", "noise", "response_format", "scale", "variant"]);
  assert.equal(b.scale, 2);
  assert.equal(b.noise, 0);
  assert.equal(b.response_format, "url");
});

test("a tile and a denoise of -1 are sent as chosen; the tile is clamped to the server's range", () => {
  reset(waifu);
  state.form.noise = -1;
  state.form.tile = 10;
  const b = A.body();
  assert.equal(b.noise, -1);
  assert.equal(b.tile, 32);
});

test("Real-ESRGAN x4plus has the one scale, 4x, and no denoise field", () => {
  reset(esrgan);
  assert.equal(state.form.scale, 4);
  const b = A.body();
  assert.equal("noise" in b, false);
  A.setVariant("realesr-animevideov3");
  assert.equal(state.form.scale, 2, "2x where the variant offers it");
  state.form.scale = 3;
  assert.equal(A.body().scale, 3);
  A.setVariant("realesrgan-x4plus");
  assert.equal(state.form.scale, 4, "a scale the variant lacks is dropped");
});

test("FlashVSR takes a clip: video, crf, its seed and its own options; no tile, no denoise", () => {
  reset(flash, clip);
  assert.equal(state.form.mode, "clip");
  state.form.seed = 7;
  state.form.options = { sparse_ratio: "2.0", local_range: " ", color_fix: "0" };
  state.form.tile = 256;
  const b = A.body();
  assert.equal(b.video, clip.url);
  assert.equal("image" in b, false);
  assert.equal(b.crf, 16);
  assert.equal(b.seed, 7);
  assert.deepEqual(b.options, { sparse_ratio: "2.0", color_fix: "0" });
  assert.equal("tile" in b, false);
  assert.equal("noise" in b, false);
});

test("FlashVSR still takes a picture; then the request is an image one", () => {
  reset(flash);
  state.form.mode = "image";
  const b = A.body();
  assert.equal(b.image, pic.url);
  assert.equal("crf" in b, false);
  assert.equal("tile" in b, false);
});

test("SeedVR2 offers its 3B and 7B, 1x to 4x, and neither tile nor seed", () => {
  reset(svr);
  state.form.seed = 5;
  state.form.tile = 128;
  A.adoptDefaults();
  assert.equal(state.form.seed, null);
  assert.equal(state.form.tile, null);
  A.setVariant("seedvr2-7b");
  const b = A.body();
  assert.equal(b.variant, "seedvr2-7b");
  assert.equal(b.scale, 2);
  assert.deepEqual(Object.keys(b).sort(), ["image", "model", "response_format", "scale", "variant"]);
});

test("a server that keeps no files is asked for base64", () => {
  reset({ ...waifu, saves: false });
  assert.equal(A.body().response_format, "b64_json");
});

test("the output size is the source times the scale", () => {
  reset(waifu);
  state.form.scale = 4;
  assert.deepEqual(A.outputSize(), [400, 200]);
  state.source = null;
  assert.equal(A.outputSize(), null);
});

test("history items are told apart: a clip by its kind or its extension", () => {
  assert.equal(A.isClip({ url: "x/y.png", kind: "upscale-video" }), true);
  assert.equal(A.isClip({ url: "x/y.mp4" }), true);
  assert.equal(A.isClip({ url: "x/y.png", kind: "upscale" }), false);
});
