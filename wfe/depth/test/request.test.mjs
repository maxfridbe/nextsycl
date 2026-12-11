// The depth page's request rules and colour maps, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/depth/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const C = await import(new URL("colormap.js", root));

const reset = (saves = true) => {
  state.info = { model: "depth-anything-v2-small", arch: "depth-anything-v2", depth: true, saves };
  state.form = { map: "gray", invert: false, view: "depth" };
  state.source = { url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 32, kind: "image" };
  state.result = { url: "internal_api/files/x-depth.png", before: state.source, width: 64, height: 32, range: [0.1, 9], seconds: 0.2, created: 0 };
  state.colored = null;
};

test("the request is the picture and how to get it back, nothing else", () => {
  reset();
  assert.deepEqual(Object.keys(A.body()).sort(), ["image", "model", "response_format"]);
  assert.equal(A.body().response_format, "url");
  reset(false);
  assert.equal(A.body().response_format, "b64_json");
});

test("the grey map is shown as the server made it; another map or far bright waits for its coloured copy", () => {
  reset();
  assert.equal(A.shown(), "internal_api/files/x-depth.png");
  state.form.map = "turbo";
  assert.equal(A.shown(), null, "not made yet");
  state.colored = { key: A.colorKey(), url: "data:image/png;base64,BB==" };
  assert.equal(A.shown(), "data:image/png;base64,BB==");
  state.form.invert = true;
  assert.equal(A.shown(), null, "a copy for another setting is not this one");
  state.form.map = "gray";
  assert.equal(A.plain(), false, "grey far bright is not the server's picture");
});

test("every colour map runs from its first stop to its last, and far bright reverses it", () => {
  for (const m of C.MAPS) {
    const a = C.lut(m);
    const b = C.lut(m, true);
    assert.equal(a.length, 768);
    assert.deepEqual([...a.slice(0, 3)], [...b.slice(765, 768)], `${m} reversed`);
    assert.deepEqual([...a.slice(765, 768)], [...b.slice(0, 3)], `${m} reversed`);
  }
  assert.deepEqual([...C.lut("gray").slice(0, 3)], [0, 0, 0]);
  assert.deepEqual([...C.lut("gray").slice(765, 768)], [255, 255, 255]);
  assert.deepEqual([...C.lut("gray").slice(128 * 3, 128 * 3 + 3)], [128, 128, 128]);
  assert.deepEqual([...C.lut("viridis").slice(0, 3)], [68, 1, 84]);
});

test("painting maps the red channel and keeps alpha", () => {
  const px = new Uint8ClampedArray([0, 0, 0, 255, 255, 255, 255, 200]);
  C.paint(px, C.lut("viridis"));
  assert.deepEqual([...px], [68, 1, 84, 255, 253, 231, 37, 200]);
});

test("opening a history item shows its map without a slider", () => {
  reset();
  state.form.view = "compare";
  A.openItem({ url: "internal_api/files/y-depth.png", prompt: "depth map", width: 8, height: 8, seconds: 0.1, created: 1 });
  assert.equal(state.result.before, null);
  assert.equal(state.form.view, "depth");
});

test("the gradient legend is a CSS gradient of the map", () => {
  assert.match(C.gradient("turbo"), /^linear-gradient\(90deg,rgb\(48,18,59\) 0%/);
});
