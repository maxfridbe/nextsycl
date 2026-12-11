// The Z-Image-Turbo page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/zimage/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const C = await import(new URL("controls.js", root));

const controls = {
  version: 1, steps: { min: 4, max: 16, default: 8 }, cfg: null, negative: false, n: 8, loras: false, edit: null, transparent: false,
  sampler: { values: ["euler"], default: "euler" }, shift: { min: 0.1, max: 20, default: 3 },
  size: { min_side: 256, max_side: 2048, multiple: 16, max_pixels: 4194304, default: "1024x1024", presets: { ratios: ["1:1", "21:9"], pixels: [1048576] } },
};
const reset = () => {
  state.info = { model: "z-image-turbo", arch: "z-image", edits: false, guidance: false, shift: true, grid: 16, samplers: ["euler"], schedules: ["shift", "simple"], options: [],
                 defaults: { width: 1024, height: 1024, steps: 8, cfg: 1, sampler: "euler", schedule: "shift", shift: 3 } };
  state.controls = controls;
  state.form = { prompt: " a fox ", width: 1024, height: 1024, steps: null, n: 1, seed: null, sampler: "euler", schedule: "shift", shift: null, options: {} };
};

test("text to image: model, prompt, size; nothing the defaults say", () => {
  reset();
  const b = A.body();
  assert.deepEqual(Object.keys(b).sort(), ["model", "n", "prompt", "response_format", "size"]);
  assert.equal(b.prompt, "a fox");
});

test("steps, seed, shift, a non-default schedule are sent", () => {
  reset();
  Object.assign(state.form, { steps: 12, seed: 9, shift: 5, schedule: "simple" });
  const b = A.body();
  assert.equal(b.steps, 12); assert.equal(b.seed, 9); assert.equal(b.shift, 5); assert.equal(b.schedule, "simple");
});

test("no cfg, negative prompt, LoRA, picture or transparency field is ever sent", () => {
  reset();
  Object.assign(state.form, { cfg: 5, negative: "x", rgba: true, loras: { a: 1 } });
  const keys = Object.keys(A.body());
  for (const k of ["cfg", "negative_prompt", "loras", "images", "background", "strength"]) assert.equal(keys.includes(k), false, k);
});

test("the card's limits: 4 to 16 steps, sides 256 to 2048 on 16, a 4 MP cap", () => {
  reset();
  assert.deepEqual(C.stepsRange(), { min: 4, max: 16, fixed: false });
  assert.deepEqual(C.sizeRules(), { min: 256, max: 2048, grid: 16, maxPixels: 4194304 });
  assert.equal(C.overCap(2048, 2048), null);
  assert.equal(C.overCap(2048, 2064), 4194304);
  state.form.steps = 30;
  A.adoptDefaults();
  assert.equal(state.form.steps, null);
});
