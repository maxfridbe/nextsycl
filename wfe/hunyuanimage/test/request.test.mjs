// The HunyuanImage 2.1 page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/hunyuanimage/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const C = await import(new URL("controls.js", root));

const size = { min_side: 1024, max_side: 3072, multiple: 32, max_pixels: 4194304, default: "2048x2048", presets: { ratios: ["1:1", "16:9"], pixels: [1048576, 4194304] } };
const base = {
  version: 1, steps: { min: 30, max: 100, default: 50 }, cfg: { min: 1, max: 10, default: 3.5 }, negative: true, n: 8, loras: false, edit: null, transparent: false, size,
  sampler: { values: ["euler", "dpmpp_2m", "uni_pc"], default: "euler" }, options: [{ name: "guidance", type: "text", default: "apg" }],
};
const distilled = { ...base, steps: { min: 8, max: 16, default: 8 }, cfg: { min: 2.5, max: 4, default: 3.25 }, negative: false, options: undefined };
const engineOptions = [{ name: "guidance", value: "apg|cfg", help: "h" }];
const reset = (controls, d) => {
  state.info = { model: "hunyuanimage-2.1-q8", arch: "hunyuanimage-2.1", edits: false, guidance: true, shift: true, grid: 32, samplers: ["euler", "dpmpp_2m", "uni_pc", "heun"],
                 schedules: ["shift"], options: engineOptions, defaults: { width: 2048, height: 2048, steps: 50, cfg: 3.5, sampler: "euler", schedule: "shift", shift: 5, ...d } };
  state.controls = controls;
  state.form = { prompt: " a sign: \"OPEN\" ", negative: "", width: 2048, height: 2048, steps: null, n: 1, seed: null, sampler: "euler", schedule: "shift", cfg: null, shift: null, options: {} };
};

test("base card: negative prompt, cfg, steps and the guidance option are sent; nothing else", () => {
  reset(base);
  Object.assign(state.form, { negative: " blur ", cfg: 5, steps: 40, sampler: "uni_pc", options: { guidance: "cfg", int8: "1" } });
  const b = A.body();
  assert.equal(b.negative_prompt, "blur"); assert.equal(b.cfg, 5); assert.equal(b.steps, 40); assert.equal(b.sampler, "uni_pc");
  assert.deepEqual(b.options, { guidance: "cfg" }, "an option the engine does not list per request is dropped");
  for (const k of ["loras", "images", "background", "strength"]) assert.equal(k in b, false, k);
  assert.equal(b.size, "2048x2048");
});

test("the card's limits: sampler list, sides 1024 to 3072 on 32, a 4 MP cap, steps 30 to 100", () => {
  reset(base);
  assert.deepEqual(C.samplerNames(), ["euler", "dpmpp_2m", "uni_pc"]);
  assert.deepEqual(C.sizeRules(), { min: 1024, max: 3072, grid: 32, maxPixels: 4194304 });
  assert.equal(C.overCap(3072, 3072) !== null, true);
  assert.deepEqual(C.stepsRange(), { min: 30, max: 100, fixed: false });
  state.form.steps = 8;
  A.adoptDefaults();
  assert.equal(state.form.steps, null);
});

test("distilled card: no negative prompt (dropped), cfg 2.5 to 4 as its embedded scale, steps 8 to 16, no guidance option", () => {
  reset(distilled, { steps: 8, cfg: 3.25 });
  Object.assign(state.form, { negative: "blur", cfg: 3.8, steps: 12 });
  const b = A.body();
  assert.equal("negative_prompt" in b, false); assert.equal(b.cfg, 3.8); assert.equal(b.steps, 12);
  assert.deepEqual(C.cfgRange(), { min: 2.5, max: 4 });
  assert.deepEqual(C.optionsShown(), [], "the card lists none");
  state.form.cfg = 9;
  A.adoptDefaults();
  assert.equal(state.form.cfg, null);
  assert.equal(state.form.negative, "");
});

test("without the door's controls the engine's own info answers, its options all shown", () => {
  reset(null);
  assert.deepEqual(C.optionsShown(), engineOptions);
  assert.equal(C.takesNegativePrompt(), true);
});
