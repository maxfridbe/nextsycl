// The Qwen-Image 2.1 page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/qwenimage/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const C = await import(new URL("controls.js", root));

const range = (min, max, d) => ({ min, max, default: d });
const base = {
  version: 1, steps: range(20, 100, 40), cfg: range(1, 30, 1), negative: true, seed: true, n: 8, loras: true, transparent: true,
  edit: { images: 8, mask: false, strength: true, reference: true, strength_with_reference: true },
  size: { min_side: 256, max_side: 4096, multiple: 16, max_pixels: 4194304, default: "1024x1024", presets: { ratios: ["1:1"], pixels: [1048576] } },
};
const turbo = { ...base, steps: range(6, 6, 6), cfg: null, negative: false, sampler: { values: ["euler"], default: "euler" } };
const form = () => ({ prompt: " a fox ", negative: "", width: 1024, height: 1024, steps: null, n: 1, seed: null, sampler: "euler", schedule: "shift", cfg: null,
                      shift: null, rgba: false, strength: 1, reference: true, loras: {}, options: {} });
const reset = (controls) => {
  state.info = { model: "qwen-image-2.1-q8", edits: true, guidance: true, shift: true, max_pictures: 8, samplers: ["euler", "dpmpp_2m"], schedules: ["shift"],
                 defaults: { width: 1024, height: 1024, steps: 40, cfg: 1, sampler: "euler", schedule: "shift", shift: 3 }, loras: [{ id: "l1", title: "L", loaded: null }] };
  state.controls = controls;
  state.form = form();
  state.pictures = [];
};
const pic = { url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 64 };

test("text to image: the model, prompt and size; nothing the defaults already say", () => {
  reset(base);
  const b = A.body();
  assert.deepEqual(Object.keys(b).sort(), ["loras", "model", "n", "prompt", "response_format", "size"]);
  assert.equal(b.prompt, "a fox");
});

test("steps, cfg, negative prompt, sampler and transparency are sent when set", () => {
  reset(base);
  Object.assign(state.form, { steps: 30, cfg: 4, negative: " blur ", sampler: "dpmpp_2m", rgba: true, seed: 3 });
  const b = A.body();
  assert.equal(b.steps, 30); assert.equal(b.cfg, 4); assert.equal(b.negative_prompt, "blur"); assert.equal(b.sampler, "dpmpp_2m");
  assert.equal(b.background, "transparent"); assert.equal(b.seed, 3);
});

test("an edit sends its pictures and no size from the form; strength and reference only below 1", () => {
  reset(base);
  state.pictures = [pic, pic];
  let b = A.body();
  assert.equal(b.images.length, 2); assert.equal("size" in b, false); assert.equal("strength" in b, false); assert.equal("reference" in b, false);
  state.form.strength = 0.6;
  b = A.body();
  assert.equal(b.strength, 0.6); assert.equal("reference" in b, false);
  state.form.reference = false;
  assert.equal(A.body().reference, false);
  state.sizeFromPictures = false;
  assert.equal(A.body().size, "1024x1024");
  state.sizeFromPictures = true;
});

test("LoRAs go as {name, scale} for the ones ticked, and only when the card takes them", () => {
  reset(base);
  state.form.loras = { l1: 0.8 };
  assert.deepEqual(A.body().loras, [{ name: "l1", scale: 0.8 }]);
  reset({ ...base, loras: false });
  assert.equal("loras" in A.body(), false);
});

test("the turbo card: 6 steps fixed (never sent), no cfg, no negative, one sampler", () => {
  reset(turbo);
  Object.assign(state.form, { steps: 6, cfg: 5, negative: "blur" });
  const b = A.body();
  assert.equal("steps" in b, false); assert.equal("cfg" in b, false); assert.equal("negative_prompt" in b, false);
  assert.deepEqual(C.stepsRange(), { min: 6, max: 6, fixed: true });
  assert.equal(C.cfgRange(), null);
  assert.deepEqual(C.samplerNames(), ["euler"]);
});

test("a step count or guidance the loaded card does not allow is dropped when the card is known", () => {
  reset(turbo);
  state.info.defaults.steps = 6;
  Object.assign(state.form, { steps: 40, cfg: 4, negative: "x" });
  A.adoptDefaults();
  assert.equal(state.form.steps, null); assert.equal(state.form.cfg, null); assert.equal(state.form.negative, "");
  reset(base);
  Object.assign(state.form, { steps: 10, cfg: 4 });
  A.adoptDefaults();
  assert.equal(state.form.steps, null, "below the card's 20"); assert.equal(state.form.cfg, 4);
});

test("without the door's controls the engine's own info answers", () => {
  reset(null);
  assert.deepEqual(C.stepsRange(), { min: 1, max: 200, fixed: false });
  assert.equal(C.editsOn(), true); assert.equal(C.maxPictures(), 8);
  state.info.guidance = false;
  assert.equal(C.cfgRange(), null); assert.equal(C.takesNegativePrompt(), false);
});
