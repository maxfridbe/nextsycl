// The MOSS-Image page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/mossimage/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const L = await import(new URL("limits.js", root));
const D = await import(new URL("describe.js", root));

const reset = () => {
  state.info = {
    model: "moss-image-sft-q4km", loras: [{ id: "moss-lora", title: "a LoRA", loaded: null }],
    defaults: { width: 1024, height: 1024, steps: 50, cfg: 3, shift: 5 },
  };
  state.form = { prompt: " a poster ", negative: "", width: 1024, height: 1024, steps: null, n: 1, seed: null, cfg: null, shift: null, loras: {} };
};

test("text to image: the size, the prompt and the LoRA list; the defaults are left to the server", () => {
  reset();
  const b = A.body();
  assert.equal(b.size, "1024x1024");
  assert.equal(b.prompt, "a poster");
  assert.deepEqual(Object.keys(b).sort(), ["loras", "model", "n", "prompt", "response_format", "size"]);
});

test("steps, cfg, shift, seed and the negative prompt are sent when set; a cfg equal to the default is not", () => {
  reset();
  Object.assign(state.form, { steps: 60, cfg: 5, shift: 6, seed: 4, negative: " blurry " });
  const b = A.body();
  assert.equal(b.steps, 60);
  assert.equal(b.cfg, 5);
  assert.equal(b.shift, 6);
  assert.equal(b.seed, 4);
  assert.equal(b.negative_prompt, "blurry");
  state.form.cfg = 3;
  assert.equal("cfg" in A.body(), false);
});

test("no sampler, schedule, picture, strength or option field is ever sent", () => {
  reset();
  Object.assign(state.form, { steps: 20, cfg: 4, shift: 1, seed: 1, negative: "x" });
  for (const k of ["sampler", "schedule", "images", "strength", "options", "background", "reference"]) assert.equal(k in A.body(), false, k);
});

test("LoRAs go as {name, scale}", () => {
  reset();
  state.form.loras = { "moss-lora": 0.7 };
  assert.deepEqual(A.body().loras, [{ name: "moss-lora", scale: 0.7 }]);
});

test("its limits: steps 20 to 100, cfg 1 to 30, shift 0.1 to 20, sizes on the 16 grid up to 4 MP", () => {
  assert.deepEqual(L.stepsFor("moss-image-sft-q8"), [20, 100]);
  assert.deepEqual(L.CFG, [1, 30]);
  assert.deepEqual(L.SHIFT, [0.1, 20]);
  assert.equal(L.GRID, 16);
  assert.equal(L.MAX_PIXELS, 4220160);
  assert.equal(L.NEGATIVE, true);
});

test("describe: moss-image is the target, a negative prompt is offered, the size must be on the 16 grid", () => {
  reset();
  assert.equal(D.targetOf(state.info), "moss-image-sft-q4km");
  assert.equal(D.takesNegative(), true);
  assert.equal(L.NATIVE_DESCRIBER, false);
  assert.deepEqual(D.sizeToApply({ width: 1024, height: 1024 }), [1024, 1024]);
  assert.equal(D.sizeToApply({ width: 1000, height: 1024 }), null);
  state.describe.picture = { url: "data:image/png;base64,AA==", name: "a", w: 1, h: 1 };
  state.describe.form.negative = true;
  assert.equal(A.describeBody().include_negative, true);
});
