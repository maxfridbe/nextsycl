// The Janus-Pro page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/janus/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const L = await import(new URL("limits.js", root));
const D = await import(new URL("describe.js", root));

const reset = () => {
  state.info = { model: "janus-pro-7b-image", defaults: { width: 384, height: 384, steps: 576, cfg: 5, shift: 1 } };
  state.form = { prompt: " a fox ", n: 1, seed: null, cfg: null };
};

test("always 384x384; no steps, sampler, schedule, shift, negative prompt, LoRAs or pictures", () => {
  reset();
  const b = A.body();
  assert.equal(b.size, "384x384");
  assert.deepEqual(Object.keys(b).sort(), ["model", "n", "prompt", "response_format", "size"]);
});

test("seed and cfg are sent when set; the default cfg (5) is not", () => {
  reset();
  state.form.seed = 12;
  state.form.cfg = 7.5;
  const b = A.body();
  assert.equal(b.seed, 12);
  assert.equal(b.cfg, 7.5);
  state.form.cfg = 5;
  assert.equal("cfg" in A.body(), false);
  state.form.cfg = 0;
  assert.equal(A.body().cfg, 0, "no guidance at all is a real choice (0)");
});

test("its limits: cfg 0 to 20, at most 4 pictures, one size", () => {
  assert.deepEqual(L.CFG, [0, 20]);
  assert.equal(L.N_MAX, 4);
  assert.equal(L.MIN_SIDE, 384);
  assert.equal(L.MAX_SIDE, 384);
  assert.equal("stepsFor" in L, false);
});

test("describe: a plain-sentence prompt, no negative prompt, no size to apply (it makes one size)", () => {
  reset();
  assert.equal(D.targetOf(state.info), "janus-pro-7b-image");
  assert.equal(D.takesNegative(), false);
  state.describe.result = { prompt: "A fox.", suggested_size: { width: 384, height: 384 }, negative_prompt: null };
  state.describe.prompt = "A fox.";
  A.useDescription();
  assert.equal(state.form.prompt, "A fox.");
  assert.equal(state.describe.used, "in the form: prompt");
});
