// The Jeveration page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/jeveration/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const L = await import(new URL("limits.js", root));
const D = await import(new URL("describe.js", root));

const reset = () => {
  state.info = { model: "jeveration", defaults: { width: 512, height: 512, steps: 1, cfg: 1, shift: 1 } };
  state.form = { prompt: " a fox ", n: 2, seed: null };
};

test("always 512x512; a prompt, a count and a seed - nothing else", () => {
  reset();
  assert.deepEqual(Object.keys(A.body()).sort(), ["model", "n", "prompt", "response_format", "size"]);
  assert.equal(A.body().size, "512x512");
  assert.equal(A.body().n, 2);
  state.form.seed = 0;
  assert.equal(A.body().seed, 0, "seed 0 is a seed");
  assert.deepEqual(Object.keys(A.body()).sort(), ["model", "n", "prompt", "response_format", "seed", "size"]);
});

test("its limits: up to 8 pictures, one size, one step", () => {
  assert.equal(L.N_MAX, 8);
  assert.equal(L.MIN_SIDE, 512);
  assert.equal(L.MAX_SIDE, 512);
  assert.equal(L.CFG, null);
  assert.equal(L.SHIFT, null);
  assert.equal(L.NEGATIVE, false);
  assert.equal(L.FIXED_STEPS, 1);
});

test("describe: the model is the target, no negative prompt", () => {
  reset();
  assert.equal(D.targetOf(state.info), "jeveration");
  assert.equal(D.takesNegative(), false);
  assert.deepEqual(D.sizeToApply({ width: 512, height: 512 }), [512, 512]);
  assert.equal(D.sizeToApply({ width: 1024, height: 1024 }), null);
});
