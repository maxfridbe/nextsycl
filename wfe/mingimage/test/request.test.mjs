// The Ming-Image design page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/mingimage/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const L = await import(new URL("limits.js", root));
const D = await import(new URL("describe.js", root));

const reset = () => {
  state.info = { model: "ming-image-0.1-design", defaults: { width: 1024, height: 1024, steps: 12, cfg: 1, shift: 6 } };
  state.form = { prompt: " a landing page ", width: 1024, height: 1024, steps: null, n: 1, seed: null, cfg: null };
};

test("text to image sends the size and the prompt only; no sampler, schedule, shift, negative prompt, LoRAs or pictures", () => {
  reset();
  const b = A.body();
  assert.equal(b.size, "1024x1024");
  assert.deepEqual(Object.keys(b).sort(), ["model", "n", "prompt", "response_format", "size"]);
  Object.assign(state.form, { steps: 20, seed: 2, cfg: 4 });
  assert.deepEqual(Object.keys(A.body()).sort(), ["cfg", "model", "n", "prompt", "response_format", "seed", "size", "steps"]);
  state.form.cfg = 1;
  assert.equal("cfg" in A.body(), false, "the default guidance (1) is not sent");
});

test("its limits: 8 to 50 steps, guidance 1 to 10, 512 to 4096 on the 32 grid, up to 4 MP, trained at 1024 and 2048", () => {
  assert.deepEqual(L.stepsFor("ming-image-0.1-design"), [8, 50]);
  assert.deepEqual(L.CFG, [1, 10]);
  assert.equal(L.SHIFT, null);
  assert.equal(L.GRID, 32);
  assert.equal(L.MAX_PIXELS, 4194304);
  assert.deepEqual(L.CHIPS, ["1024x1024", "2048x2048"]);
  assert.equal(L.NEGATIVE, false);
});

test("the size buttons set the trained sizes", () => {
  reset();
  A.setSize("2048x2048");
  assert.equal(state.form.width, 2048);
  assert.equal(state.form.height, 2048);
  assert.equal(A.body().size, "2048x2048");
});

test("an aspect keeps the default area on the 32 grid", () => {
  reset();
  A.setAspect(16, 9);
  assert.equal(state.form.width % 32, 0);
  assert.equal(state.form.height % 32, 0);
  assert.ok(Math.abs(state.form.width / state.form.height - 16 / 9) < 0.05);
});

test("describe: the model is the target, no negative prompt, no native describer", () => {
  reset();
  assert.equal(D.targetOf(state.info), "ming-image-0.1-design");
  assert.equal(D.takesNegative(), false);
  assert.equal(L.NATIVE_DESCRIBER, false);
  state.describe.picture = { url: "data:image/png;base64,AA==", name: "a", w: 1, h: 1 };
  state.describe.form.negative = true;
  assert.equal("include_negative" in A.describeBody(), false);
});
