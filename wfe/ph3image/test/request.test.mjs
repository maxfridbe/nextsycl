// The P-H3-Image page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/ph3image/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const L = await import(new URL("limits.js", root));
const D = await import(new URL("describe.js", root));

const reset = () => {
  state.info = {
    model: "p-h3-image-q8", edits: true, max_pictures: 8, loras: [{ id: "ph3-lora", title: "P-H3 LoRA", loaded: null }],
    defaults: { width: 2912, height: 2912, steps: 8, cfg: 1, shift: 0 },
  };
  state.form = { prompt: " a fox ", width: 2912, height: 2912, n: 1, seed: null, loras: {} };
  state.pictures = [];
  state.sizeFromPictures = true;
};

test("text to image sends no steps, strength, sampler, schedule, shift, cfg or negative prompt", () => {
  reset();
  state.form.seed = 3;
  const b = A.body();
  assert.equal(b.size, "2912x2912");
  assert.deepEqual(Object.keys(b).sort(), ["loras", "model", "n", "prompt", "response_format", "seed", "size"]);
});

test("an edit sends its pictures as references: no strength, size from the pictures", () => {
  reset();
  state.form.n = 2;
  state.pictures = [{ url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 64 }, { url: "data:image/png;base64,BB==", name: "b.png", w: 64, h: 64 }];
  const b = A.body();
  assert.deepEqual(b.images, ["data:image/png;base64,AA==", "data:image/png;base64,BB=="]);
  assert.equal("size" in b, false);
  assert.equal("strength" in b, false);
  assert.equal("reference" in b, false);
  assert.equal(b.n, 2);
});

test("LoRAs go as {name, scale}", () => {
  reset();
  state.form.loras = { "ph3-lora": 1 };
  assert.deepEqual(A.body().loras, [{ name: "ph3-lora", scale: 1 }]);
});

test("its sizes: the four trained ones and their transposes, up to 8.9 MP on the 32 grid", () => {
  assert.equal(L.GRID, 32);
  assert.equal(L.MAX_PIXELS, 8912896);
  for (const wh of L.CHIPS) {
    const [w, h] = wh.split("x").map(Number);
    assert.equal(w % 32, 0);
    assert.equal(h % 32, 0);
    assert.ok(w * h <= L.MAX_PIXELS && w * h >= 8000000);
  }
  assert.equal(L.CHIPS.length, 7);
  assert.equal("stepsFor" in L, false, "the 8 steps are not asked");
  assert.equal(L.FIXED_STEPS, 8);
});

test("describe: native describer, no negative prompt, size on the grid", () => {
  reset();
  assert.equal(D.targetOf(state.info), "p-h3-image-q8");
  assert.equal(L.NATIVE_DESCRIBER, true);
  assert.equal(D.takesNegative(), false);
  assert.deepEqual(D.sizeToApply({ width: 2912, height: 2912 }), [2912, 2912]);
  assert.equal(D.sizeToApply({ width: 2900, height: 2912 }), null);
});
