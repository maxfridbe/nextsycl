// The MiniMax-H3-Image page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/minimaxh3/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const L = await import(new URL("limits.js", root));
const D = await import(new URL("describe.js", root));

const reset = () => {
  state.info = {
    model: "minimax-h3-image", edits: true, max_pictures: 8,
    options: [{ name: "start-sigma", value: "", help: "" }, { name: "min-area", value: "4194304", help: "" }],
    loras: [{ id: "pdmd", title: "pDMD 2-step", loaded: null }],
    defaults: { width: 2048, height: 2048, steps: 6, cfg: 1, shift: 3 },
  };
  state.form = { prompt: " a fox ", width: 2048, height: 2048, steps: null, n: 1, seed: null, shift: null, strength: 1, reference: true, loras: {}, options: {} };
  state.pictures = [];
  state.sizeFromPictures = true;
};

test("text to image: its size, no guidance, sampler, schedule or negative prompt", () => {
  reset();
  const b = A.body();
  assert.equal(b.size, "2048x2048");
  assert.equal(b.prompt, "a fox");
  assert.deepEqual(Object.keys(b).sort(), ["loras", "model", "n", "prompt", "response_format", "size"]);
  state.form.steps = 4;
  state.form.seed = 9;
  state.form.shift = 12;
  const k = Object.keys(A.body()).sort();
  assert.deepEqual(k, ["loras", "model", "n", "prompt", "response_format", "seed", "shift", "size", "steps"]);
});

test("an edit sends the pictures and, below strength 1, the strength; its size follows the pictures", () => {
  reset();
  state.pictures = [{ url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 64 }, { url: "data:image/png;base64,BB==", name: "b.png", w: 64, h: 64 }];
  let b = A.body();
  assert.deepEqual(b.images, ["data:image/png;base64,AA==", "data:image/png;base64,BB=="]);
  assert.equal("size" in b, false);
  assert.equal("strength" in b, false, "strength 1 is not sent");
  state.form.strength = 0.5;
  b = A.body();
  assert.equal(b.strength, 0.5);
  assert.equal("reference" in b, false, "the pictures condition by default");
  state.form.reference = false;
  assert.equal(A.body().reference, false, "a plain img2img from picture 1");
  state.sizeFromPictures = false;
  assert.equal(A.body().size, "2048x2048");
});

test("strength and reference are never sent without a picture", () => {
  reset();
  state.form.strength = 0.5;
  state.form.reference = false;
  const b = A.body();
  assert.equal("strength" in b, false);
  assert.equal("reference" in b, false);
});

test("start-sigma goes only with a picture; min-area always; empty options are not sent", () => {
  reset();
  state.form.options = { "start-sigma": "0.5", "min-area": "1048576", other: "x" };
  assert.deepEqual(A.body().options, { "min-area": "1048576" });
  state.pictures = [{ url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 64 }];
  assert.deepEqual(A.body().options, { "start-sigma": "0.5", "min-area": "1048576" });
  state.form.options = { "start-sigma": " " };
  assert.equal("options" in A.body(), false);
});

test("LoRAs go as {name, scale}", () => {
  reset();
  state.form.loras = { pdmd: 0.8 };
  assert.deepEqual(A.body().loras, [{ name: "pdmd", scale: 0.8 }]);
});

test("the steps are the card's: 4 to 12, the pDMD card 2 to 4", () => {
  assert.deepEqual(L.stepsFor("minimax-h3-image"), [4, 12]);
  assert.deepEqual(L.stepsFor("minimax-h3-image-int8"), [4, 12]);
  assert.deepEqual(L.stepsFor("minimax-h3-image-pdmd2"), [2, 4]);
});

test("describe: the model is the target, no negative prompt, the size only on its 32 grid", () => {
  reset();
  assert.equal(D.targetOf(state.info), "minimax-h3-image");
  assert.equal(D.takesNegative(), false);
  assert.deepEqual(D.sizeToApply({ width: 2048, height: 2048 }), [2048, 2048]);
  assert.equal(D.sizeToApply({ width: 1000, height: 1000 }), null);
  assert.equal(D.sizeToApply({ width: 6000, height: 2048 }), null);
  const b = (A.describeBody());
  assert.equal(b.target, "minimax-h3-image");
});
