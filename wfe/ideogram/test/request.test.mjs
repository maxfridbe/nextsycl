// The Ideogram page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/ideogram/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));

const reset = () => {
  state.info = { model: "ideogram-4.6-dev-q6k", edits: true, max_pictures: 8 };
  state.form = { prompt: " a poster ", width: 1024, height: 1024, steps: null, n: 1, seed: null, magic: true };
  state.pictures = [];
  state.used = null;
};

test("text to image sends magic_prompt as its own field, never as options", () => {
  reset();
  const b = A.body();
  assert.equal(b.magic_prompt, true);
  assert.equal(b.size, "1024x1024");
  assert.equal(b.prompt, "a poster");
  assert.equal("options" in b, false);
  state.form.magic = false;
  assert.equal(A.body().magic_prompt, false);
});

test("an edit sends the pictures and neither magic_prompt nor a size", () => {
  reset();
  state.pictures = [{ url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 64 }];
  const b = A.body();
  assert.deepEqual(b.images, ["data:image/png;base64,AA=="]);
  assert.equal("magic_prompt" in b, false);
  assert.equal("size" in b, false);
});

test("no sampler, schedule, cfg, negative or LoRA field is ever sent", () => {
  reset();
  state.form.steps = 12;
  state.form.seed = 5;
  const keys = Object.keys(A.body()).sort();
  assert.deepEqual(keys, ["magic_prompt", "model", "n", "prompt", "response_format", "seed", "size", "steps"]);
});

test("use as prompt puts the caption in the box and turns the magic prompt off", () => {
  reset();
  A.useCaption({ url: "u", prompt: "a poster", caption: '{"a":1}', seed: 1 });
  assert.equal(state.form.prompt, '{"a":1}');
  assert.equal(state.form.magic, false);
  assert.equal(state.used, "u");
  reset();
  A.useCaption({ url: "u", prompt: "a poster", caption: null, seed: 1 });
  assert.equal(state.form.prompt, " a poster ", "no caption: nothing changes");
});

test("the caption is pretty-printed; text that is not JSON stays as it is", () => {
  assert.equal(A.pretty('{"a":[1,2]}'), '{\n  "a": [\n    1,\n    2\n  ]\n}');
  assert.equal(A.pretty("not json"), "not json");
});
