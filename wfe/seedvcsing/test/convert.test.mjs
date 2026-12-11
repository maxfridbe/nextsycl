// This page's request rules, run on the compiled modules: ./build.sh --test seedvcsing (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/seedvcsing/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));

const reset = () => {
  state.info = { model: "seed-vc-sing", converter: { max_source_seconds: 30, max_target_seconds: 30, rate: 24000 }, options: [] };
  state.form = { source: "data:audio/wav;base64,AA==", sourceName: "a.wav", target: "data:audio/wav;base64,BB==", targetName: "b.wav", voice: "", seed: null, settings: {} };
};

test("a recording as the voice: source and target, nothing else by default", () => {
  reset();
  assert.deepEqual(A.body(), { model: "seed-vc-sing", source: "data:audio/wav;base64,AA==", target: "data:audio/wav;base64,BB==", response_format: "url" });
});

test("a saved voice wins over the recording and sends no target; the seed is its own field", () => {
  reset();
  state.form.voice = "narrator";
  state.form.seed = 7;
  const b = A.body();
  assert.equal(b.voice, "narrator");
  assert.equal(b.seed, 7);
  assert.equal("target" in b, false);
});

test("Convert needs a source and a voice", () => {
  reset();
  assert.equal(A.canConvert(), true);
  state.form.target = "";
  assert.equal(A.canConvert(), false);
  state.form.voice = "x";
  assert.equal(A.canConvert(), true);
  state.form.source = "";
  assert.equal(A.canConvert(), false);
});

test("the history keeps only this model's conversions", () => {
  const m = (model) => ({ url: "u", prompt: "styletransfer", model, seconds: 1, created: 0 });
  assert.deepEqual(A.mine([m("seed-vc-sing"), m("other"), m(undefined)], "seed-vc-sing").length, 1);
  assert.equal(A.mine([m("seed-vc-sing")], undefined).length, 0);
});

test("only the settings changed from the model's defaults go as options", () => {
  reset();
  assert.equal("options" in A.body(), false);
  state.form.settings = { steps: "30", cfg_rate: " 1.2 ", pitch_shift: "-5", auto_f0_adjust: "false", bogus: "1" };
  assert.deepEqual(A.body().options, { cfg_rate: "1.2", pitch_shift: "-5", auto_f0_adjust: "false" });
  state.form.settings = { pitch_shift: "0", auto_f0_adjust: "true" };
  assert.equal("options" in A.body(), false);
});
