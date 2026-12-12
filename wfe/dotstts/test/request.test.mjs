// This page's request rules, run on the compiled modules: ./build.sh --test dotstts (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/dotstts/src/", import.meta.url);
const { body, canGo, cfgEditable, cloneKind, emptyForm, stepsEditable } = await import(new URL("request.js", root));

const speech = { voices: [], languages: ["english", "chinese"], instructions: false, design: false, clone: true, clone_needs_text: false, clone_takes_text: true, requires: "reference" };
const options = [{ name: "eos", value: "0.8", help: "" }, { name: "speaker-scale", value: "1.5", help: "" }];
const card = (steps, cfg) => ({ model: "m", speech, options, defaults: { seconds: 60, max_seconds: 80, steps, cfg, rate: 48000 } });
const soar = card(10, 1.2), meanflow = card(4, 0), one = card(1, 0), two = card(2, 0);
const form = (o = {}) => ({ ...emptyForm(), text: " Hello. ", refAudio: "data:x", ...o });

test("a recording is required; its words are optional and make a continuation", () => {
  assert.equal(canGo(soar, form({ refAudio: "" }), []), false);
  assert.equal(canGo(soar, form(), []), true);
  assert.equal(cloneKind(form(), []), "speaker-vector");
  assert.equal(cloneKind(form({ refText: "hi" }), []), "continuation");
  const voices = [{ name: "ann", text: "hello", kind: "clone", seconds: 4, created: 0 }, { name: "bob", kind: "clone", seconds: 4, created: 0 }];
  assert.equal(cloneKind(form({ voice: "ann" }), voices), "continuation");
  assert.equal(cloneKind(form({ voice: "bob" }), voices), "speaker-vector");
  const b = body(soar, form({ refText: " hi there ", language: "english" }), []);
  assert.equal(b.ref_audio, "data:x");
  assert.equal(b.ref_text, "hi there");
  assert.equal(b.language, "english");
  const c = body(soar, form({ voice: "ann" }), voices);
  assert.equal(c.voice, "ann");
  assert.equal("ref_audio" in c, false);
});

test("each checkpoint shows its own flow settings: SOAR steps + guidance, MeanFlow steps, the fixed ones none", () => {
  assert.deepEqual([stepsEditable(soar), cfgEditable(soar)], [true, true]);
  assert.deepEqual([stepsEditable(meanflow), cfgEditable(meanflow)], [true, false]);
  assert.deepEqual([stepsEditable(one), cfgEditable(one)], [false, false]);
  assert.deepEqual([stepsEditable(two), cfgEditable(two)], [false, false]);
});

test("steps and guidance are sent only where the checkpoint has them to set", () => {
  const f = form({ steps: 8, cfg: 2 });
  let b = body(soar, f, []);
  assert.deepEqual([b.steps, b.cfg], [8, 2]);
  b = body(meanflow, f, []);
  assert.deepEqual([b.steps, "cfg" in b], [8, false]);
  for (const c of [one, two]) {
    b = body(c, f, []);
    assert.equal("steps" in b, false);
    assert.equal("cfg" in b, false);
  }
});

test("no instructions, no voice presets; the request options eos and speaker-scale go as options", () => {
  const b = body(soar, form({ instructions: "x", options: { eos: "0.9", "speaker-scale": "", solver: "scm" } }), []);
  assert.equal("instructions" in b, false);
  assert.equal("voice" in b, false);
  assert.deepEqual(b.options, { eos: "0.9" });
  assert.equal(b.seconds, 60);
});
