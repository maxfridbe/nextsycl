// This page's request rules, run on the compiled modules: ./build.sh --test omnivoice (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/omnivoice/src/", import.meta.url);
const { ACCENTS, AGE, DIALECTS, GENDER, PITCH, attributes, body, canGo, emptyForm } = await import(new URL("request.js", root));

const speech = { voices: [], languages: ["english", "cantonese", "swahili"], instructions: true, design: true, clone: true, clone_needs_text: true, clone_takes_text: true, direction: true };
const options = [{ name: "t-shift", value: "0.1", help: "" }, { name: "denoise", value: "1|0", help: "" }, { name: "layer-penalty", value: "5.0", help: "" }, { name: "postprocess", value: "1|0", help: "" }];
const info = { model: "omnivoice", speech, options, defaults: { seconds: 15, max_seconds: 600, steps: 32, cfg: 2, max_steps: 100, max_cfg: 20, rate: 24000 } };
const form = (o = {}) => ({ ...emptyForm(), text: " Hello [laughter] ", ...o });

test("the attributes are the engine's own vocabulary, comma-separated, one a kind", () => {
  assert.equal(attributes(form()), "");
  assert.equal(attributes(form({ gender: "female", age: "elderly", pitch: "low pitch", whisper: true, accent: "british accent" })), "female, elderly, low pitch, whisper, british accent");
  assert.equal(attributes(form({ gender: "male", dialect: "四川话" })), "male, 四川话");
  assert.equal(GENDER.length + AGE.length + PITCH.length + ACCENTS.length + DIALECTS.length, 2 + 5 + 5 + 10 + 12);
});

test("design: the text alone goes (the model's own voice); attributes become instructions; language only when it is one of the model's", () => {
  assert.equal(canGo(info, form(), []), true);
  const b = body(info, form({ gender: "male", language: "swahili" }), []);
  assert.equal(b.instructions, "male");
  assert.equal(b.language, "swahili");
  assert.equal("language" in body(info, form({ language: "klingon" }), []), false);
  assert.equal("instructions" in body(info, form(), []), false);
  assert.equal(b.input, "Hello [laughter]");
});

test("clone: a recording needs its transcript; the attributes then steer it", () => {
  const f = form({ source: "clone", refAudio: "data:audio/wav;base64,AA==" });
  assert.equal(canGo(info, f, []), false);
  const g = { ...f, refText: " it says ", age: "child" };
  assert.equal(canGo(info, g, []), true);
  const b = body(info, g, []);
  assert.equal(b.ref_text, "it says");
  assert.equal(b.instructions, "child");
  assert.equal("voice" in b, false);
});

test("clone: a saved voice goes by name and must carry its text", () => {
  const voices = [{ name: "ann", text: "hello", kind: "clone", seconds: 5, created: 0 }, { name: "bob", kind: "clone", seconds: 5, created: 0 }];
  assert.equal(canGo(info, form({ source: "clone", voice: "bob" }), voices), false);
  assert.equal(canGo(info, form({ source: "clone", voice: "ann" }), voices), true);
  const b = body(info, form({ source: "clone", voice: "ann", refAudio: "data:x", refText: "y" }), voices);
  assert.equal(b.voice, "ann");
  assert.equal("ref_audio" in b, false);
});

test("steps and guidance go only when set (the model's own otherwise); options only those it has", () => {
  const plain = body(info, form(), []);
  assert.equal("steps" in plain, false);
  assert.equal("cfg" in plain, false);
  const b = body(info, form({ steps: 16, cfg: 0, seed: 4, options: { "t-shift": "0.2", denoise: "0", greedy: "1", "layer-penalty": "" } }), []);
  assert.equal(b.steps, 16);
  assert.equal(b.cfg, 0);
  assert.equal(b.seed, 4);
  assert.deepEqual(b.options, { "t-shift": "0.2", denoise: "0" });
});
