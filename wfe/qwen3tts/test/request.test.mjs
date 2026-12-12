// This page's request rules, run on the compiled modules: ./build.sh --test qwen3tts (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/qwen3tts/src/", import.meta.url);
const { body, canGo, cloneKind, emptyForm, modeOf } = await import(new URL("request.js", root));

const langs = ["chinese", "english", "german"];
const custom = { voices: ["vivian", "ryan"], languages: langs, instructions: true, design: false, clone: false, clone_needs_text: false, clone_takes_text: false, requires: "voice" };
const design = { voices: [], languages: langs, instructions: true, design: true, clone: false, clone_needs_text: false, clone_takes_text: false, requires: "instructions" };
const clone = { voices: [], languages: langs, instructions: false, design: false, clone: true, clone_needs_text: false, clone_takes_text: true, requires: "reference" };
const options = [{ name: "temperature", value: "0.9", help: "" }, { name: "greedy", value: "0|1", help: "" }];
const info = (speech) => ({ model: "m", speech, options });
const form = (o = {}) => ({ ...emptyForm(), text: " Hello. ", ...o });

test("the checkpoint is read from what the model requires, not its id", () => {
  assert.equal(modeOf(custom), "custom");
  assert.equal(modeOf(design), "design");
  assert.equal(modeOf(clone), "clone");
  assert.equal(modeOf(null), "unknown");
});

test("custom: a built-in voice, instructions only when written", () => {
  assert.equal(canGo(info(custom), form(), []), false, "a voice is needed");
  assert.deepEqual(body(info(custom), form({ voice: "ryan" }), []), { model: "m", input: "Hello.", seconds: 60, response_format: "url", voice: "ryan" });
  const b = body(info(custom), form({ voice: "ryan", instructions: " Whispering. ", language: "english", seed: 3 }), []);
  assert.equal(b.instructions, "Whispering.");
  assert.equal(b.language, "english");
  assert.equal(b.seed, 3);
});

test("design: the description is the voice and is required; no voice is sent", () => {
  assert.equal(canGo(info(design), form(), []), false);
  assert.equal(canGo(info(design), form({ instructions: "a calm old woman" }), []), true);
  const b = body(info(design), form({ instructions: "a calm old woman", voice: "ryan" }), []);
  assert.equal(b.instructions, "a calm old woman");
  assert.equal("voice" in b, false);
});

test("clone: a recording alone is an x-vector clone, with its words an in-context one; no instructions", () => {
  assert.equal(canGo(info(clone), form(), []), false);
  const f = form({ refAudio: "data:audio/wav;base64,AA==", instructions: "ignored" });
  assert.equal(canGo(info(clone), f, []), true);
  assert.equal(cloneKind(clone, f, []), "x-vector");
  let b = body(info(clone), f, []);
  assert.equal(b.ref_audio, "data:audio/wav;base64,AA==");
  assert.equal("ref_text" in b, false);
  assert.equal("instructions" in b, false);
  const g = { ...f, refText: " Good morning. " };
  assert.equal(cloneKind(clone, g, []), "in-context");
  b = body(info(clone), g, []);
  assert.equal(b.ref_text, "Good morning.");
});

test("clone: a saved voice is sent by name, not as a recording; its transcript makes it in-context", () => {
  const voices = [{ name: "ann", text: "hello there", kind: "clone", seconds: 5, created: 0 }, { name: "bob", kind: "clone", seconds: 5, created: 0 }];
  assert.equal(canGo(info(clone), form({ voice: "ann" }), voices), true);
  assert.equal(cloneKind(clone, form({ voice: "ann" }), voices), "in-context");
  assert.equal(cloneKind(clone, form({ voice: "bob" }), voices), "x-vector");
  const b = body(info(clone), form({ voice: "ann", refAudio: "data:x" }), voices);
  assert.equal(b.voice, "ann");
  assert.equal("ref_audio" in b, false);
});

test("the engine's options go as options, only those it has and that are set", () => {
  const b = body(info(custom), form({ voice: "ryan", options: { temperature: "0.7", greedy: "", bogus: "1" } }), []);
  assert.deepEqual(b.options, { temperature: "0.7" });
  assert.equal("options" in body(info(custom), form({ voice: "ryan" }), []), false);
});

test("no steps or guidance are ever sent (the model has no flow stage)", () => {
  for (const sp of [custom, design, clone]) {
    const b = body(info(sp), form({ voice: "ryan", instructions: "x", refAudio: "data:x" }), []);
    assert.equal("steps" in b, false);
    assert.equal("cfg" in b, false);
  }
});
