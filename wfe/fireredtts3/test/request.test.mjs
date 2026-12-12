// This page's request rules, run on the compiled modules: ./build.sh --test fireredtts3 (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/fireredtts3/src/", import.meta.url);
const { body, canGo, emptyForm, usable } = await import(new URL("request.js", root));

const speech = { voices: [], languages: ["english", "sichuanese"], instructions: false, design: false, clone: true, clone_needs_text: true, clone_takes_text: true, requires: "reference" };
const options = [{ name: "stop", value: "0.5", help: "" }, { name: "cross-fade-ms", value: "50", help: "" }, { name: "split", value: "0|1", help: "" }];
const info = { model: "fireredtts3", speech, options, defaults: { seconds: 60, max_seconds: 64, steps: 10, cfg: 2, rate: 24000 } };
const form = (o = {}) => ({ ...emptyForm(), text: " Hello. ", ...o });

test("the recording AND its transcript are required", () => {
  assert.equal(canGo(info, form(), []), false);
  assert.equal(canGo(info, form({ refAudio: "data:x" }), []), false, "no words");
  assert.equal(canGo(info, form({ refText: "hi" }), []), false, "no recording");
  assert.equal(canGo(info, form({ refAudio: "data:x", refText: "  " }), []), false);
  assert.equal(canGo(info, form({ refAudio: "data:x", refText: "hi" }), []), true);
  const b = body(info, form({ refAudio: "data:x", refText: " hi there " }), []);
  assert.equal(b.ref_audio, "data:x");
  assert.equal(b.ref_text, "hi there");
});

test("a saved voice works only with the words its sample says", () => {
  const voices = [{ name: "ann", text: "hello", kind: "clone", seconds: 4, created: 0 }, { name: "bob", kind: "clone", seconds: 4, created: 0 }];
  assert.equal(usable(voices[0]), true);
  assert.equal(usable(voices[1]), false);
  assert.equal(canGo(info, form({ voice: "ann" }), voices), true);
  assert.equal(canGo(info, form({ voice: "bob", refAudio: "data:x", refText: "hi" }), voices), false);
  const b = body(info, form({ voice: "ann", refAudio: "data:x", refText: "hi" }), voices);
  assert.equal(b.voice, "ann");
  assert.equal("ref_audio" in b, false);
  assert.equal("ref_text" in b, false);
});

test("language, length, steps, guidance, seed; no instructions", () => {
  const f = form({ refAudio: "data:x", refText: "hi", language: "sichuanese", seconds: 30, steps: 12, cfg: 1.5, seed: 4, instructions: "x" });
  const b = body(info, f, []);
  assert.deepEqual([b.language, b.seconds, b.steps, b.cfg, b.seed], ["sichuanese", 30, 12, 1.5, 4]);
  assert.equal("instructions" in b, false);
  const c = body(info, form({ refAudio: "data:x", refText: "hi" }), []);
  for (const k of ["language", "steps", "cfg", "seed", "options"]) assert.equal(k in c, false, k);
});

test("the request options stop, cross-fade-ms and split go as options", () => {
  const b = body(info, form({ refAudio: "data:x", refText: "hi", options: { stop: "0.6", split: "0", "cross-fade-ms": "", bogus: "1" } }), []);
  assert.deepEqual(b.options, { stop: "0.6", split: "0" });
});
