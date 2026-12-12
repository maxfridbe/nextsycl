// This page's request rules, run on the compiled modules: ./build.sh --test voxcpm2 (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/voxcpm2/src/", import.meta.url);
const { body, canGo, emptyForm, sourceOf, sourcesOf } = await import(new URL("request.js", root));

const speech = { voices: [], languages: [], instructions: true, design: true, clone: true, clone_needs_text: false, clone_takes_text: true, requires: null };
const options = [{ name: "max-ratio", value: "6", help: "" }];
const info = { model: "voxcpm2", speech, options, defaults: { seconds: 60, max_seconds: 320, steps: 10, cfg: 2, rate: 48000 } };
const form = (o = {}) => ({ ...emptyForm(), text: " Hello. ", ...o });

test("sources: a description, a recording, or the model's pick", () => {
  assert.deepEqual(sourcesOf(speech), ["design", "clone", "auto"]);
  assert.equal(sourceOf(speech, form()), "design");
});

test("design: the description is the voice and is required", () => {
  assert.equal(canGo(info, form(), []), false);
  assert.equal(canGo(info, form({ instructions: "a young woman" }), []), true);
  const b = body(info, form({ instructions: " a young woman ", refAudio: "data:x" }), []);
  assert.equal(b.instructions, "a young woman");
  assert.equal("ref_audio" in b, false);
});

test("clone: the recording (or saved voice) is needed; instructions steer its style, a transcript is never sent", () => {
  assert.equal(canGo(info, form({ source: "clone" }), []), false);
  assert.equal(canGo(info, form({ source: "clone", refAudio: "data:x" }), []), true);
  const b = body(info, form({ source: "clone", refAudio: "data:x", instructions: "cheerful" }), []);
  assert.equal(b.ref_audio, "data:x");
  assert.equal(b.instructions, "cheerful");
  assert.equal("ref_text" in b, false);
  const voices = [{ name: "ann", text: "words", kind: "clone", seconds: 4, created: 0 }];
  const c = body(info, form({ source: "clone", voice: "ann" }), voices);
  assert.equal(c.voice, "ann");
  assert.equal("ref_audio" in c, false);
});

test("the model's pick sends no voice at all", () => {
  const b = body(info, form({ source: "auto", instructions: "x", refAudio: "data:x" }), []);
  assert.equal(canGo(info, form({ source: "auto" }), []), true);
  for (const k of ["instructions", "ref_audio", "voice", "language"]) assert.equal(k in b, false, k);
});

test("length, steps, guidance and seed; the engine's request option", () => {
  const b = body(info, form({ source: "auto" }), []);
  assert.equal(b.seconds, 60);
  for (const k of ["steps", "cfg", "seed", "options"]) assert.equal(k in b, false, k);
  const c = body(info, form({ source: "auto", seconds: 20, steps: 16, cfg: 1.5, seed: 0, options: { "max-ratio": "4", int8: "1" } }), []);
  assert.deepEqual([c.seconds, c.steps, c.cfg, c.seed], [20, 16, 1.5, 0]);
  assert.deepEqual(c.options, { "max-ratio": "4" });
});
