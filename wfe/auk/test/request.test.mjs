// This page's request rules, run on the compiled modules: ./build.sh --test auk (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/auk/src/", import.meta.url);
const { body, canGo, emptyForm, sourceOf, sourcesOf } = await import(new URL("request.js", root));

const speech = { voices: [], languages: [], instructions: true, design: true, clone: true, clone_needs_text: false, clone_takes_text: true, requires: null };
const options = [{ name: "sway", value: "-1", help: "" }, { name: "speed", value: "1.0", help: "" }];
const info = { model: "auk", speech, options, defaults: { seconds: 0, max_seconds: 60, steps: 32, cfg: 2, rate: 24000 } };
const form = (o = {}) => ({ ...emptyForm(), text: " Hello. ", ...o });

test("the voice can come from a recording, a description or nowhere", () => {
  assert.deepEqual(sourcesOf(speech), ["clone", "design", "auto"]);
  assert.equal(sourceOf(speech, form()), "clone");
  assert.equal(sourceOf({ ...speech, design: false }, form({ source: "design" })), "clone", "a source the model lacks falls back to its first");
});

test("clone: a recording or a saved voice is needed; its words only set the length", () => {
  assert.equal(canGo(info, form(), []), false);
  assert.equal(canGo(info, form({ refAudio: "data:x" }), []), true);
  const b = body(info, form({ refAudio: "data:x", refText: " Hi there. " }), []);
  assert.equal(b.ref_audio, "data:x");
  assert.equal(b.ref_text, "Hi there.");
  const voices = [{ name: "ann", kind: "clone", seconds: 4, created: 0 }];
  const c = body(info, form({ voice: "ann", refAudio: "data:x" }), voices);
  assert.equal(c.voice, "ann");
  assert.equal("ref_audio" in c, false);
});

test("a recording and a description never go together (the engine refuses both)", () => {
  const b = body(info, form({ instructions: "a calm man", refAudio: "data:x" }), []);
  assert.equal("instructions" in b, false);
  const d = body(info, form({ source: "design", instructions: " a calm man ", refAudio: "data:x", refText: "x" }), []);
  assert.equal(d.instructions, "a calm man");
  assert.equal("ref_audio" in d, false);
  assert.equal("ref_text" in d, false);
  assert.equal(canGo(info, form({ source: "design" }), []), false, "a description is the voice");
  assert.equal(canGo(info, form({ source: "design", instructions: "a calm man" }), []), true);
});

test("the model's pick sends neither", () => {
  const b = body(info, form({ source: "auto", instructions: "x", refAudio: "data:x" }), []);
  assert.equal(canGo(info, form({ source: "auto" }), []), true);
  for (const k of ["instructions", "ref_audio", "voice", "language"]) assert.equal(k in b, false, k);
});

test("the length is exact and only sent when set; steps, cfg, seed too; no language", () => {
  const b = body(info, form({ source: "auto" }), []);
  for (const k of ["seconds", "steps", "cfg", "seed"]) assert.equal(k in b, false, k);
  const c = body(info, form({ source: "auto", seconds: 8.5, steps: 40, cfg: 3, seed: 2, language: "english" }), []);
  assert.deepEqual([c.seconds, c.steps, c.cfg, c.seed], [8.5, 40, 3, 2]);
  assert.equal("language" in c, false);
});

test("the engine's request options go as options, only those it has and that are set", () => {
  const b = body(info, form({ source: "auto", options: { speed: "1.2", sway: "", tiles: "0" } }), []);
  assert.deepEqual(b.options, { speed: "1.2" });
});
