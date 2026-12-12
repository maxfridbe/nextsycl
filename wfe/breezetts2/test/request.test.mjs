// This page's request rules, run on the compiled modules: ./build.sh --test breezetts2 (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/breezetts2/src/", import.meta.url);
const { body, canGo, emptyForm, usableVoice } = await import(new URL("request.js", root));

const speech = { voices: [], languages: ["chinese", "english"], instructions: true, design: true, clone: true, clone_needs_text: true, clone_takes_text: true, direction: true };
const options = [{ name: "temperature", value: "0.9", help: "" }, { name: "top-k", value: "50", help: "" }, { name: "greedy", value: "0|1", help: "" }];
const info = { model: "breeze-tts-2", speech, options };
const form = (o = {}) => ({ ...emptyForm(), text: " Hello. (sigh) ", ...o });

test("design: the text alone is enough (the model's own voice); a description is sent trimmed; never a language, voice or steps", () => {
  assert.equal(canGo(info, form(), []), true);
  assert.equal(canGo(info, form({ text: " " }), []), false);
  const b = body(info, form({ instructions: " a calm old woman " }), []);
  assert.deepEqual(b, { model: "breeze-tts-2", input: "Hello. (sigh)", seconds: 60, response_format: "url", instructions: "a calm old woman" });
  assert.equal("language" in b, false);
  assert.equal("steps" in b, false);
});

test("clone: a recording needs its exact transcript; the instructions are then a direction", () => {
  const f = form({ source: "clone", refAudio: "data:audio/wav;base64,AA==" });
  assert.equal(canGo(info, f, []), false, "no transcript");
  const g = { ...f, refText: " Good morning. ", instructions: "softly" };
  assert.equal(canGo(info, g, []), true);
  const b = body(info, g, []);
  assert.equal(b.ref_audio, "data:audio/wav;base64,AA==");
  assert.equal(b.ref_text, "Good morning.");
  assert.equal(b.instructions, "softly");
  assert.equal("voice" in b, false);
});

test("clone: a saved voice goes by name and must carry its text; a design voice cannot be cloned from", () => {
  const voices = [{ name: "ann", text: "hello", kind: "clone", seconds: 5, created: 0 }, { name: "bob", kind: "clone", seconds: 5, created: 0 }, { name: "des", text: "x", kind: "design", seconds: 5, created: 0 }];
  assert.equal(usableVoice(voices[0]), true);
  assert.equal(usableVoice(voices[1]), false);
  assert.equal(usableVoice(voices[2]), false);
  assert.equal(canGo(info, form({ source: "clone", voice: "ann" }), voices), true);
  assert.equal(canGo(info, form({ source: "clone", voice: "bob" }), voices), false);
  const b = body(info, form({ source: "clone", voice: "ann", refAudio: "data:x", refText: "y" }), voices);
  assert.equal(b.voice, "ann");
  assert.equal("ref_audio" in b, false);
  assert.equal("ref_text" in b, false);
});

test("the recording is sent only when cloning", () => {
  const b = body(info, form({ refAudio: "data:x", refText: "y" }), []);
  assert.equal("ref_audio" in b, false);
  assert.equal("ref_text" in b, false);
});

test("guidance goes only with instructions (the engine ignores it otherwise)", () => {
  assert.equal("cfg" in body(info, form({ cfg: 3 }), []), false);
  assert.equal(body(info, form({ cfg: 3, instructions: "x" }), []).cfg, 3);
  assert.equal("cfg" in body(info, form({ instructions: "x" }), []), false);
});

test("the engine's options go as options, only those it has and that are set; seed when set", () => {
  const b = body(info, form({ seed: 5, options: { temperature: "0.7", greedy: "", bogus: "1" } }), []);
  assert.deepEqual(b.options, { temperature: "0.7" });
  assert.equal(b.seed, 5);
  assert.equal("options" in body(info, form(), []), false);
});
