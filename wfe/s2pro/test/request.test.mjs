// This page's request rules, run on the compiled modules: ./build.sh --test s2pro (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/s2pro/src/", import.meta.url);
const { body, canGo, emptyForm, usableVoice } = await import(new URL("request.js", root));

const speech = { voices: [], languages: ["english"], instructions: true, design: false, clone: true, clone_needs_text: true, clone_takes_text: true, direction: true };
const options = [{ name: "temperature", value: "0.7", help: "" }, { name: "top-p", value: "0.7", help: "" }, { name: "top-k", value: "30", help: "" }, { name: "greedy", value: "0|1", help: "" }];
const info = { model: "s2-pro", speech, options };
const form = (o = {}) => ({ ...emptyForm(), text: " Listen. [whisper] Now. ", ...o });

test("the model's own voice: the text alone; tags and speaker turns are sent as written; no cfg, steps or voice", () => {
  assert.equal(canGo(info, form(), []), true);
  assert.equal(canGo(info, form({ text: "" }), []), false);
  const b = body(info, form({ text: "<|speaker:0|>Hi. [laughing]", cfg: 3, steps: 9 }), []);
  assert.deepEqual(b, { model: "s2-pro", input: "<|speaker:0|>Hi. [laughing]", seconds: 60, response_format: "url" });
});

test("a direction is the instructions, in either voice", () => {
  assert.equal(body(info, form({ instructions: " warmly " }), []).instructions, "warmly");
  assert.equal(body(info, form({ source: "clone", refAudio: "data:x", refText: "t", instructions: "warmly" }), []).instructions, "warmly");
});

test("clone: a recording needs its transcript; a saved voice goes by name and must carry its text", () => {
  const f = form({ source: "clone", refAudio: "data:audio/wav;base64,AA==" });
  assert.equal(canGo(info, f, []), false);
  const g = { ...f, refText: " said this " };
  assert.equal(canGo(info, g, []), true);
  const b = body(info, g, []);
  assert.equal(b.ref_audio, "data:audio/wav;base64,AA==");
  assert.equal(b.ref_text, "said this");
  const voices = [{ name: "ann", text: "hello", kind: "clone", seconds: 5, created: 0 }, { name: "bob", kind: "clone", seconds: 5, created: 0 }];
  assert.equal(usableVoice(voices[1]), false);
  assert.equal(canGo(info, form({ source: "clone", voice: "bob" }), voices), false);
  const c = body(info, form({ source: "clone", voice: "ann", refAudio: "data:x", refText: "y" }), voices);
  assert.equal(c.voice, "ann");
  assert.equal("ref_audio" in c, false);
});

test("the sampling options go as options, only those it has and that are set", () => {
  const b = body(info, form({ seed: 2, options: { "top-p": "0.9", greedy: "", steps: "5" } }), []);
  assert.deepEqual(b.options, { "top-p": "0.9" });
  assert.equal(b.seed, 2);
});

test("Drama 3 keeps speaker tags, model selection and its own options", () => {
  const model = "drama-3";
  const text = "<|speaker:0|>Ready? <|speaker:1|>[laughs] Yes!";
  const b = body({model, speech, options: [options[3]]}, form({text, seconds: 12}), []);
  assert.deepEqual(b, {model, input: text, seconds: 12, response_format: "url"});
});
