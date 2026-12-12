// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/ming3/src/", import.meta.url);
const { body, canGo, choices, emptyForm } = await import(new URL("request.js", root));

const speech = { voices: ["US_Emma", "灵小安"], languages: ["zh", "en", "ja"], instructions: true, design: true, clone: true, clone_needs_text: true, clone_takes_text: true, requires: null };
const options = [
  { name: "task", value: "tts|design|freeform|ip|basic|emotion|dialect", help: "" },
  { name: "emotion", value: "高兴|悲伤|中性", help: "" },
  { name: "speed", value: "慢速|中速|快速", help: "" },
  { name: "pitch", value: "低|中|高", help: "" },
  { name: "volume", value: "低|中|高", help: "" },
  { name: "dialect", value: "cantonese|chuanyu dialect", help: "" },
  { name: "split", value: "24", help: "" },
  { name: "trim", value: "0|1", help: "" },
];
const info = { model: "m", speech, options, defaults: { seconds: 30, max_seconds: 100, steps: 10, cfg: 2, rate: 44100, max_steps: 100, max_cfg: 20 } };
const form = (o = {}) => ({ ...emptyForm(), text: " Hello. [Sigh] ", ...o });

test("a built-in voice: task ip, the voice, nothing of the other modes", () => {
  assert.equal(canGo(info, form(), []), false);
  const b = body(info, form({ voice: "US_Emma", instructions: "x", refAudio: "data:x", emotion: "高兴" }), []);
  assert.deepEqual(b, { model: "m", input: "Hello. [Sigh]", seconds: 30, response_format: "url", voice: "US_Emma", options: { task: "ip" } });
});

test("design and delivery: the instructions are required and are the only voice-side field", () => {
  for (const [mode, task] of [["design", "design"], ["delivery", "freeform"]]) {
    assert.equal(canGo(info, form({ mode }), []), false);
    assert.equal(canGo(info, form({ mode, instructions: " calm " }), []), true);
    const b = body(info, form({ mode, instructions: " calm ", voice: "US_Emma" }), []);
    assert.equal(b.instructions, "calm");
    assert.equal("voice" in b, false);
    assert.equal("ref_audio" in b, false);
    assert.equal(b.options.task, task);
  }
});

test("clone needs the transcript: a recording alone cannot go, a saved voice needs the text it was saved with", () => {
  assert.equal(canGo(info, form({ mode: "clone", refAudio: "data:x" }), []), false);
  assert.equal(canGo(info, form({ mode: "clone", refAudio: "data:x", refText: " hi " }), []), true);
  const b = body(info, form({ mode: "clone", refAudio: "data:x", refText: " hi " }), []);
  assert.equal(b.ref_audio, "data:x");
  assert.equal(b.ref_text, "hi");
  assert.equal(b.options.task, "tts");
  const voices = [{ name: "ann", text: "said", kind: "clone", seconds: 5, created: 0 }, { name: "bob", kind: "clone", seconds: 5, created: 0 }];
  assert.equal(canGo(info, form({ mode: "clone", saved: "ann" }), voices), true);
  assert.equal(canGo(info, form({ mode: "clone", saved: "bob" }), voices), false);
  const s = body(info, form({ mode: "clone", saved: "ann", refAudio: "data:x", refText: "t" }), voices);
  assert.equal(s.voice, "ann");
  assert.equal("ref_audio" in s, false);
  assert.equal("ref_text" in s, false);
});

test("controls: each kind sends its own option(s) and task; basic needs all three; a recording is optional and needs no transcript", () => {
  const c = (o) => form({ mode: "controls", ...o });
  assert.equal(canGo(info, c({ control: "emotion" }), []), false);
  assert.equal(canGo(info, c({ control: "emotion", emotion: "高兴" }), []), true);
  assert.equal(canGo(info, c({ control: "basic", speed: "慢速", pitch: "低" }), []), false);
  const basic = body(info, c({ control: "basic", speed: "慢速", pitch: "低", volume: "高", emotion: "高兴", refAudio: "data:x" }), []);
  assert.deepEqual(basic.options, { task: "basic", speed: "慢速", pitch: "低", volume: "高" });
  assert.equal(basic.ref_audio, "data:x");
  assert.equal("ref_text" in basic, false);
  assert.deepEqual(body(info, c({ control: "emotion", emotion: "高兴" }), []).options, { task: "emotion", emotion: "高兴" });
  const d = body(info, c({ control: "dialect", dialect: "cantonese", language: "en" }), []);
  assert.deepEqual(d.options, { task: "dialect", dialect: "cantonese" });
  assert.equal("language" in d, false, "a dialect drops the language line");
});

test("language, seed, steps and guidance go only when set and different from the model's own", () => {
  const b = body(info, form({ voice: "US_Emma", language: "ja", seed: 3, steps: 20, cfg: 2 }), []);
  assert.equal(b.language, "ja");
  assert.equal(b.seed, 3);
  assert.equal(b.steps, 20);
  assert.equal("cfg" in b, false);
});

test("split and trim go as options when set; the controls' own options never come from the generic fields", () => {
  const b = body(info, form({ voice: "US_Emma", options: { split: "40", trim: "", emotion: "高兴", bogus: "1" } }), []);
  assert.deepEqual(b.options, { split: "40", task: "ip" });
});

test("a control's choices are read from the engine's option", () => {
  assert.deepEqual(choices(options, "emotion"), ["高兴", "悲伤", "中性"]);
  assert.deepEqual(choices(options, "split"), []);
  assert.deepEqual(choices(undefined, "emotion"), []);
});
