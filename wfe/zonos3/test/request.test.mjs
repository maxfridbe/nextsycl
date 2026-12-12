// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/zonos3/src/", import.meta.url);
const { body, canEdit, canGo, choices, editBody, emptyForm, setControl, toggleStart, wrapSteer } = await import(new URL("request.js", root));

const speech = { voices: ["savannah", "rupert", "none"], languages: ["en", "fr"], instructions: false, design: false, clone: true, clone_needs_text: false, clone_takes_text: false, requires: null };
const options = [
  { name: "speaker-mode", value: "reference|embedding", help: "" },
  { name: "controls", value: "ID=DOSE,...", help: "" },
  { name: "temperature", value: "0.75", help: "" },
  { name: "normalize", value: "on|off", help: "" },
  { name: "laci", value: "on|off", help: "" },
];
const info = { model: "m", edits: true, speech, options, defaults: { seconds: 60, max_seconds: 600, steps: 0, cfg: 1, rate: 44100, max_cfg: 20 } };
const form = (o = {}) => ({ ...emptyForm(), text: " One.[pause 1] Two. ", ...o });

test("a preset: the voice by name (none chosen: the engine's own), no instructions, no ref_text, no steps", () => {
  assert.equal(canGo(info, form(), []), true);
  assert.deepEqual(body(info, form(), []), { model: "m", input: "One.[pause 1] Two.", seconds: 60, response_format: "url" });
  const b = body(info, form({ voice: "rupert", language: "fr", seed: 4 }), []);
  assert.equal(b.voice, "rupert");
  assert.equal(b.language, "fr");
  assert.equal(b.seed, 4);
  for (const k of ["steps", "instructions", "ref_text", "ref_audio"]) assert.equal(k in b, false, k);
});

test("a clone: a recording needs no transcript; a saved voice goes by name; a preset is not sent along", () => {
  assert.equal(canGo(info, form({ source: "clone" }), []), false);
  assert.equal(canGo(info, form({ source: "clone", refAudio: "data:x" }), []), true);
  const b = body(info, form({ source: "clone", refAudio: "data:x", voice: "rupert" }), []);
  assert.equal(b.ref_audio, "data:x");
  assert.equal("voice" in b, false);
  assert.equal("ref_text" in b, false);
  const voices = [{ name: "ann", kind: "clone", seconds: 5, created: 0 }];
  assert.equal(canGo(info, form({ source: "clone", saved: "ann" }), voices), true);
  const s = body(info, form({ source: "clone", saved: "ann", refAudio: "data:x" }), voices);
  assert.equal(s.voice, "ann");
  assert.equal("ref_audio" in s, false);
});

test("speaker guidance goes only when it differs from the model's own", () => {
  assert.equal("cfg" in body(info, form({ cfg: 1 }), []), false);
  assert.equal(body(info, form({ cfg: 1.5 }), []).cfg, 1.5);
});

test("options: only those the engine has and that are set", () => {
  const b = body(info, form({ options: { temperature: "0.6", laci: "", "top-k": "10", controls: "delivery.tempo=2" } }), []);
  assert.deepEqual(b.options, { temperature: "0.6", controls: "delivery.tempo=2" });
});

test("editing: the recording and both texts are needed, only the model that edits offers it, only temperature and normalize go", () => {
  const e = (o = {}) => form({ mode: "edit", editAudio: "data:x", original: " a b ", target: " a c ", ...o });
  assert.equal(canGo(info, e(), []), true);
  assert.equal(canGo(info, e({ target: "" }), []), false);
  assert.equal(canGo(info, e({ editAudio: "" }), []), false);
  assert.equal(canGo({ ...info, edits: false }, e(), []), false);
  assert.equal(canEdit({ ...info, edits: false }), false);
  const b = editBody(info, e({ seed: 2, language: "en", options: { temperature: "0.5", laci: "on", controls: "x=1" } }));
  assert.deepEqual(b, { model: "m", audio: "data:x", original_text: "a b", target_text: "a c", response_format: "url", language: "en", seed: 2, options: { temperature: "0.5" } });
});

test("[steer] wraps the selection, or makes an empty pair with the caret between", () => {
  assert.deepEqual(wrapSteer("Keep it quiet now", 8, 13, "delivery.whisper", 3), { text: "Keep it [steer delivery.whisper=3]quiet[/steer] now", caret: 8 + "[steer delivery.whisper=3]quiet[/steer]".length });
  const r = wrapSteer("ab", 1, 1, "emotions.happy", 2.5);
  assert.equal(r.text, "a[steer emotions.happy=2.5][/steer]b");
  assert.equal(r.text.slice(r.caret, r.caret + 8), "[/steer]");
});

test("[start] goes first, once, and comes off again", () => {
  assert.equal(toggleStart("Hello."), "[start]Hello.");
  assert.equal(toggleStart("[start]Hello."), "Hello.");
  assert.equal(toggleStart(" [start] Hello."), "Hello.");
});

test("controls: a dose is set or replaced, 0 takes it out", () => {
  assert.equal(setControl("", "delivery.tempo", 2), "delivery.tempo=2");
  assert.equal(setControl("delivery.tempo=2, mood.valence=3", "delivery.tempo", -1), "mood.valence=3, delivery.tempo=-1");
  assert.equal(setControl("delivery.tempo=2, mood.valence=3", "mood.valence", 0), "delivery.tempo=2");
});

test("an option's choices come from the engine", () => {
  assert.deepEqual(choices(options, "normalize"), ["on", "off"]);
  assert.deepEqual(choices(options, "temperature"), []);
});
