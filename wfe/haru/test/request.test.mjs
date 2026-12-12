// Haru-4B's session rules, run on the compiled modules: ./build.sh --test haru (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/", import.meta.url);
const { canStart, emptyForm, lockstep, session, sessionOptions, voiceOf } = await import(new URL("haru/src/request.js", root));
const { sessionUpdate } = await import(new URL("kit/realtime.js", root));

const options = [
  { name: "guidance", value: "1.5", help: "" }, { name: "top-k", value: "25", help: "" }, { name: "eop-bias", value: "0", help: "" },
  { name: "speak-first", value: "0|1", help: "" }, { name: "dry", value: "1|0", help: "" }, { name: "stereo", value: "0|1", help: "offline" },
];
const info = { model: "haru-4b", realtime: { input_rate: 24000, output_rate: 24000, frame_ms: 133, voices: [], clone: true, languages: ["en", "ja"], tools: false }, options };
const voices = [{ name: "ann", kind: "clone", seconds: 9, created: 0 }, { name: "bob", kind: "clone", seconds: 9, created: 0 }];

test("it runs in lockstep, and the offline-only option is not a session's", () => {
  assert.equal(lockstep(info), true);
  assert.deepEqual(sessionOptions(info).map((o) => o.name), ["guidance", "top-k", "eop-bias", "speak-first", "dry"]);
});

test("a voice is required: a saved one, the first when none is chosen", () => {
  assert.equal(canStart(info, emptyForm(), []), false, "without a voice it stays silent");
  assert.equal(canStart(info, emptyForm(), voices), true);
  assert.equal(voiceOf(emptyForm(), voices), "ann");
  assert.equal(voiceOf({ ...emptyForm(), voice: "bob" }, voices), "bob");
  assert.equal(voiceOf({ ...emptyForm(), voice: "gone" }, voices), "ann", "a voice that was deleted falls back");
  assert.equal(canStart({ model: "x" }, emptyForm(), voices), false, "a model that does not converse");
});

test("the session: the voice, the language, and only the card's filled fields", () => {
  const f = { ...emptyForm(), language: "ja", card: { persona: " A pirate. ", name: "Kai", gender: "", backchannel: "high" } };
  const s = sessionUpdate(session(info, f, voices, 48000));
  assert.equal(s.voice, "ann");
  assert.deepEqual(s.nextsycl.card, { persona: "A pirate.", name: "Kai", backchannel: "high" });
  assert.equal(s.nextsycl.language, "ja");
  assert.equal(s.nextsycl.input_sample_rate, 48000);
});

test("nothing chosen is nothing sent: the model's own card, temperature, seed and options", () => {
  const s = sessionUpdate(session(info, emptyForm(), voices, 24000));
  for (const k of ["card", "seed", "options"]) assert.equal(k in s.nextsycl, false, k);
  for (const k of ["temperature", "instructions", "max_response_output_tokens"]) assert.equal(k in s, false, k);
});

test("temperature (clamped to 0-2), seed and the options set", () => {
  const f = { ...emptyForm(), temperature: 3, seed: 7, options: { "speak-first": "1", "top-k": "", dry: "0", stereo: "1", bogus: "1" } };
  const s = sessionUpdate(session(info, f, voices, 24000));
  assert.equal(s.temperature, 2);
  assert.equal(s.nextsycl.seed, 7);
  assert.deepEqual(s.nextsycl.options, { "speak-first": "1", dry: "0" }, "only the session's own options, those set");
});

test("it takes no instructions, tools or turn pause", () => {
  const s = sessionUpdate(session(info, { ...emptyForm(), card: { persona: "x" } }, voices, 24000));
  for (const k of ["instructions", "tools", "max_response_output_tokens"]) assert.equal(k in s, false, k);
  assert.equal("silence_duration_ms" in s.turn_detection, false);
});
