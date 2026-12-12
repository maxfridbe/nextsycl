// This page's request rules, run on the compiled modules: ./build.sh --test voxtraltts (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/voxtraltts/src/", import.meta.url);
const { body, canGo, emptyForm, enrolledFor, grouped, languageOf } = await import(new URL("request.js", root));
const { jobOf, modelOf, saying } = await import(new URL("enroll.js", root));

const voices = ["casual_female", "neutral_female", "fr_female", "fr_male", "ar_male", "hi_male"];
const languages = ["english", "french", "arabic", "hindi"];
const speech = { voices, languages, instructions: false, design: false, clone: false, clone_needs_text: false, enrolled: true, requires: null };
const info = { model: "voxtral-4b-tts", arch: "voxtral-tts", speech, options: [{ name: "steps", value: "7", help: "" }, { name: "enrolled", value: "FILE.npy", help: "" }],
               defaults: { seconds: 60, max_seconds: 160, steps: 7, cfg: 1.2, rate: 24000 } };
const form = (o = {}) => ({ ...emptyForm(), text: " Bonjour. ", ...o });

test("a text is all it needs: the default voice speaks", () => {
  assert.equal(canGo(info, emptyForm(), []), false);
  assert.equal(canGo(info, form(), []), true);
  assert.deepEqual(body(info, form()), { model: "voxtral-4b-tts", input: "Bonjour.", seconds: 60, response_format: "url" });
});

test("the language is sent only when no voice is named (it only picks the preset)", () => {
  assert.equal(body(info, form({ language: "french" })).language, "french");
  const b = body(info, form({ language: "french", voice: "fr_male" }));
  assert.equal(b.voice, "fr_male");
  assert.equal("language" in b, false);
});

test("steps and guidance only when they differ from the model's own; no recording, instructions or options are ever sent", () => {
  assert.equal("steps" in body(info, form({ steps: 7, cfg: 1.2 })), false);
  assert.equal("cfg" in body(info, form({ steps: 7, cfg: 1.2 })), false);
  const b = body(info, form({ steps: 4, cfg: 1.5, seed: 9, voice: "fr_female" }));
  assert.equal(b.steps, 4);
  assert.equal(b.cfg, 1.5);
  assert.equal(b.seed, 9);
  for (const k of ["options", "ref_audio", "ref_text", "instructions"]) assert.equal(k in b, false, k);
});

test("a saved voice speaks only once it is enrolled for this architecture", () => {
  const ann = { name: "ann", kind: "clone", seconds: 5, created: 0 };
  const done = { ...ann, name: "bo", enrolled: ["voxtral-tts"] };
  const other = { ...ann, name: "cy", enrolled: ["libra-tts"] };
  assert.equal(enrolledFor(done, "voxtral-tts"), true);
  assert.equal(enrolledFor(other, "voxtral-tts"), false);
  assert.equal(canGo(info, form({ voice: "ann" }), [ann, done]), false);
  assert.equal(canGo(info, form({ voice: "bo" }), [ann, done]), true);
  assert.equal(canGo(info, form({ voice: "fr_male" }), [ann, done]), true, "a preset needs no enrolment");
  assert.equal(body(info, form({ voice: "bo" })).voice, "bo");
});

test("the presets are grouped by language from their keys, English first", () => {
  assert.equal(languageOf("casual_female"), "english");
  assert.equal(languageOf("fr_male"), "french");
  assert.equal(languageOf("hi_male"), "hindi");
  assert.deepEqual(grouped(voices, languages).map(([l, v]) => [l, v.length]), [["english", 2], ["french", 2], ["arabic", 1], ["hindi", 1]]);
});

test("the door's enrolment jobs: the open one first, its words, the model of this architecture", () => {
  const state = { models: [{ id: "libra", arch: "libra-tts" }, { id: "vxt", arch: "voxtral-tts" }], jobs: [
    { id: "1", label: "a", voice: "ann", state: "failed" },
    { id: "2", label: "b", voice: "ann", state: "running", progress: { at: 500, of: 2000 } },
    { id: "3", label: "c", voice: "bo", state: "queued", waiting_for: "a card" }] };
  assert.equal(jobOf(state, "ann").id, "2");
  assert.equal(saying(jobOf(state, "ann")), "fitting 25%");
  assert.equal(saying(jobOf(state, "bo")), "a card");
  assert.equal(jobOf(state, "none"), undefined);
  assert.equal(modelOf(state, "voxtral-tts").id, "vxt");
  assert.equal(modelOf(null, "voxtral-tts"), undefined);
});
