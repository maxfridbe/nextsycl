// This page's request rules, run on the compiled modules: ./build.sh --test vibevoice (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/vibevoice/src/", import.meta.url);
const { body, canGo, cast, emptyForm, insertSpeaker, nextSpeaker, orphans, speakersIn, turns, speakerTags } = await import(new URL("request.js", root));

const speech = { voices: [], languages: ["chinese", "english"], instructions: false, design: false, clone: true, clone_needs_text: false, requires: null, speakers: 4 };
const info = { model: "vibevoice-1.5b", speech, options: [], defaults: { seconds: 600, max_seconds: 5400, steps: 10, cfg: 1.3, rate: 24000 } };
const lib = [{ name: "ann", kind: "clone", seconds: 5, created: 0 }, { name: "bo", kind: "clone", seconds: 5, created: 0 }];
const form = (o = {}) => ({ ...emptyForm(), text: "Speaker 1: Hi.\nSpeaker 2: Hello.", ...o });
const set = (f, i, o) => { Object.entries(o).forEach(([k, v]) => { f[k][i] = v; }); return f; };

test("the script's speakers are read as the engine reads them", () => {
  assert.equal(speakersIn("Speaker 1: a\nSpeaker 2: b\nspeaker 1: c"), 2);
  assert.equal(speakersIn("no speaker at all"), 1, "a text without any is speaker 1's");
  assert.equal(speakersIn(""), 0);
  assert.equal(speakersIn("Speaker 0: a\nSpeaker 1: b"), 2, "numbered from 0 when one is 0");
  assert.equal(speakersIn("Speaker 3 : a\nSpeaker 1: b"), 3, "spaces around the number and the colon");
  assert.equal(speakersIn("Speaker 2: only the second"), 2);
  assert.equal(speakersIn("Speaker 5: too many"), 5);
  assert.deepEqual(turns("Speaker 1: a\ncontinues\nSpeaker 2: b"), [1, 2]);
});

test("the next speaker alternates among those in use; the insert puts Speaker N: at the start of a line", () => {
  assert.equal(nextSpeaker(""), 1);
  assert.equal(nextSpeaker("Speaker 1: hi"), 2);
  assert.equal(nextSpeaker("Speaker 1: hi\nSpeaker 2: yo"), 1);
  assert.equal(nextSpeaker("Speaker 1: a\nSpeaker 2: b\nSpeaker 3: c"), 1);
  assert.equal(nextSpeaker("Speaker 1: a\nSpeaker 2: b\nSpeaker 3: c\nSpeaker 1: d"), 2);
  assert.deepEqual(insertSpeaker("", 0, 0, 1), { text: "Speaker 1: ", caret: 11 });
  assert.deepEqual(insertSpeaker("Speaker 1: hi", 13, 13, 2), { text: "Speaker 1: hi\nSpeaker 2: ", caret: 25 });
  assert.deepEqual(insertSpeaker("Speaker 1: hi\n", 14, 14, 2), { text: "Speaker 1: hi\nSpeaker 2: ", caret: 25 });
  assert.deepEqual(speakerTags(4).map((t) => t.tag), ["Speaker 1:", "Speaker 2:", "Speaker 3:", "Speaker 4:"]);
});

test("no voices: the model makes them up, nothing about voices is sent", () => {
  assert.equal(canGo(info, emptyForm()), false);
  assert.equal(canGo(info, form()), true);
  const b = body(info, form(), lib);
  assert.deepEqual(b, { model: "vibevoice-1.5b", input: "Speaker 1: Hi.\nSpeaker 2: Hello.", seconds: 600, response_format: "url" });
});

test("each speaker's voice, in order: a saved voice by name, else a recording; the cast stops at the first speaker without one", () => {
  const f = form();
  set(f, 0, { voices: "ann" });
  set(f, 1, { refs: "data:audio/wav;base64,AA==" });
  assert.deepEqual(body(info, f, lib).speakers, [{ voice: "ann" }, { ref_audio: "data:audio/wav;base64,AA==" }]);
  const gap = form();
  set(gap, 0, { voices: "ann" });
  set(gap, 2, { voices: "bo" });
  assert.deepEqual(cast(gap, lib), [{ voice: "ann" }]);
  assert.deepEqual(orphans(gap, lib), [3], "speaker 3's voice cannot be used: speaker 2 has none");
  assert.deepEqual(orphans(f, lib), []);
  // a saved voice that is gone is not a voice; the recording beside it is
  const gone = form();
  set(gone, 0, { voices: "deleted", refs: "data:x" });
  assert.deepEqual(cast(gone, lib), [{ ref_audio: "data:x" }]);
});

test("more speakers than the model takes cannot go", () => {
  assert.equal(canGo(info, form({ text: "Speaker 1: a\nSpeaker 5: b" })), false);
  assert.equal(canGo(info, form({ text: "Speaker 4: a" })), true);
});

test("steps, guidance and seed only when set and different; never a voice, instructions, language or options", () => {
  const b = body(info, form({ steps: 20, cfg: 1.8, seed: 4 }), lib);
  assert.equal(b.steps, 20);
  assert.equal(b.cfg, 1.8);
  assert.equal(b.seed, 4);
  const same = body(info, form({ steps: 10, cfg: 1.3 }), lib);
  assert.equal("steps" in same, false);
  assert.equal("cfg" in same, false);
  for (const k of ["voice", "voices", "ref_audio", "instructions", "language", "options"]) assert.equal(k in b, false, k);
});
