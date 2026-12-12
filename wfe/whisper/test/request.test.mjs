// Whisper's request and transcript files, run on the compiled modules: ./build.sh --test whisper (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/whisper/src/", import.meta.url);
const { body, canGo, emptyForm } = await import(new URL("request.js", root));
const { asFile, clock, srt, stamp, unsure, vtt } = await import(new URL("format.js", root));

const rec = { languages: ["en", "de"], words: true, translate: true };
const options = [{ name: "condition", value: "0|1", help: "" }, { name: "no-speech", value: "0.6", help: "" }, { name: "fallback", value: "0|1", help: "" }];
const info = (r = rec) => ({ model: "whisper-large-v3-turbo", recogniser: r, options });
const form = (o = {}) => ({ ...emptyForm(), audio: "data:audio/wav;base64,AA==", ...o });

test("a recording and a recogniser are needed", () => {
  assert.equal(canGo(info(), form()), true);
  assert.equal(canGo(info(), emptyForm()), false);
  assert.equal(canGo({ model: "x" }, form()), false, "a model that does not transcribe");
});

test("the default request: the recording and its word times, nothing else", () => {
  assert.deepEqual(body(info(), form()), { audio: "data:audio/wav;base64,AA==", words: true });
});

test("language, task, prompt and the spoken stretches are sent only when set", () => {
  const b = body(info(), form({ language: " de ", translate: true, prompt: " Zürich ", gap: 0.5 }));
  assert.equal(b.language, "de");
  assert.equal(b.translate, true);
  assert.equal(b.prompt, "Zürich");
  assert.equal(b.gap_s, 0.5);
  const auto = body(info(), form({ translate: false, gap: 0 }));
  for (const k of ["language", "translate", "prompt", "gap_s"]) assert.equal(k in auto, false, k);
});

test("what the recogniser cannot do is never sent", () => {
  const b = body(info({ languages: ["en"], words: false, translate: false }), form({ translate: true, words: true }));
  assert.equal(b.words, false);
  assert.equal("translate" in b, false);
});

test("the engine's options go as options: only those it has and that are set", () => {
  assert.deepEqual(body(info(), form({ options: { condition: "1", "no-speech": "", bogus: "1" } })).options, { condition: "1" });
  assert.equal("options" in body(info(), form()), false);
});

test("it makes no sound: no seed, voice, steps or format are sent", () => {
  const b = body(info(), form({ language: "en", prompt: "x", gap: 1, options: { fallback: "0" } }));
  for (const k of ["seed", "voice", "steps", "cfg", "seconds", "response_format", "instructions"]) assert.equal(k in b, false, k);
});

test("times on the page and in subtitle files", () => {
  assert.equal(clock(62.5), "1:02.5");
  assert.equal(clock(3723.4), "1:02:03.4");
  assert.equal(stamp(62.5, ","), "00:01:02,500");
  assert.equal(stamp(3723.004, "."), "01:02:03.004");
});

const segs = [{ start: 0, end: 2.5, text: " Hello there." }, { start: 2.5, end: 5, text: " General Kenobi." }];

test("srt and vtt", () => {
  assert.equal(srt(segs), "1\n00:00:00,000 --> 00:00:02,500\nHello there.\n\n2\n00:00:02,500 --> 00:00:05,000\nGeneral Kenobi.\n");
  assert.ok(vtt(segs).startsWith("WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nHello there.\n"));
});

test("the file forms", () => {
  const t = { text: " Hello there. General Kenobi. ", segments: segs, words: [], language: "en", duration: 5 };
  assert.equal(asFile(t, "txt").text, "Hello there. General Kenobi.\n");
  assert.equal(asFile(t, "srt").name, "transcript.srt");
  assert.deepEqual(JSON.parse(asFile(t, "json").text).segments.length, 2);
});

test("unsure words", () => {
  const w = [{ start: 0, end: 1, text: "a", probability: 0.9 }, { start: 1, end: 2, text: "b", probability: 0.3 }, { start: 2, end: 3, text: "c" }];
  assert.deepEqual(unsure(w, 0.5).map((x) => x.text), ["b"]);
});
