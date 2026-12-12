// The voice isolator's request rules, run on the compiled modules: ./build.sh --test voiceisolator (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/voiceisolator/src/", import.meta.url);
const { body, canGo, emptyForm, streaming } = await import(new URL("request.js", root));

const live = { lookahead_ms: [0, 20, 40], default_lookahead_ms: 20, chunk_seconds: null, overlap_seconds: null };
const offline = { lookahead_ms: [], default_lookahead_ms: null, chunk_seconds: 8, overlap_seconds: 2 };
const options = [{ name: "chunks", value: "N", help: "" }, { name: "precision", value: "fp32|bf16x2|bf16", help: "" }, { name: "threads", value: "N", help: "" }];
const info = (isolator) => ({ model: "m", isolator, options });
const form = (o = {}) => ({ ...emptyForm(), audio: "data:audio/wav;base64,AA==", ...o });

test("the checkpoint is read from what the model says, not its id", () => {
  assert.equal(streaming(live), true);
  assert.equal(streaming(offline), false);
  assert.equal(streaming(null), false);
});

test("a recording and an isolator are needed", () => {
  assert.equal(canGo(info(live), form()), true);
  assert.equal(canGo(info(live), emptyForm()), false);
  assert.equal(canGo({ model: "x" }, form()), false, "a model that does not isolate");
});

test("the default request is the recording alone", () => {
  assert.deepEqual(body(info(live), form()), { audio: "data:audio/wav;base64,AA==" });
  assert.deepEqual(body(info(offline), form()), { audio: "data:audio/wav;base64,AA==" });
});

test("a streaming model takes a look-ahead it has trained, and never chunks", () => {
  assert.equal(body(info(live), form({ lookahead: 40 })).lookahead_ms, 40);
  assert.equal(body(info(live), form({ lookahead: 0 })).lookahead_ms, 0, "0 ms is a choice, not 'none'");
  assert.equal("lookahead_ms" in body(info(live), form({ lookahead: 25 })), false, "a position it has not trained");
  const b = body(info(live), form({ chunk: 4, overlap: 1 }));
  assert.equal("chunk_seconds" in b, false);
  assert.equal("overlap_seconds" in b, false);
});

test("an offline model takes chunk and crossfade, and never a look-ahead", () => {
  const b = body(info(offline), form({ chunk: 4, overlap: 0.5, lookahead: 20 }));
  assert.equal(b.chunk_seconds, 4);
  assert.equal(b.overlap_seconds, 0.5);
  assert.equal("lookahead_ms" in b, false);
  assert.equal(body(info(offline), form({ overlap: 0 })).overlap_seconds, 0, "no crossfade is a choice");
});

test("the answer's rate and the background", () => {
  const b = body(info(live), form({ rate: 44100.4, background: false }));
  assert.equal(b.rate, 44100);
  assert.equal(b.background, false);
  assert.equal("background" in body(info(live), form()), false, "the background is on by default");
});

test("the engine's options go as options: only those it has and that are set", () => {
  assert.deepEqual(body(info(live), form({ options: { precision: "bf16", threads: "", bogus: "1" } })).options, { precision: "bf16" });
});

test("it makes no sound of its own: no text, voice, seed or steps", () => {
  const b = body(info(live), form({ lookahead: 20, rate: 48000, background: false, options: { chunks: "2" } }));
  for (const k of ["input", "voice", "seed", "steps", "cfg", "seconds", "instructions", "language"]) assert.equal(k in b, false, k);
});
