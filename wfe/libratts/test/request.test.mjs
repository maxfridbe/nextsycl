// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/libratts/src/", import.meta.url);
const { body, canGo, emptyForm, STYLES, SHOWN_OPTIONS } = await import(new URL("request.js", root));

const speech = { voices: ["nina", "omar"], languages: ["en", "de"], instructions: true, design: false, clone: false, clone_needs_text: false, clone_takes_text: true, requires: null };
const options = [
  { name: "greedy", value: "0|1", help: "" }, { name: "temperature", value: "0.5", help: "" }, { name: "top-k", value: "50", help: "" }, { name: "pace", value: "slow|fast", help: "" },
  { name: "enrolled", value: "FILE.npy", help: "" }, { name: "in-context", value: "0|1", help: "" }, { name: "clone-scale", value: "1.0", help: "" },
];
const info = { model: "m", speech, options, defaults: { seconds: 600, max_seconds: 3600, steps: 0, cfg: 1, rate: 24000 } };
const form = (o = {}) => ({ ...emptyForm(), text: " Hello <laugh> there. ", ...o });

test("the text is all it needs; the voice is the engine's own when none is chosen", () => {
  assert.equal(canGo(info, emptyForm()), false);
  assert.equal(canGo(info, form()), true);
  assert.deepEqual(body(info, form()), { model: "m", input: "Hello <laugh> there.", seconds: 600, response_format: "url" });
  assert.equal(body(info, form({ voice: "omar" })).voice, "omar");
});

test("a style goes as the instructions; the pace only with a style", () => {
  assert.equal(body(info, form({ style: "warm" })).instructions, "warm");
  assert.deepEqual(body(info, form({ style: "warm", pace: "slow" })).options, { pace: "slow" });
  assert.equal("options" in body(info, form({ pace: "slow" })), false);
  assert.equal(STYLES.length, 12);
});

test("sampling options go when set; the cloning experiment's options are never sent; no clone, steps or guidance", () => {
  const b = body(info, form({ options: { temperature: "0.7", greedy: "1", enrolled: "x.npy", "in-context": "1", "clone-scale": "2", "top-k": "" }, language: "de", seed: 5 }));
  assert.deepEqual(b.options, { temperature: "0.7", greedy: "1" });
  assert.equal(b.language, "de");
  assert.equal(b.seed, 5);
  for (const k of ["ref_audio", "ref_text", "steps", "cfg"]) assert.equal(k in b, false, k);
  assert.deepEqual(SHOWN_OPTIONS.filter((n) => ["enrolled", "in-context", "clone-scale"].includes(n)), []);
});
