// This page's request rules, run on the compiled modules: ./build.sh --test mosssfx (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/mosssfx/src/", import.meta.url);
const { body, canGo, emptyForm, tenth, LENGTHS, EXAMPLES } = await import(new URL("request.js", root));

const options = [{ name: "negative", value: "TEXT", help: "" }, { name: "shift", value: "5.0", help: "" }];
const info = { model: "moss-soundeffect-v2", defaults: { seconds: 10, max_seconds: 30, steps: 100, cfg: 4, rate: 48000, max_steps: 100, max_cfg: 20 }, options };
const form = (o = {}) => ({ ...emptyForm(), prompt: " rain on a roof ", ...o });

test("the description is required", () => {
  assert.equal(canGo(info, emptyForm()), false);
  assert.equal(canGo(info, form()), true);
  assert.equal(canGo(null, form()), false);
});

test("the description goes as instructions with the length; steps and cfg only when they differ from the model's own", () => {
  assert.deepEqual(body(info, form()), { model: "moss-soundeffect-v2", instructions: "rain on a roof", seconds: 10, response_format: "url" });
  const b = body(info, form({ steps: 100, cfg: 4, seed: 4 }));
  assert.equal("steps" in b, false);
  assert.equal("cfg" in b, false);
  assert.equal(b.seed, 4);
  const c = body(info, form({ steps: 30, cfg: 3.5 }));
  assert.equal(c.steps, 30);
  assert.equal(c.cfg, 3.5);
});

test("the length is a tenth of a second within the model's range", () => {
  assert.equal(body(info, form({ seconds: 2.345 })).seconds, 2.3);
  assert.equal(body(info, form({ seconds: 45 })).seconds, 30);
  assert.equal(tenth(0.01, 30), 0.1);
  assert.ok(LENGTHS.every(([, s]) => s <= 30));
  assert.ok(EXAMPLES.length > 0);
});

test("no lyrics, voice, language or recording is ever sent: the model has none", () => {
  const b = body(info, form());
  for (const k of ["input", "voice", "language", "ref_audio", "ref_text", "audio"]) assert.equal(k in b, false);
});

test("the engine's own options go under options when set", () => {
  assert.equal("options" in body(info, form()), false);
  assert.deepEqual(body(info, form({ options: { negative: "music, speech" } })).options, { negative: "music, speech" });
});
