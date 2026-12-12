// This page's request rules, run on the compiled modules: ./build.sh --test gepard (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/gepard/src/", import.meta.url);
const { body, canGo, emptyForm, genderOf, groupOf, grouped, isSaved } = await import(new URL("request.js", root));

const speech = { voices: ["tara_bay_area_f"], languages: [], instructions: false, design: false, clone: true, clone_needs_text: false, clone_takes_text: false, requires: null };
const options = [{ name: "temperature", value: "0.3", help: "" }, { name: "split", value: "0|1", help: "" }];
const info = { model: "gepard", speech, options, defaults: { seconds: 60, max_seconds: 600, steps: 0, cfg: 1, rate: 22050 } };
const form = (o = {}) => ({ ...emptyForm(), text: " Hello there. ", ...o });

test("a text is all it needs; a voice is optional (the default preset speaks)", () => {
  assert.equal(canGo(info, emptyForm()), false);
  assert.equal(canGo(info, form()), true);
  assert.equal(canGo(null, form()), false);
  assert.deepEqual(body(info, form()), { model: "gepard", input: "Hello there.", seconds: 60, response_format: "url" });
});

test("a preset or saved voice goes by name and wins over a recording; a recording alone is a clone with no transcript", () => {
  assert.equal(body(info, form({ voice: "matt_boston_m", refAudio: "data:x" })).voice, "matt_boston_m");
  assert.equal("ref_audio" in body(info, form({ voice: "matt_boston_m", refAudio: "data:x" })), false);
  const b = body(info, form({ refAudio: "data:audio/wav;base64,AA==" }));
  assert.equal(b.ref_audio, "data:audio/wav;base64,AA==");
  assert.equal("ref_text" in b, false);
  assert.equal(isSaved(form({ voice: "ann" }), [{ name: "ann" }]), true);
  assert.equal(isSaved(form({ voice: "matt_boston_m" }), [{ name: "ann" }]), false);
});

test("never sent: language, instructions, steps (no flow stage), a lone default guidance", () => {
  const b = body(info, form({ voice: "x", cfg: 1 }));
  for (const k of ["language", "instructions", "steps", "cfg"]) assert.equal(k in b, false, k);
  assert.equal(body(info, form({ cfg: 2.5 })).cfg, 2.5);
});

test("seed and the engine's own options go when set, and only those it has", () => {
  const b = body(info, form({ seed: 0, options: { temperature: "0.6", split: "", bogus: "1" } }));
  assert.equal(b.seed, 0);
  assert.deepEqual(b.options, { temperature: "0.6" });
  assert.equal("options" in body(info, form()), false);
});

test("the presets are grouped by the language and accent their keys say", () => {
  assert.equal(groupOf("tara_bay_area_f"), "English (US)");
  assert.equal(groupOf("matt_boston_m"), "English (US)");
  assert.equal(groupOf("jessica_ny_f"), "English (US)");
  assert.equal(groupOf("emily_posh_london_f"), "English (UK)");
  assert.equal(groupOf("john_london_m"), "English (UK)");
  assert.equal(groupOf("diego_mexico_city_m"), "Spanish (Mexico)");
  assert.equal(groupOf("laura_brazil_f"), "Portuguese (Brazil)");
  assert.equal(groupOf("sophie_amsterdam_f"), "Dutch");
  assert.equal(groupOf("ulan_emo"), "demo clips");
  assert.equal(genderOf("matt_boston_m"), "male");
  assert.equal(genderOf("tara_bay_area_f"), "female");
  assert.equal(genderOf("nurisa_en"), "");
  const g = grouped(["ulan_emo", "sem_amsterdam_m", "tara_bay_area_f"]);
  assert.deepEqual(g.map(([n]) => n), ["English (US)", "Dutch", "demo clips"]);
});
