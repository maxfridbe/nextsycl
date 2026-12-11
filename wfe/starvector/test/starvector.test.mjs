// StarVector's page rules, run on the compiled modules: ./build.sh --test starvector (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { baseURI: "http://x/" };
const root = new URL("../../build/starvector/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const S = await import(new URL("stats.js", root));

test("the request carries StarVector's own settings, not Unlimited-SVG's max_tokens", () => {
  state.form = { sample: true, beams: 2, topP: 0.9, temperature: 1, repetitionPenalty: 1, maxLength: 0, seed: 0 };
  const b = A.body("data:image/png;base64,AA==");
  assert.deepEqual(Object.keys(b).sort(), ["beams", "image", "repetition_penalty", "sample", "seed", "temperature", "top_p"]);
  assert.equal("max_tokens" in b, false);
  assert.equal("max_length" in b, false, "the length is derived from the picture unless set");
  state.form.maxLength = 6000;
  assert.equal(A.body("x").max_length, 6000);
});

test("greedy takes one beam and no sampling settings", () => {
  state.form = { sample: true, beams: 2, topP: 0.9, temperature: 1, repetitionPenalty: 1, maxLength: 0, seed: 3 };
  A.preset("greedy");
  const b = A.body("x");
  assert.equal(b.sample, false);
  assert.equal(b.beams, 1);
  assert.equal("top_p" in b || "temperature" in b, false);
  assert.equal(b.seed, 3);
  A.preset("own");
  assert.deepEqual([state.form.sample, state.form.beams, state.form.topP, state.form.temperature], [true, 2, 0.9, 1]);
});

test("an SVG's parts are counted", () => {
  const s = S.svgStats('<svg xmlns="http://www.w3.org/2000/svg"><g id="a"><path d="M0 0"/><rect width="1"/><circle r="2"/></g><text x="1">hi</text></svg>');
  assert.deepEqual([s.groups, s.paths, s.shapes, s.texts], [1, 1, 2, 1]);
  assert.equal(S.statsLine(s), "1 group · 1 path · 2 shapes · 1 text");
});
