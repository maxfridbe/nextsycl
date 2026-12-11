// Unlimited-SVG's page rules, run on the compiled modules: ./build.sh --test unlimitedsvg (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { baseURI: "http://x/" };
const root = new URL("../../build/unlimitedsvg/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const C = await import(new URL("close.js", root));

test("the request carries temperature, max_tokens and seed - no beams, top_p or length", () => {
  state.form = { temperature: 0, maxTokens: 30000, seed: 0 };
  const b = A.body("data:image/png;base64,AA==");
  assert.deepEqual(Object.keys(b).sort(), ["image", "max_tokens", "seed", "temperature"]);
  assert.equal(b.max_tokens, 30000);
  A.setForm("temperature", 0.6);
  assert.equal(A.body("x").temperature, 0.6);
});

test("an SVG still being written is closed enough to draw", () => {
  assert.equal(C.closeLive('junk <svg viewBox="0 0 1 1"><g><path d="M0 0"/><rect wid'), '<svg viewBox="0 0 1 1"><g><path d="M0 0"/></g></svg>');
  assert.equal(C.closeLive("no svg yet"), "");
});
