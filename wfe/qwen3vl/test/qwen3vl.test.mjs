// The Qwen3-VL describer page's rules, run on the compiled modules: ./build.sh --test qwen3vl (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { baseURI: "http://x/" };
const root = new URL("../../build/qwen3vl/src/", import.meta.url);
const { state, QUESTIONS } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));

test("a question goes with one picture and no pages, tiles, columns or PDFs", () => {
  state.form = { question: " What colour is the barn? ", system: "", maxTokens: 512, temperature: 0, seed: 0 };
  const b = A.body("data:image/png;base64,AA==");
  assert.deepEqual(Object.keys(b).sort(), ["images", "max_tokens", "prompt", "seed", "temperature"]);
  assert.deepEqual(b.images, ["data:image/png;base64,AA=="]);
  assert.equal(b.prompt, "What colour is the barn?");
});

test("an empty question is the model's own describe; a system turn rides along only when set", () => {
  state.form = { question: "", system: "  You write prompts.  ", maxTokens: 256, temperature: 0.4, seed: 9 };
  const b = A.body("x");
  assert.equal(b.prompt, "");
  assert.equal(b.system, "You write prompts.");
  assert.equal(b.max_tokens, 256);
  state.form.system = " ";
  assert.equal("system" in A.body("x"), false);
});

test("the quick questions start with the describer's own", () => {
  assert.equal(QUESTIONS[0][1], "Describe this picture in detail.");
  assert.equal(new Set(QUESTIONS.map((q) => q[1])).size, QUESTIONS.length);
});
