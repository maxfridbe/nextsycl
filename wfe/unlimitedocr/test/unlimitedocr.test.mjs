// Unlimited-OCR's page rules, run on the compiled modules: ./build.sh --test unlimitedocr (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { baseURI: "http://x/" };
const root = new URL("../../build/unlimitedocr/src/", import.meta.url);
const { state, presets, promptText, locatePrompt } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));

const reset = () => {
  state.info = { model: "unlimited-ocr-q8", reads: true, prompts: [
    { id: "parse", prompt: "document parsing.", title: "Document" }, { id: "free", prompt: "Free OCR.", title: "Plain text" } ] };
  state.form = { preset: "parse", prompt: "", tiles: true, maxTokens: 8192, temperature: 0, guard: true, figures: true, perPage: true, columns: true, phrase: "", seed: 0 };
};

test("the request carries every setting the model takes", () => {
  reset();
  const b = A.requestBody(["x"]);
  assert.deepEqual(Object.keys(b).sort(), ["columns", "figures", "images", "max_tokens", "prompt", "seed", "temperature", "tiles"]);
  assert.equal(b.prompt, "document parsing.");
  assert.equal("ngram" in b, false);
  state.form.guard = false;
  assert.equal(A.requestBody(["x"]).ngram, 0);
  state.form.tiles = false;
  assert.equal(A.requestBody(["x"]).tiles, false);
});

test("finding a phrase sends the grounding instruction", () => {
  reset();
  assert.equal(locatePrompt(" Total Due "), "<|grounding|>Locate <|ref|>Total Due<|/ref|> in the image.");
  state.form.preset = "locate";
  state.form.phrase = "Invoice No.";
  assert.equal(promptText(), "<|grounding|>Locate <|ref|>Invoice No.<|/ref|> in the image.");
  assert.deepEqual(presets().map((p) => p[0]), ["parse", "free", "locate", "custom"]);
});

test("your own instruction goes as written", () => {
  reset();
  state.form.preset = "custom";
  state.form.prompt = "Parse the figure.";
  assert.equal(promptText(), "Parse the figure.");
});
