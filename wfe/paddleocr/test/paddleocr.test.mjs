// PaddleOCR-VL's page rules, run on the compiled modules: ./build.sh --test paddleocr (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { baseURI: "http://x/" };
const root = new URL("../../build/paddleocr/src/", import.meta.url);
const { state, elements, elementOf, promptText } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));

const reset = () => {
  state.info = { model: "paddleocr-vl-1.6", reads: true, prompts: [
    { id: "ocr", prompt: "OCR:", title: "Text" }, { id: "table", prompt: "Table Recognition:", title: "A table" },
    { id: "formula", prompt: "Formula Recognition:", title: "A formula" }, { id: "spotting", prompt: "Spotting:", title: "Spotting" } ] };
  state.form = { element: "ocr", columns: true, guard: false, maxTokens: 4096, temperature: 0, seed: 0 };
  state.crop = null;
  state.pages = [];
};

test("the request carries the element's own instruction and no tiles, figures or each_page", () => {
  reset();
  state.form.element = "table";
  const b = A.body(["data:image/png;base64,AA=="]);
  assert.equal(b.prompt, "Table Recognition:");
  assert.equal(b.max_tokens, 4096);
  for (const k of ["tiles", "figures", "each_page", "ngram"]) assert.equal(k in b, false, k);
  state.form.guard = true;
  assert.equal(A.body(["x"]).ngram, 35);
});

test("an element this model does not have reads as its first", () => {
  reset();
  state.form.element = "unknown";
  assert.equal(promptText(), "OCR:");
  assert.equal(elements().length, 4);
});

test("a reading's element follows its instruction", () => {
  reset();
  assert.equal(elementOf({ prompt: "Formula Recognition:", text: "x" }), "formula");
  assert.equal(elementOf({ prompt: "Spotting:", text: "x" }), "spotting");
  assert.equal(elementOf({ prompt: "something else", text: "x" }), "ocr");
});

test("dragging a box over a page keeps it inside the page", () => {
  reset();
  const el = { getBoundingClientRect: () => ({ left: 100, top: 50, width: 200, height: 100 }), setPointerCapture() {} };
  const ev = (x, y) => ({ currentTarget: el, clientX: x, clientY: y, pointerId: 1, preventDefault() {} });
  A.dragCrop(ev(150, 75), "down", 0);
  A.dragCrop(ev(400, 500), "move", 0);
  A.dragCrop(ev(400, 500), "up", 0);
  const c = state.crop;
  assert.deepEqual([c.x0, c.y0, c.x1, c.y1, c.drawing], [0.25, 0.25, 1, 1, false]);
});
