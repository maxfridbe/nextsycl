// olmOCR-2's page rules, run on the compiled modules: ./build.sh --test olmocr (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { baseURI: "http://x/" };
const root = new URL("../../build/olmocr/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));
const M = await import(new URL("md.js", root));

test("a request carries only what olmOCR-2 takes: no prompt, no tiles, figures or guard", () => {
  state.form = { columns: true, maxTokens: 8000, temperature: 0, seed: 0 };
  const b = A.body(["data:image/png;base64,AA=="]);
  assert.deepEqual(Object.keys(b).sort(), ["columns", "images", "max_tokens", "seed", "temperature"]);
  assert.equal(b.max_tokens, 8000);
  assert.equal(b.columns, true);
  state.form.columns = false;
  state.form.temperature = 0.2;
  assert.equal(A.body(["x"]).columns, false);
  assert.equal(A.body(["x"]).temperature, 0.2);
});

test("pages are split at the model's marks", () => {
  assert.deepEqual(M.pages("one"), ["one"]);
  assert.deepEqual(M.pages("<PAGE>a\n<PAGE>b\n"), ["a\n", "b\n"]);
});

test("Markdown: headings, lists, tables, equations and figures", () => {
  const md = [
    "# Title", "", "Some **bold** and *em* text with `code` and $x^2$.", "", "- one", "- two", "  wrapped", "", "1. first", "2. second", "",
    "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2 &amp; 3</td></tr></table>", "", "$$", "E = mc^2", "$$", "",
    "![A bar chart](page_10_20_300_200.png)", "", "---", "", "> quoted",
  ].join("\n");
  const b = M.parse(md);
  assert.deepEqual(b.map((x) => x.t), ["h", "p", "list", "list", "table", "math", "p", "hr", "quote"]);
  assert.equal(b[0].level, 1);
  assert.equal(b[2].ordered, false);
  assert.equal(b[2].items.length, 2);
  assert.equal(b[3].ordered, true);
  assert.equal(b[5].s, "E = mc^2");
  const fig = b[6].kids[0];
  assert.deepEqual([fig.t, fig.alt, fig.ref], ["fig", "A bar chart", "page_10_20_300_200.png"]);
  assert.deepEqual(b[1].kids.map((k) => k.t), ["text", "bold", "text", "em", "text", "code", "text", "math", "text"]);
  assert.equal(M.tableText(b[4].html), "a\tb\n1\t2 & 3");
});

test("plain text: markup gone, tables tab-separated, pages marked", () => {
  assert.equal(M.plain("# T\n\n**x** y\n\n- a\n- b"), "T\n\nx y\n\n- a\n- b");
  assert.equal(M.plain("<PAGE>one\n<PAGE>two\n"), "--- page 1 ---\none\n\n--- page 2 ---\ntwo");
});
