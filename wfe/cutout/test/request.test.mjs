// The cutout page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
const root = new URL("../../build/cutout/src/", import.meta.url);
const { state } = await import(new URL("state.js", root));
const A = await import(new URL("actions.js", root));

const reset = (saves = true) => {
  state.info = { model: "birefnet", arch: "birefnet", remove_background: true, saves };
  state.form = { hard: false, backdrop: "checker", view: "cutout" };
  state.source = { url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 32, kind: "image" };
};

test("the request is the picture, the mask and a link; nothing a drawing model takes", () => {
  reset();
  const b = A.body();
  assert.deepEqual(Object.keys(b).sort(), ["image", "mask", "model", "response_format"]);
  assert.equal(b.mask, true);
  assert.equal(b.response_format, "url");
  assert.equal(b.model, "birefnet");
});

test("the hard mask is rembg's post_process_mask, sent only when on", () => {
  reset();
  assert.equal("post_process_mask" in A.body(), false);
  A.setHard(true);
  assert.equal(A.body().post_process_mask, true);
});

test("a server that keeps no files is asked for base64", () => {
  reset(false);
  assert.equal(A.body().response_format, "b64_json");
});

test("a cutout's mask is its PNG's -mask twin", () => {
  assert.equal(A.maskOf("internal_api/files/1-2-birefnet-cutout.png"), "internal_api/files/1-2-birefnet-cutout-mask.png");
});

test("the view and the backdrop are kept", () => {
  reset();
  A.setView("mask");
  A.setBackdrop("green");
  assert.equal(state.form.view, "mask");
  assert.equal(state.form.backdrop, "green");
});
