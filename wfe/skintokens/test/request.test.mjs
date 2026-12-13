// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/skintokens/src/", import.meta.url);
const { body, problem, emptyForm } = await import(new URL("request.js", root));

const info = { model: "skintokens", abilities: { generate: false, texture: false, views: 0, rig: true, animate: false }, defaults: { steps: 0, cfg: 0, resolution: 0, faces: 0, texture_size: 0 },
  options: ["beams", "skin-end"].map((name) => ({ name, value: "", help: "" })) };
const form = (o = {}) => ({ ...emptyForm(), file: "m.glb", ...o });

test("a mesh is all it needs", () => {
  assert.match(problem(emptyForm()), /mesh/);
  assert.equal(problem(form()), null);
});

test("the mesh, the seed, the beams and where the skin tokens end", () => {
  assert.deepEqual(body(info, form({ seed: 2, options: { beams: "4", "skin-end": "fix" } })), { response_format: "url", file: "m.glb", seed: 2, options: { beams: "4", "skin-end": "fix" } });
});

test("an option of another rigger is not sent", () => {
  assert.equal("options" in body(info, form({ options: { faces: "9", bandwidth: "1" } })), false);
});

test("no prompt, steps or guidance is sent", () => {
  const b = body(info, form({ prompt: "x", steps: 3, cfg: 1 }));
  for (const k of ["prompt", "steps", "cfg"]) assert.equal(k in b, false, k);
});
