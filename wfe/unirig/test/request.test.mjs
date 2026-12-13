// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/unirig/src/", import.meta.url);
const { body, problem, emptyForm } = await import(new URL("request.js", root));

const info = { model: "unirig", abilities: { generate: false, texture: false, views: 0, rig: true, animate: false }, defaults: { steps: 0, cfg: 0, resolution: 0, faces: 0, texture_size: 0 },
  options: ["beams"].map((name) => ({ name, value: "", help: "" })) };
const form = (o = {}) => ({ ...emptyForm(), file: "m.glb", ...o });

test("a mesh is all it needs", () => {
  assert.match(problem(emptyForm()), /mesh/);
  assert.equal(problem(form()), null);
});

test("the mesh, the seed and the beams; nothing of SkinTokens' or RigNet's", () => {
  assert.deepEqual(body(info, form()), { response_format: "url", file: "m.glb" });
  assert.deepEqual(body(info, form({ seed: 2, options: { beams: "1", "skin-end": "fix", faces: "9" } })), { response_format: "url", file: "m.glb", seed: 2, options: { beams: "1" } });
});

test("no prompt, steps or guidance is sent", () => {
  const b = body(info, form({ prompt: "x", steps: 3, cfg: 1, frames: 4 }));
  for (const k of ["prompt", "steps", "cfg", "frames"]) assert.equal(k in b, false, k);
});
