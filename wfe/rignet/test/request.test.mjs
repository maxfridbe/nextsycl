// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/rignet/src/", import.meta.url);
const { body, problem, emptyForm } = await import(new URL("request.js", root));

const info = { model: "rignet", abilities: { generate: false, texture: false, views: 0, rig: true, animate: false }, defaults: { steps: 0, cfg: 0, resolution: 0, faces: 4000, texture_size: 0 },
  options: ["faces", "bandwidth", "threshold"].map((name) => ({ name, value: "", help: "" })) };
const form = (o = {}) => ({ ...emptyForm(), file: "m.glb", ...o });

test("a mesh is all it needs", () => {
  assert.match(problem(emptyForm()), /mesh/);
  assert.equal(problem(form()), null);
});

test("the plain request: the mesh and nothing else", () => {
  assert.deepEqual(body(info, form()), { response_format: "url", file: "m.glb" });
});

test("the seed and its three options are sent; no prompt, steps, guidance, frames or picture, whatever the form holds", () => {
  const b = body(info, form({ seed: 4, prompt: "x", steps: 9, cfg: 2, frames: 5, fps: 3, pictures: [{ name: "a", data: "d", side: "front" }],
                              options: { faces: "2000", bandwidth: "0.05", threshold: "1e-6", beams: "3" } }));
  assert.deepEqual(b, { response_format: "url", file: "m.glb", seed: 4, options: { faces: "2000", bandwidth: "0.05", threshold: "1e-6" } });
});

test("a mesh sent as a file is sent as `mesh`", () => {
  assert.equal(body(info, form({ mesh: "data:x", file: "" })).mesh, "data:x");
});
