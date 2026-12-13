// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/unimate/src/", import.meta.url);
const { body, problem, emptyForm } = await import(new URL("request.js", root));

const info = { model: "unimate", abilities: { generate: false, texture: false, views: 0, rig: false, animate: true }, defaults: { steps: 0, cfg: 3, resolution: 0, faces: 0, texture_size: 0, frames: 60, fps: 30 },
  options: ["facing", "names"].map((name) => ({ name, value: "", help: "" })) };
const form = (o = {}) => ({ ...emptyForm(), file: "rigged.glb", prompt: "a person waving", ...o });

test("it needs a (rigged) mesh and the motion in words", () => {
  assert.match(problem({ ...emptyForm(), prompt: "x" }), /mesh/);
  assert.match(problem({ ...emptyForm(), file: "r.glb" }), /motion/);
  assert.equal(problem(form()), null);
});

test("the plain request: the mesh and the motion", () => {
  assert.deepEqual(body(info, form()), { response_format: "url", file: "rigged.glb", prompt: "a person waving" });
});

test("seed, guidance, frames, fps, which way the rig faces and how the joints are named are sent", () => {
  const b = body(info, form({ seed: 1, cfg: 2, frames: 90, fps: 24, options: { facing: "-z", names: "structure", traj: "9" } }));
  assert.deepEqual([b.seed, b.cfg, b.frames, b.fps, b.options], [1, 2, 90, 24, { facing: "-z", names: "structure" }]);
});

test("it has no steps: none is sent, whatever the form holds", () => {
  assert.equal("steps" in body(info, form({ steps: 40 })), false);
});
