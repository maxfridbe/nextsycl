// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/animateanymesh/src/", import.meta.url);
const { body, problem, emptyForm } = await import(new URL("request.js", root));

const info = { model: "animateanymesh", abilities: { generate: false, texture: false, views: 0, rig: false, animate: true }, defaults: { steps: 63, cfg: 3, resolution: 0, faces: 0, texture_size: 0, frames: 16, fps: 10 },
  options: [{ name: "traj", value: "N", help: "" }] };
const form = (o = {}) => ({ ...emptyForm(), file: "m.glb", prompt: "a dragon flapping its wings", ...o });

test("it needs a mesh and the motion in words", () => {
  assert.match(problem({ ...emptyForm(), prompt: "x" }), /mesh/);
  assert.match(problem({ ...emptyForm(), file: "m.glb", prompt: "   " }), /motion/);
  assert.equal(problem(form()), null);
});

test("the plain request: the mesh and the motion", () => {
  assert.deepEqual(body(info, form({ prompt: "  a dragon  " })), { response_format: "url", file: "m.glb", prompt: "a dragon" });
});

test("seed, steps, guidance, frames, fps and the trajectory tokens are sent", () => {
  const b = body(info, form({ seed: 1, steps: 30, cfg: 2, frames: 24, fps: 12, options: { traj: "1024", facing: "+z" } }));
  assert.deepEqual([b.seed, b.steps, b.cfg, b.frames, b.fps, b.options], [1, 30, 2, 24, 12, { traj: "1024" }]);
});

test("no picture is sent", () => {
  assert.equal("image" in body(info, form({ pictures: [{ name: "a", data: "d", side: "front" }] })), false);
});
