// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/hi3d/src/", import.meta.url);
const { body, problem, emptyForm, resolutions } = await import(new URL("request.js", root));

const card = (res) => ({ model: "hi3d-1.0", abilities: { generate: false, texture: false, views: 1, rig: false, animate: false, refine: true },
  defaults: { steps: 25, cfg: 0, resolution: res, faces: 1000000, texture_size: 0 }, options: [{ name: "euler", value: "", help: "" }] });
const pic = { name: "a.png", data: "data:image/png;base64,AA==", side: "front" };
const form = (o = {}) => ({ ...emptyForm(), pictures: [pic], file: "coarse.glb", ...o });

test("it needs a coarse mesh and a picture of the same object", () => {
  assert.match(problem({ ...emptyForm(), pictures: [pic] }), /mesh/);
  assert.match(problem({ ...emptyForm(), file: "c.glb" }), /picture/);
  assert.equal(problem(form()), null);
});

test("the plain request: the picture and the mesh, the background cut out", () => {
  assert.deepEqual(body(card(1024), form()), { response_format: "url", image: pic.data, file: "coarse.glb", remove_background: true });
});

test("resolution, steps a pass, triangles and Euler updates are sent", () => {
  const b = body(card(1024), form({ resolution: 1536, steps: 10, faces: 500000, seed: 3, options: { euler: "1" } }));
  assert.deepEqual([b.resolution, b.steps, b.faces, b.seed, b.options], [1536, 10, 500000, 3, { euler: "1" }]);
});

test("geometry only, its schedule's own guidance: no texture, guidance or texture size is sent", () => {
  const b = body(card(1024), form({ texture: true, cfg: 3, textureSize: 1024 }));
  for (const k of ["texture", "cfg", "texture_size"]) assert.equal(k in b, false, k);
});

test("the 512 card stops at 512, the full one reaches 1536", () => {
  assert.deepEqual(resolutions(card(512)), [512]);
  assert.deepEqual(resolutions(card(1024)), [512, 1024, 1536]);
});
