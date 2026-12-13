// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/trellis2/src/", import.meta.url);
const { body, problem, emptyForm, resolutions } = await import(new URL("request.js", root));

const opt = (name) => ({ name, value: "", help: "" });
const info = (res = 1024, texture = true) => ({ model: "trellis2", abilities: { generate: true, texture, views: 1, rig: false, animate: false },
  defaults: { steps: 12, cfg: 7.5, resolution: res, faces: 300000, texture_size: 2048 }, options: ["max-tokens", "remesh", "bake-push", "fov"].map(opt) });
const pic = { name: "a.png", data: "data:image/png;base64,AA==", side: "front" };
const form = (o = {}) => ({ ...emptyForm(), pictures: [pic], ...o });

test("a picture is all it needs", () => {
  assert.match(problem(emptyForm()), /picture/);
  assert.equal(problem(form()), null);
});

test("the plain request: the picture, a textured mesh, the background cut out", () => {
  assert.deepEqual(body(info(), form()), { response_format: "url", image: pic.data, texture: true, remove_background: true });
});

test("what is set is sent: resolution, triangles, texture size, steps, guidance, seed", () => {
  const b = body(info(), form({ resolution: 512, faces: 150000, textureSize: 1024, steps: 8, cfg: 5, seed: 4 }));
  assert.deepEqual([b.resolution, b.faces, b.texture_size, b.steps, b.cfg, b.seed], [512, 150000, 1024, 8, 5, 4]);
});

test("shape only: no texture size is sent", () => {
  const b = body(info(), form({ texture: false, textureSize: 1024 }));
  assert.equal(b.texture, false);
  assert.equal("texture_size" in b, false);
});

test("its own options: the token budget, remesh, bake push; never the fov (that is Pixal3D's)", () => {
  const b = body(info(), form({ options: { "max-tokens": "30000", remesh: "1", "bake-push": "3", fov: "50" } }));
  assert.deepEqual(b.options, { "max-tokens": "30000", remesh: "1", "bake-push": "3" });
});

test("a mesh in the form is not sent: it paints the meshes it makes, not one it is given", () => {
  const b = body(info(), form({ file: "a.glb", mesh: "data:x" }));
  assert.equal("file" in b || "mesh" in b, false);
});

test("the 512 card offers 512 only, the cascade card both", () => {
  assert.deepEqual(resolutions(info(512)), [512]);
  assert.deepEqual(resolutions(info(1024)), [512, 1024]);
});
