// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/hunyuan3d/src/", import.meta.url);
const { body, problem, emptyForm, modeOf, specsFor } = await import(new URL("request.js", root));

const opt = (name) => ({ name, value: "", help: "" });
const all = ["tokens", "decode", "chunk", "paint-steps"].map(opt);
const v21 = { model: "hunyuan3d-2.1", abilities: { generate: true, texture: true, views: 1, rig: false, animate: false },
  defaults: { steps: 50, cfg: 5, resolution: 384, faces: 40000, texture_size: 2048 }, options: all };
const mini = { ...v21, model: "hunyuan3d-2mini-turbo", abilities: { ...v21.abilities, texture: false }, defaults: { ...v21.defaults, steps: 5, resolution: 380 } };
const pic = { name: "a.png", data: "data:image/png;base64,AA==", side: "front" };
const form = (o = {}) => ({ ...emptyForm(), pictures: [pic], ...o });

test("make: the picture, the shape's settings and a texture when the paint model is loaded", () => {
  const b = body(v21, form({ steps: 30, cfg: 4, resolution: 256, faces: 20000, textureSize: 1024, seed: 2 }));
  assert.deepEqual([b.image, b.steps, b.cfg, b.resolution, b.faces, b.texture, b.texture_size, b.seed], [pic.data, 30, 4, 256, 20000, true, 1024, 2]);
  assert.equal("mesh" in b || "file" in b, false);
});

test("2mini-turbo makes the shape alone: no texture, no texture size, no paint steps, and the paint tab is not offered", () => {
  const f = form({ mode: "paint", textureSize: 1024, options: { "paint-steps": "9", tokens: "2048" } });
  assert.equal(modeOf(mini, f), "make");
  const b = body(mini, f);
  assert.equal(b.texture, false);
  assert.equal("texture_size" in b, false);
  assert.deepEqual(b.options, { tokens: "2048" });
});

test("2.1 without a texture asked for sends no paint steps", () => {
  assert.deepEqual(specsFor(v21, form({ texture: false })).map((s) => s.name), ["tokens", "decode", "chunk"]);
  assert.deepEqual(specsFor(v21, form()).map((s) => s.name), ["tokens", "decode", "chunk", "paint-steps"]);
});

test("the shape's options: tokens, decode, chunk", () => {
  assert.deepEqual(body(v21, form({ options: { tokens: "3072", decode: "dense", chunk: "8000" } })).options, { tokens: "3072", decode: "dense", chunk: "8000" });
});

test("paint: a mesh and the picture, the triangles it is cut to, the atlas, the paint steps; no steps, guidance or resolution", () => {
  const f = form({ mode: "paint", file: "m.glb", faces: 30000, textureSize: 2048, steps: 30, cfg: 4, resolution: 256, options: { "paint-steps": "20", tokens: "1" } });
  assert.equal(problem(v21, f), null);
  const b = body(v21, f);
  assert.deepEqual(b, { response_format: "url", image: pic.data, file: "m.glb", faces: 30000, texture_size: 2048, options: { "paint-steps": "20" } });
  assert.match(problem(v21, form({ mode: "paint" })), /mesh/);
});

test("a picture is needed in both modes", () => {
  assert.match(problem(v21, emptyForm()), /picture/);
});
