// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/hunyuan3dpaint/src/", import.meta.url);
const { body, problem, emptyForm } = await import(new URL("request.js", root));

const info = { model: "hunyuan3d-2.1-paint", abilities: { generate: false, texture: true, views: 1, rig: false, animate: false },
  defaults: { steps: 15, cfg: 0, resolution: 0, faces: 40000, texture_size: 2048 }, options: ["tokens", "decode", "chunk", "paint-steps"].map((name) => ({ name, value: "", help: "" })) };
const pic = { name: "a.png", data: "data:image/png;base64,AA==", side: "front" };
const form = (o = {}) => ({ ...emptyForm(), pictures: [pic], file: "m.glb", ...o });

test("it needs a mesh and a picture", () => {
  assert.match(problem({ ...emptyForm(), pictures: [pic] }), /mesh/);
  assert.match(problem({ ...emptyForm(), file: "m.glb" }), /picture/);
  assert.equal(problem(form()), null);
});

test("the plain request: the mesh and the picture, nothing else", () => {
  assert.deepEqual(body(info, form()), { response_format: "url", image: pic.data, file: "m.glb" });
});

test("a mesh sent as a file wins over one made here; the atlas, the cut and the paint steps are sent", () => {
  const b = body(info, form({ mesh: "data:model/gltf-binary;base64,AA==", faces: 20000, textureSize: 1024, seed: 1, options: { "paint-steps": "10" } }));
  assert.deepEqual(b, { response_format: "url", image: pic.data, mesh: "data:model/gltf-binary;base64,AA==", seed: 1, faces: 20000, texture_size: 1024, options: { "paint-steps": "10" } });
});

test("it makes no shape: steps, guidance, resolution, texture and the shape's options are never sent", () => {
  const b = body(info, form({ steps: 30, cfg: 4, resolution: 256, texture: false, removeBackground: false, options: { tokens: "2", decode: "dense", chunk: "9" } }));
  for (const k of ["steps", "cfg", "resolution", "texture", "remove_background", "options"]) assert.equal(k in b, false, k);
});
