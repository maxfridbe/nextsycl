// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/pixal3d/src/", import.meta.url);
const { body, problem, emptyForm, resolutions, SPECS } = await import(new URL("request.js", root));

const opt = (name) => ({ name, value: "", help: "" });
const info = (res = 1024) => ({ model: "pixal3d", abilities: { generate: true, texture: true, views: 1, rig: false, animate: false },
  defaults: { steps: 12, cfg: 7.5, resolution: res, faces: 300000, texture_size: 2048 }, options: ["max-tokens", "remesh", "bake-push", "fov"].map(opt) });
const pic = { name: "a.png", data: "data:image/png;base64,AA==", side: "front" };
const form = (o = {}) => ({ ...emptyForm(), pictures: [pic], ...o });

test("a picture is all it needs", () => {
  assert.match(problem(emptyForm()), /picture/);
  assert.equal(problem(form()), null);
});

test("the picture's field of view is sent (the camera the mesh is aligned to) and is the first control", () => {
  assert.equal(SPECS[0].name, "fov");
  assert.deepEqual(body(info(), form({ options: { fov: "55" } })).options, { fov: "55" });
  assert.equal("options" in body(info(), form()), false, "none given: the model's own 40 degrees");
});

test("the TRELLIS.2 settings it shares are sent, and no mesh", () => {
  const b = body(info(), form({ resolution: 1024, faces: 200000, textureSize: 2048, file: "a.glb" }));
  assert.deepEqual([b.resolution, b.faces, b.texture_size, "file" in b], [1024, 200000, 2048, false]);
});

test("resolutions follow the card", () => {
  assert.deepEqual(resolutions(info(512)), [512]);
  assert.deepEqual(resolutions(info()), [512, 1024]);
});
