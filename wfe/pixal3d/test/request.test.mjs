// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/pixal3d/src/", import.meta.url);
const { body, problem, emptyForm, resolutions, SPECS, modes, maxPictures } = await import(new URL("request.js", root));

const opt = (name) => ({ name, value: "", help: "" });
const OPTS = ["max-tokens", "remesh", "fov", "naf", "multiview", "azimuths", "raw-colours", "raw-detail", "bake-push"];
const info = (res = 1024, views = 1) => ({ model: "pixal3d", abilities: { generate: true, texture: true, views, rig: false, animate: false },
  defaults: { steps: 12, cfg: 7.5, resolution: res, faces: 300000, texture_size: 2048 }, options: OPTS.map(opt) });
const pic = { name: "a.png", data: "data:image/png;base64,AA==", side: "front" };
const back = { name: "b.png", data: "data:image/png;base64,AB==", side: "back" };
const form = (o = {}) => ({ ...emptyForm(), pictures: [pic], ...o });

test("a picture is all it needs", () => {
  assert.match(problem(emptyForm()), /picture/);
  assert.equal(problem(form()), null);
});

test("the picture's field of view is sent (the camera the mesh is aligned to) and is the first control", () => {
  assert.equal(SPECS[0].name, "fov");
  assert.deepEqual(body(info(), form({ options: { fov: "55" } })).options, { fov: "55" });
  assert.equal("options" in body(info(), form()), false, "none given: the model's own 49.1 degrees");
  assert.deepEqual(body(info(), form({ autoFov: true, options: { fov: "55" } })).options, { fov: "auto" }, "MoGe-2's estimate instead");
});

test("NAF is an option, off unless ticked", () => {
  assert.deepEqual(body(info(), form({ options: { naf: "1" } })).options, { naf: "1" });
  assert.equal("options" in body(info(), form({ options: { naf: "" } })), false);
});

test("the model's own colours only when asked for", () => {
  assert.deepEqual(body(info(), form({ options: { "raw-colours": "1" } })).options, { "raw-colours": "1" });
  assert.equal("options" in body(info(), form({ options: { "raw-colours": "" } })), false);
  assert.deepEqual(body(info(), form({ options: { "raw-detail": "1" } })).options, { "raw-detail": "1" });
});

test("the TRELLIS.2 settings it shares are sent, and no mesh", () => {
  const b = body(info(), form({ resolution: 1024, faces: 200000, textureSize: 2048, file: "a.glb" }));
  assert.deepEqual([b.resolution, b.faces, b.texture_size, "file" in b], [1024, 200000, 2048, false]);
});

test("resolutions follow the card, the 1536 cascade beside the 1024 one", () => {
  assert.deepEqual(resolutions(info(512)), [512]);
  assert.deepEqual(resolutions(info()), [512, 1024, 1536]);
});

test("the multi-view modes only with the card's multi-view flows", () => {
  assert.deepEqual(modes(info()).map((m) => m[0]), ["one"]);
  assert.deepEqual(modes(info(1024, 8)).map((m) => m[0]), ["one", "sheet", "views"]);
  // without them a sheet form still sends one picture and no multiview
  assert.equal("options" in body(info(), form({ mode: "sheet" })), false);
});

test("a turnaround sheet is one picture and its panels", () => {
  const b = body(info(1024, 8), form({ mode: "sheet", panels: 4, pictures: [pic, back] }));
  assert.equal(b.image, pic.data);
  assert.deepEqual(b.options, { multiview: "4" });
  assert.deepEqual(body(info(1024, 8), form({ mode: "sheet", panels: 3, azimuths: "0, 120, 240" })).options, { multiview: "3", azimuths: "0,120,240" });
  assert.equal(maxPictures(info(1024, 8), form({ mode: "sheet" })), 1);
});

test("several views are sent with their sides", () => {
  const f = form({ mode: "views", pictures: [pic, back] });
  const b = body(info(1024, 8), f);
  assert.deepEqual(b.images, [{ image: pic.data, side: "front" }, { image: back.data, side: "back" }]);
  assert.deepEqual(b.options, { multiview: "views" });
  assert.equal(maxPictures(info(1024, 8), f), 8);
  assert.match(problem(form({ mode: "views" })), /views/);
});
