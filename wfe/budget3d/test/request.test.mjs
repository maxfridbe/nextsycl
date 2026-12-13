// This page's request rules, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/budget3d/src/", import.meta.url);
const { body, problem, emptyForm, guided } = await import(new URL("request.js", root));

const names = ["budget", "gaussians", "mode", "crop-margin"];
const card = (steps, cfg) => ({ model: "budget3d-idol", abilities: { generate: true, texture: false, views: 1, rig: false, animate: false, splats: true },
  defaults: { steps, cfg, resolution: 0, faces: 0, texture_size: 0 }, options: names.map((name) => ({ name, value: "", help: "" })) });
const plain = card(50, 3);
const turbo = card(5, 0);
const pic = { name: "a.png", data: "data:image/png;base64,AA==", side: "front" };
const form = (o = {}) => ({ ...emptyForm(), pictures: [pic], ...o });

test("a picture is all it needs", () => {
  assert.match(problem(emptyForm()), /picture/);
  assert.equal(problem(form()), null);
});

test("splats have no triangles, resolution or texture: none is sent whatever the form holds", () => {
  const b = body(plain, form({ faces: 5, resolution: 5, textureSize: 5, texture: true }));
  for (const k of ["faces", "resolution", "texture", "texture_size"]) assert.equal(k in b, false, k);
});

test("guidance belongs to the card that has some: the turbo card is unguided", () => {
  assert.equal(guided(plain), true);
  assert.equal(guided(turbo), false);
  assert.equal(body(plain, form({ cfg: 2 })).cfg, 2);
  assert.equal("cfg" in body(turbo, form({ cfg: 2 })), false);
});

test("steps and the background cut are sent", () => {
  const b = body(turbo, form({ steps: 4, removeBackground: false, seed: 9 }));
  assert.deepEqual([b.steps, b.remove_background, b.seed], [4, false, 9]);
});

test("its options: the budget below 1, the Gaussians, the crop; the budget at 1 is the model's own", () => {
  assert.deepEqual(body(plain, form({ options: { budget: "0.5", gaussians: "131072", mode: "real", "crop-margin": "1.4" } })).options,
                   { budget: "0.5", gaussians: "131072", mode: "real", "crop-margin": "1.4" });
  assert.equal("options" in body(plain, form({ options: { budget: "1" } })), false);
});

test("options of another model are never sent", () => {
  assert.equal("options" in body(plain, form({ options: { tokens: "9", beams: "3" } })), false);
});
