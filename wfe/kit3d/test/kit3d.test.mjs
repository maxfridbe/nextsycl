// The 3D kit's pure logic, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/kit3d/", import.meta.url);
const { nextSide, SIDES, optionBody, visibleOptions, makeBody, rigBody, meshFields, pictureFields, missing, emptyMake, emptyRig, resolutionsUpTo } = await import(new URL("request.js", root));
const { here } = await import(new URL("api.js", root));
const { doneWords, kilo } = await import(new URL("fmt.js", root));

const opts = (...names) => names.map((name) => ({ name, value: "", help: `${name} help` }));
const info = (o = {}) => ({ model: "m", abilities: { generate: true, texture: true, views: 1, rig: false, animate: false }, options: opts("flag", "num", "pick", "slide"), defaults: { resolution: 1024 }, ...o });
const specs = [
  { name: "flag", label: "f", kind: "flag" },
  { name: "num", label: "n", kind: "number" },
  { name: "pick", label: "p", kind: "choice", choices: [["a", "A"]] },
  { name: "slide", label: "s", kind: "range", min: 0.1, max: 1, step: 0.1, def: 1 },
  { name: "absent", label: "x", kind: "flag" },
];
const pic = (side = "front") => ({ name: "a.png", data: "data:image/png;base64,AA==", side });

test("the next picture takes the first side not taken, and front when all are", () => {
  assert.equal(nextSide([]), "front");
  assert.equal(nextSide([pic("front"), pic("back")]), "left");
  assert.equal(nextSide(SIDES.map(pic)), "front");
});

test("an option the engine does not list is not shown and not sent", () => {
  assert.deepEqual(visibleOptions(specs, info()).map((s) => s.name), ["flag", "num", "pick", "slide"]);
  assert.equal(optionBody(specs, { absent: "1" }, info()), undefined);
  assert.equal(visibleOptions(specs, null).length, 0);
});

test("options: a flag is on by being present, a slider at its default and an empty field are left out", () => {
  assert.deepEqual(optionBody(specs, { flag: "1", num: " 3 ", pick: "a", slide: "0.5" }, info()), { flag: "1", num: "3", pick: "a", slide: "0.5" });
  assert.equal(optionBody(specs, { flag: "", num: "", slide: "1" }, info()), undefined);
  // a name that is not a spec is never sent, whatever the form holds
  assert.equal(optionBody(specs, { other: "9" }, info({ options: opts("other") })), undefined);
});

test("pictures: one is `image`, several are `images` with their sides", () => {
  assert.deepEqual(pictureFields([pic()]), { image: pic().data });
  assert.deepEqual(pictureFields([pic("front"), pic("back")]), { images: [{ image: pic().data, side: "front" }, { image: pic().data, side: "back" }] });
});

test("the mesh: the file sent wins over one made here", () => {
  assert.deepEqual(meshFields({ mesh: "data:x", file: "a.glb" }), { mesh: "data:x" });
  assert.deepEqual(meshFields({ mesh: "", file: "a.glb" }), { file: "a.glb" });
  assert.deepEqual(meshFields({ mesh: "", file: "" }), {});
});

test("a make request carries only the fields its page says the model reads", () => {
  const f = { ...emptyMake(), pictures: [pic()], seed: 5, steps: 9, cfg: 2, faces: 1000, resolution: 512, textureSize: 512 };
  const b = makeBody(info(), f, { faces: true }, specs);
  assert.deepEqual(b, { response_format: "url", image: pic().data, seed: 5, faces: 1000 });
  const all = makeBody(info(), f, { texture: true, steps: true, cfg: true, resolution: true, faces: true, textureSize: true, background: true }, specs);
  assert.deepEqual([all.steps, all.cfg, all.resolution, all.faces, all.texture, all.texture_size, all.remove_background], [9, 2, 512, 1000, true, 512, true]);
});

test("texture follows the model's ability, and the texture size goes with it", () => {
  const f = { ...emptyMake(), pictures: [pic()], textureSize: 1024 };
  const use = { texture: true, textureSize: true };
  const shapeOnly = info({ abilities: { generate: true, texture: false, views: 1, rig: false, animate: false } });
  assert.equal(makeBody(shapeOnly, f, use, []).texture, false);
  assert.equal("texture_size" in makeBody(shapeOnly, f, use, []), false);
  assert.equal(makeBody(info(), { ...f, texture: false }, use, []).texture, false);
  assert.equal(makeBody(info(), f, use, []).texture_size, 1024);
});

test("a mesh is sent with a make request only when the page asks (painting, refining)", () => {
  const f = { ...emptyMake(), pictures: [pic()], file: "a.glb" };
  assert.equal("file" in makeBody(info(), f, {}, []), false);
  assert.equal(makeBody(info(), f, {}, [], true).file, "a.glb");
});

test("a rig request: the mesh, the motion trimmed, and only the fields the model reads", () => {
  const f = { ...emptyRig(), file: "r.glb", prompt: " waves ", seed: 3, steps: 20, cfg: 2, frames: 30, fps: 12 };
  assert.deepEqual(rigBody(info(), f, {}, []), { response_format: "url", file: "r.glb", seed: 3 });
  assert.deepEqual(rigBody(info(), f, { prompt: true, cfg: true, frames: true, fps: true }, []), { response_format: "url", file: "r.glb", seed: 3, prompt: "waves", cfg: 2, frames: 30, fps: 12 });
  assert.equal(rigBody(info(), f, { steps: true }, []).steps, 20);
});

test("what is missing is said in words, nothing when ready", () => {
  assert.match(missing({ mesh: "", file: "" }, { mesh: true }), /mesh/);
  assert.match(missing({ pictures: [], mesh: "", file: "" }, { picture: true }), /picture/);
  assert.match(missing({ mesh: "", file: "a.glb", prompt: "  " }, { mesh: true, prompt: true }), /motion/);
  assert.equal(missing({ pictures: [pic()], mesh: "", file: "a.glb", prompt: "x" }, { picture: true, mesh: true, prompt: true }), null);
});

test("resolutions stop at the one the card reaches", () => {
  assert.deepEqual(resolutionsUpTo([512, 1024], info({ defaults: { resolution: 512 } })), [512]);
  assert.deepEqual(resolutionsUpTo([512, 1024], info()), [512, 1024]);
});

test("the front door's file links become this server's own", () => {
  assert.equal(here("/v1/model3d/files/a.glb"), "internal_api/files/a.glb");
  assert.equal(here("https://box:8000/v1/model3d/files/a.png"), "internal_api/files/a.png");
  assert.equal(here("blob:x"), "blob:x");
  assert.equal(here("/other/x"), "other/x");
});

test("words", () => {
  assert.equal(kilo(1500), "2k");
  assert.equal(kilo(2_500_000), "2.5M");
  assert.equal(doneWords({ triangles: 10, wh: 0.5 }, 3.14), "done in 3.1 s · 10 triangles · 0.50 Wh");
  assert.equal(doneWords({ gaussians: 99 }, 1), "done in 1.0 s · 99 Gaussian splats");
});
