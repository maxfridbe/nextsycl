import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/direct3d/src/", import.meta.url);
const { body, problem, emptyForm } = await import(new URL("request.js", root));
const info = {
  model: "direct3d-v3-1.1",
  defaults: { resolution: 1024, faces: 2000000, texture_size: 2048 },
  abilities: { generate: true, refine: true, texture: true, views: 3 },
  options: ["mode", "clamp-min", "clamp-max", "vecshape-cells", "vecshape-steps", "vecshape-latents", "vecshape-cfg", "steps-512", "steps-1024", "steps-1536", "cfg-512", "cfg-1024", "max-tokens", "mc-threshold",
            "time-shift", "no-simplify", "texture-steps", "texture-cfg", "texture-time-shift"].map(name => ({ name, value: "", help: "" })),
};
const rgb = { name: "source.png", data: "data:image/png;base64,AA==", side: "front" };
const guide = { pictures: [{ name: "clay.png", data: "data:image/png;base64,AQ==", side: "front" }] };
const form = (changes = {}) => ({ ...emptyForm(), pictures: [rgb], ...changes });

test("an RGB image alone uses VecShape and a geometry-only cascade", () => {
  assert.match(problem(info, emptyForm()), /picture/);
  assert.equal(problem(info,form()), null);
  assert.deepEqual(body(info,form()), { response_format: "url", image: rgb.data, seed:2026, texture: false, remove_background: true, options: {mode:"cascade"} });
});

test("refinement keeps the RGB and guide in order, limits overrides to active stages and ignores disabled texture fields", () => {
  const f = form({ guide, mesh: "data:application/octet-stream;base64,AA==", file: "old.glb", resolution: 1024, steps: 9, cfg: 0,
    seed: 2026, faces: 200000, removeBackground: false, textureSize: 4096, options: {
      "steps-512": "7", "cfg-1024": "3", "steps-1536": "2", "max-tokens": "81000", "time-shift": "1.2", "mc-threshold": "-0.02",
      "texture-steps": "15", unknown: "foo", mode: "texture",
    } });
  assert.deepEqual(body(info,f), {
    response_format: "url", images: [{image:rgb.data,side:"front"},{image:guide.pictures[0].data,side:"front"}],
    mesh: f.mesh, seed: 2026, texture: false, steps:9, cfg:0, resolution:1024, faces:200000, remove_background:false,
    options: { mode:"cascade", "steps-512":"7", "cfg-1024":"3", "max-tokens":"81000", "time-shift":"1.2", "mc-threshold":"-0.02" },
  });
});

test("a single stage with albedo sends only its settings, supports odd sizes and keeps all triangles", () => {
  const b = body(info,form({ mode:"single", file:"a.glb", texture:true, textureSize:3073, resolution:1536, faces:60000,
    options:{ "steps-512":"9", "steps-1024":"12", "steps-1536":"8", "no-simplify":"1", "texture-cfg":"0" } }));
  assert.deepEqual(b.options,{ mode:"single", "steps-1536":"8", "no-simplify":"1", "texture-cfg":"0" });
  assert.equal(b.texture_size,3073);
  assert.equal(b.texture,true);
  assert.equal(b.file,"a.glb");
  assert.ok(!("faces" in b));
});

test("texture-only needs a mesh and uses only RGB and albedo settings", () => {
  const f = form({ mode:"texture", guide, steps:10, cfg:3, resolution:1536, faces:60000, textureSize:4096,
    options:{ "max-tokens":"10000", "texture-steps":"15", "texture-cfg":"2", "texture-time-shift":"1.5", "cfg-512":"1" } });
  assert.match(problem(info,f),/mesh/);
  f.file = "final.glb";
  assert.equal(problem(info,f),null);
  assert.deepEqual(body(info,f),{ response_format:"url", file:"final.glb", image:rgb.data, seed:2026, texture:true, texture_size:4096,
    remove_background:true, options:{ mode:"texture", "texture-steps":"15", "texture-cfg":"2", "texture-time-shift":"1.5" } });
});

test("a geometry-only checkpoint cannot inherit unavailable controls or a stale texture mode", () => {
  const limited = { ...info, abilities: { generate:false, refine:true, texture:false, views:1 }, options:[] };
  const f = form({mode:"texture", texture:true, textureSize:2048, guide, options:{"no-simplify":"1"}, faces:30000});
  assert.match(problem(limited,f),/mesh/);
  f.file="a.glb";
  assert.deepEqual(body(limited,f),{ response_format:"url", file:"a.glb", image:rgb.data, seed:2026, texture:false, faces:30000, remove_background:true });
});

test("validate active integer controls before generation", () => {
  for (const v of [2047,4097,3072.5]) assert.match(problem(info,form({texture:true,textureSize:v})),/texture size/);
  for (const v of [2048,4096]) assert.equal(problem(info,form({texture:true,textureSize:v})),null);
  assert.match(problem(info,form({steps:1.1})),/step/);
  assert.match(problem(info,form({options:{"steps-512":"1.1"}})),/512/);
  assert.match(problem(info,form({faces:9999})),/triangle/);
  assert.match(problem(info,form({seed:-1})),/seed/);
});

test("private image and mesh data are transient, sampling settings survive", async () => {
  const store = new Map();
  globalThis.localStorage = { setItem:(k,v)=>store.set(k,v), getItem:k=>store.get(k) ?? null };
  globalThis.document = { getElementById:()=>null, baseURI:"http://localhost/" };
  const { page } = await import(new URL("state.js",root));
  page.form = form({guide,mesh:"raw-data",meshName:"scene.ply",file:"scene.glb",seed:12});
  page.saveForm();
  const settings = JSON.parse(store.get("nsdirect3d.form"));
  assert.equal(settings.seed,12);
  for (const k of ["pictures","mesh","meshName","file","guide","albedo"]) assert.ok(!(k in settings),k);
});

test("the third reference overrides only albedo, with or without a separate guide", () => {
  const albedo = { pictures: [{ name:"color.png", data:"data:image/png;base64,Ag==", side:"front" }] };
  const f = form({ albedo, texture:true });
  assert.deepEqual(body(info,f).images.map(p=>p.image),[rgb.data,rgb.data,albedo.pictures[0].data]);
  assert.deepEqual(body(info,{...f,guide}).images.map(p=>p.image),[rgb.data,guide.pictures[0].data,albedo.pictures[0].data]);
  assert.equal(body(info,{...f,texture:false}).image,rgb.data);
});

test("a slow local read cannot replace a more recent saved mesh selection", async () => {
  const { page, selectMesh, upload } = await import(new URL("state.js",root));
  let complete;
  globalThis.FileReader = class {
    readAsDataURL() { complete = () => {this.result = "old mesh"; this.onload();}; }
  };
  const pending = upload({files:[{name:"old.ply"}]});
  selectMesh("new.glb");
  complete();
  await pending;
  assert.equal(page.form.file,"new.glb");
  assert.equal(page.form.mesh,"");
});

test("use VecShape settings only for image input, check SDF clamp order, support an albedo-only bundle", () => {
  const f = form({options:{"vecshape-cells":"192","vecshape-latents":"1024", "vecshape-steps":"25", "clamp-min":"-0.5", "clamp-max":"0.8"}});
  assert.equal(body(info,f).options["vecshape-cells"],"192");
  assert.equal(body(info,f).options["vecshape-latents"],"1024");
  f.file = "shape.glb";
  assert.deepEqual(body(info,f).options,{mode:"cascade", "clamp-min":"-0.5", "clamp-max":"0.8"});
  f.options["clamp-min"] = "1";
  assert.match(problem(info,f), /minimum/);
  const paint = {...info, abilities:{ generate:false, refine:false, texture:true, views:3 }};
  assert.equal(problem(paint,f),null);
  assert.deepEqual(body(paint,f).options,{mode:"texture"});
  assert.equal(body(paint,f).texture,true);
});

test("only a registered editor can replace a guide and only during geometry", () => {
  const editor = { ...info, options: [...info.options, {name:"enhance"}] };
  const f = form({ guide, options:{enhance:"normal"} });
  assert.equal(body(editor, f).options.enhance, "normal");
  assert.equal(body(info, f).options?.enhance, undefined);
  assert.equal(body(editor, {...f,mode:"texture"}).options?.enhance, undefined);
});
