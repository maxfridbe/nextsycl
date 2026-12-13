/** Hunyuan3D (2.1, 2mini-turbo): a mesh from a picture - and, on 2.1 with its paint model, PBR textures on it, or a mesh you give
 *  painted from the picture. Its controls only: the grid resolution, triangle budget, steps and guidance; the shape's tokens and
 *  decode under Advanced; the texture's size and steps only while a texture is painted. */
import { jsx } from "../jsx.js";
import { NumberField, SeedField } from "../../../kit/Fields.js";
import { Section } from "../../../kit/Panel.js";
import { Check, MeshPick, Options, Pictures } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { modeOf, specsFor } from "../request.js";

const MAKE = [phase("image", "reading the picture"), phase("shape", "the shape"), phase("decode", "decoding the grid"), phase("mesh", "the mesh"),
              phase("views", "the paint views"), phase("texture", "painting"), phase("bake", "baking the textures")];
const PAINT = [phase("views", "the paint views"), phase("texture", "painting"), phase("decode", "decoding the views"), phase("bake", "baking the textures")];

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  const ab = page.info?.abilities;
  const paint = modeOf(page.info, f) === "paint";
  const textured = paint || (!!ab?.texture && f.texture);
  return (
    <Shell page={page} title="Hunyuan3D" what={ab?.texture ? "a picture to a textured mesh, or paint a mesh" : "a picture to a mesh (shape only)"} phases={paint ? PAINT : MAKE}
           empty="nothing made yet: a picture of an object, then Make"
           defaults={d ? [`${d.steps} steps`, `cfg ${d.cfg} · grid ${d.resolution} · ${d.faces} faces`] : ["—", ""]}
           go={{ label: paint ? "Paint" : "Make", busy: paint ? "Painting…" : "Making…", icon: "&#xf1b2;", missing: missing(), run: go }}>
      {ab?.texture
        ? <div class="tabs">
            <span class={{ tab: true, on: !paint }} on={{ click: () => page.set("mode", "make") }}>make from a picture</span>
            <span class={{ tab: true, on: paint }} on={{ click: () => page.set("mode", "paint") }}>paint a mesh</span>
          </div>
        : null}
      {paint ? <MeshPick page={page} label="the mesh to paint" /> : null}
      <Pictures page={page} {...(paint ? { label: "what to paint it like", hint: "a picture of the object, seen from the front" } : {})} />
      <div class="row">
        {!paint && ab?.texture ? <Check label="textured" checked={f.texture} onChange={(v) => page.set("texture", v)} title="PBR textures from the paint model; off: the shape alone" /> : null}
        {!paint ? <Check label="cut out the background" checked={f.removeBackground} onChange={(v) => page.set("removeBackground", v)} /> : null}
        <SeedField value={f.seed} onChange={(v) => page.set("seed", v)} />
        <NumberField label="triangles" value={f.faces} nullable min={1000} step={1000} placeholder={String(d?.faces ?? "")} onChange={(v) => page.set("faces", v)} />
        {textured ? <NumberField label="texture size" value={f.textureSize} nullable min={256} max={8192} step={256} placeholder={String(d?.texture_size ?? "")}
                                 onChange={(v) => page.set("textureSize", v)} /> : null}
      </div>
      <Section page={page} id="advanced" title="Advanced">
        {!paint
          ? <div class="row">
              <NumberField label="steps" value={f.steps} nullable min={1} placeholder={String(d?.steps ?? "")} onChange={(v) => page.set("steps", v)} />
              <NumberField label="guidance (cfg)" value={f.cfg} nullable min={0} step={0.1} placeholder={String(d?.cfg ?? "")} onChange={(v) => page.set("cfg", v)} />
              <NumberField label="grid resolution" value={f.resolution} nullable min={16} max={1024} placeholder={String(d?.resolution ?? "")} title="16 to 1024: the marching-cubes grid"
                           onChange={(v) => page.set("resolution", v)} />
            </div>
          : null}
        <Options page={page} specs={specsFor(page.info, f)} />
      </Section>
    </Shell>
  );
}
