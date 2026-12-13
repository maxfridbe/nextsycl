/** Pixal3D: a picture to a textured mesh, TRELLIS.2 with pixel-aligned features: the picture is a camera view, so its field of view is a control. The shape
 *  resolution the card has, the triangle budget, the texture size; steps and guidance, the cascade's token budget, remesh and the
 *  bake's push under Advanced. */
import { jsx } from "../jsx.js";
import { NumberField, SeedField, SelectField } from "../../../kit/Fields.js";
import { Section } from "../../../kit/Panel.js";
import { Check, Options, Pictures } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { resolutions, SPECS } from "../request.js";

const PHASES = [phase("image", "reading the picture"), phase("structure", "the sparse structure"), phase("shape", "the shape"), phase("texture", "the texture"),
                phase("decode", "decoding"), phase("mesh", "the mesh"), phase("bake", "baking the textures")];

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  const ab = page.info?.abilities;
  const res = resolutions(page.info);
  return (
    <Shell page={page} title="Pixal3D" what="a picture to a textured mesh" phases={PHASES} empty="nothing made yet: a picture of an object, then Make"
           defaults={d ? [`${d.resolution}`, `${d.steps} steps · cfg ${d.cfg} · ${d.faces} faces`] : ["—", ""]}
           go={{ label: "Make", busy: "Making…", icon: "&#xf1b2;", missing: missing(), run: go }}>
      <Pictures page={page} hint="the camera view the mesh is aligned to: a plain or transparent background; set its field of view below" />
      <div class="row">
        {ab?.texture ? <Check label="textured" checked={f.texture} onChange={(v) => page.set("texture", v)} title="PBR textures; off: the shape alone" /> : null}
        <Check label="cut out the background" checked={f.removeBackground} onChange={(v) => page.set("removeBackground", v)} />
        <SeedField value={f.seed} onChange={(v) => page.set("seed", v)} />
        <SelectField label="shape resolution" value={f.resolution === null ? "" : String(f.resolution)} title="512: one pass; 1024: the cascade, finer"
                     options={[["", `default (${d?.resolution ?? ""})`], ...res.map((r): [string, string] => [String(r), String(r)])]}
                     onChange={(v) => page.set("resolution", v === "" ? null : Number(v))} />
        <NumberField label="triangles" value={f.faces} nullable min={1000} step={1000} placeholder={String(d?.faces ?? "")} onChange={(v) => page.set("faces", v)} />
        {ab?.texture && f.texture ? <NumberField label="texture size" value={f.textureSize} nullable min={256} step={256} placeholder={String(d?.texture_size ?? "")}
                                                  onChange={(v) => page.set("textureSize", v)} /> : null}
      </div>
      <Options page={page} specs={SPECS.slice(0, 1)} />
      <Section page={page} id="advanced" title="Advanced">
        <div class="row">
          <NumberField label="steps" value={f.steps} nullable min={1} placeholder={String(d?.steps ?? "")} onChange={(v) => page.set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} nullable min={0} step={0.1} placeholder={String(d?.cfg ?? "")} onChange={(v) => page.set("cfg", v)} />
        </div>
        <Options page={page} specs={SPECS.slice(1)} />
      </Section>
    </Shell>
  );
}
