/** Hi3D: a coarse mesh and a picture of the same object in, a high-resolution geometry-only mesh out (it keeps the coarse mesh's
 *  structure and adds the detail the picture shows). Its controls only: the mesh and the picture, the resolution the card reaches,
 *  steps a pass, the triangle budget, Euler updates. No texture, no guidance. */
import { jsx } from "../jsx.js";
import { NumberField, SeedField, SelectField } from "../../../kit/Fields.js";
import { Check, MeshPick, Options, Pictures } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { resolutions, SPECS } from "../request.js";

const PHASES = [phase("image", "reading the picture"), phase("voxels", "the voxels"), phase("decode", "the fine structure"), phase("mesh", "extracting the mesh"),
                phase("finish", "cleaning up")];

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  const res = resolutions(page.info);
  return (
    <Shell page={page} title="Hi3D" what="refine a coarse mesh to match a picture" phases={PHASES}
           empty="nothing refined yet: a coarse mesh and a picture of the same object, then Refine"
           defaults={d ? [`${d.resolution}`, `${d.steps} steps a pass · ${d.faces} faces`] : ["—", ""]}
           go={{ label: "Refine", busy: "Refining…", icon: "&#xf0b0;", missing: missing(), run: go }}>
      <MeshPick page={page} label="the coarse mesh" hint="it must be the object in the picture, posed the same way: GLB or OBJ, or one made here" />
      <Pictures page={page} label="a picture of the same object" />
      <div class="row">
        <Check label="cut out the background" checked={f.removeBackground} onChange={(v) => page.set("removeBackground", v)} />
        <SeedField value={f.seed} onChange={(v) => page.set("seed", v)} />
        <SelectField label="resolution" value={f.resolution === null ? "" : String(f.resolution)}
                     title="512: one pass; 1024: two passes; 1536: three (slow, and only on a card with room)"
                     options={[["", `default (${d?.resolution ?? ""})`], ...res.map((r): [string, string] => [String(r), r === 1536 ? "1536 (three passes, slow)" : String(r)])]}
                     onChange={(v) => page.set("resolution", v === "" ? null : Number(v))} />
        <NumberField label="steps a pass" value={f.steps} nullable min={1} placeholder={String(d?.steps ?? "")} onChange={(v) => page.set("steps", v)} />
        <NumberField label="triangles" value={f.faces} nullable min={1000} step={1000} placeholder={String(d?.faces ?? "")} title="the final budget (1M at 512 and 1024, 2M at 1536)"
                     onChange={(v) => page.set("faces", v)} />
      </div>
      <Options page={page} specs={SPECS} />
    </Shell>
  );
}
