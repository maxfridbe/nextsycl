/** Hunyuan3D 2.1 paint: PBR textures (base colour and metallic-roughness) for a mesh you give it, from a picture of the object. It
 *  makes no shape. Its controls only: the mesh and the picture, the texture size, the triangle budget the mesh is cut to first, the
 *  paint steps. */
import { jsx } from "../jsx.js";
import { NumberField, SeedField } from "../../../kit/Fields.js";
import { MeshPick, Options, Pictures } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { SPECS } from "../request.js";

const PHASES = [phase("views", "the paint views"), phase("texture", "painting the views"), phase("decode", "decoding the views"), phase("bake", "baking the textures")];

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  return (
    <Shell page={page} title="Hunyuan3D 2.1 paint" what="PBR textures for a mesh, from a picture" phases={PHASES}
           empty="nothing painted yet: a mesh and a picture of the object, then Paint"
           defaults={d ? [`${d.texture_size} px`, `${d.steps} paint steps · ${d.faces} faces`] : ["—", ""]}
           go={{ label: "Paint", busy: "Painting…", icon: "&#xf1fc;", missing: missing(), run: go }}>
      <MeshPick page={page} label="the mesh to paint" hint="GLB or OBJ, or one made here (any model's)" />
      <Pictures page={page} label="what to paint it like" hint="a picture of the object, seen from the front" />
      <div class="row">
        <SeedField value={f.seed} onChange={(v) => page.set("seed", v)} />
        <NumberField label="texture size" value={f.textureSize} nullable min={256} max={8192} step={256} placeholder={String(d?.texture_size ?? "")}
                     onChange={(v) => page.set("textureSize", v)} />
        <NumberField label="triangles" value={f.faces} nullable min={1000} step={1000} title="the mesh is decimated to this before it is painted"
                     placeholder={String(d?.faces ?? "")} onChange={(v) => page.set("faces", v)} />
      </div>
      <Options page={page} specs={SPECS} />
    </Shell>
  );
}
