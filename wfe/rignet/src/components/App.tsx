/** RigNet: a skeleton and skin weights for a character mesh (the bones show over the result). Its controls only: the mesh and
 *  the seed, and the three knobs the authors tune per model - the triangles it is cut to, the joints' bandwidth and density cut. */
import { jsx } from "../jsx.js";
import { SeedField } from "../../../kit/Fields.js";
import { MeshPick, Options } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { SPECS } from "../request.js";

const PHASES = [phase("mesh", "preparing the mesh"), phase("skeleton", "the skeleton"), phase("skin", "the skin weights")];

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  return (
    <Shell page={page} title="RigNet" what="a skeleton and skin weights for a mesh" phases={PHASES} empty="nothing rigged yet: a character mesh, then Rig"
           defaults={d ? [`${d.faces}`, "triangles before rigging"] : ["—", ""]}
           go={{ label: "Rig", busy: "Rigging…", icon: "&#xf0c1;", missing: missing(), run: go }}>
      <MeshPick page={page} label="the mesh to rig" hint="a character: GLB or OBJ, or one made here" only={(m) => !m.rigged} />
      <div class="row"><SeedField value={f.seed} onChange={(v) => page.set("seed", v)} /></div>
      <Options page={page} specs={SPECS} />
    </Shell>
  );
}
