/** SkinTokens (TokenRig): a skeleton and skin weights for any mesh, written as one token sequence. Its controls only: the mesh, the
 *  seed, the decoder's beams and where the skin tokens end. */
import { jsx } from "../jsx.js";
import { SeedField } from "../../../kit/Fields.js";
import { MeshPick, Options } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { SPECS } from "../request.js";

const PHASES = [phase("skeleton", "the skeleton"), phase("skin", "the skin weights")];

export function App() {
  const f = page.form;
  return (
    <Shell page={page} title="SkinTokens" what="a skeleton and skin weights as one token sequence" phases={PHASES} empty="nothing rigged yet: a mesh, then Rig"
           defaults={["10 beams", "sampled; 1 beam is greedy"]}
           go={{ label: "Rig", busy: "Rigging…", icon: "&#xf0c1;", missing: missing(), run: go }}>
      <MeshPick page={page} label="the mesh to rig" hint="any mesh: GLB or OBJ, or one made here" only={(m) => !m.rigged} />
      <div class="row"><SeedField value={f.seed} onChange={(v) => page.set("seed", v)} /></div>
      <Options page={page} specs={SPECS} />
    </Shell>
  );
}
