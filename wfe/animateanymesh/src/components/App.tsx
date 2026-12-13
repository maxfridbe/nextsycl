/** AnimateAnyMesh: any mesh, no skeleton, set in motion by a sentence - morph targets on its own vertices, its UVs and textures
 *  kept. Its controls only: the mesh, the motion, frames and speed, steps and guidance, the trajectory tokens. */
import { jsx } from "../jsx.js";
import { NumberField, SeedField } from "../../../kit/Fields.js";
import { Section } from "../../../kit/Panel.js";
import { MeshPick, Options } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { SPECS } from "../request.js";

const PHASES = [phase("encode", "encoding the mesh"), phase("motion", "denoising the motion"), phase("decode", "decoding the frames")];

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  return (
    <Shell page={page} title="AnimateAnyMesh" what="set any mesh in motion with a sentence" phases={PHASES}
           empty="nothing animated yet: a mesh and the motion in words, then Animate"
           defaults={d ? [`${d.steps} steps`, `cfg ${d.cfg} · ${d.frames} frames · ${d.fps} fps`] : ["—", ""]}
           go={{ label: "Animate", busy: "Animating…", icon: "&#xf04b;", missing: missing(), run: go }}>
      <MeshPick page={page} label="the mesh" hint="any mesh, no skeleton needed: GLB or OBJ, or one made here" only={(m) => !m.animated} />
      <div class="lab">the motion</div>
      <input attrs={{ type: "text", placeholder: "a dragon flapping its wings" }} props={{ value: f.prompt }}
             on={{ input: (e: Event) => page.set("prompt", (e.target as HTMLInputElement).value) }} />
      <div class="row">
        <SeedField value={f.seed} onChange={(v) => page.set("seed", v)} />
        <NumberField label="frames" value={f.frames} nullable min={2} max={240} placeholder={String(d?.frames ?? "")} title="the model makes 16; they are resampled to this many"
                     onChange={(v) => page.set("frames", v)} />
        <NumberField label="fps" value={f.fps} nullable min={1} max={120} placeholder={String(d?.fps ?? "")} onChange={(v) => page.set("fps", v)} />
      </div>
      <Section page={page} id="advanced" title="Advanced">
        <div class="row">
          <NumberField label="steps" value={f.steps} nullable min={1} max={1000} placeholder={String(d?.steps ?? "")} onChange={(v) => page.set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} nullable min={0} step={0.1} placeholder={String(d?.cfg ?? "")} onChange={(v) => page.set("cfg", v)} />
        </div>
        <Options page={page} specs={SPECS} />
      </Section>
    </Shell>
  );
}
