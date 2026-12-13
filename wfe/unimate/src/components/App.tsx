/** UniMate: the skeleton of a rigged mesh set in motion by a sentence (60 frames as glTF skeletal animation). Its controls only: the
 *  rigged mesh (rig one first), the motion, frames and speed, guidance, which way the rig faces and how its joints are named. It has
 *  no steps. Weights are non-commercial (CC BY-NC 4.0). */
import { jsx } from "../jsx.js";
import { NumberField, SeedField } from "../../../kit/Fields.js";
import { Section } from "../../../kit/Panel.js";
import { MeshPick, Options } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { SPECS } from "../request.js";

const PHASES = [phase("encode", "reading the skeleton"), phase("motion", "denoising the motion"), phase("decode", "writing the animation")];

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  return (
    <Shell page={page} title="UniMate" what="a rigged mesh's skeleton set in motion by a sentence" phases={PHASES}
           empty="nothing animated yet: a rigged mesh and the motion in words, then Animate"
           defaults={d ? [`${d.frames} frames`, `cfg ${d.cfg} · ${d.fps} fps`] : ["—", ""]}
           go={{ label: "Animate", busy: "Animating…", icon: "&#xf04b;", missing: missing(), run: go }}>
      <MeshPick page={page} label="the rigged mesh" hint="a GLB with skin weights (rig one with UniRig, RigNet or SkinTokens), or one made here" none="…or a rigged one made here"
                only={(m) => !!m.rigged && !m.animated} />
      <div class="lab">the motion</div>
      <input attrs={{ type: "text", placeholder: "a person waving hello" }} props={{ value: f.prompt }}
             on={{ input: (e: Event) => page.set("prompt", (e.target as HTMLInputElement).value) }} />
      <div class="row">
        <SeedField value={f.seed} onChange={(v) => page.set("seed", v)} />
        <NumberField label="frames" value={f.frames} nullable min={2} max={600} placeholder={String(d?.frames ?? "")} title="the model makes 60; they are resampled to this many"
                     onChange={(v) => page.set("frames", v)} />
        <NumberField label="fps" value={f.fps} nullable min={1} max={120} placeholder={String(d?.fps ?? "")} onChange={(v) => page.set("fps", v)} />
        <NumberField label="guidance (cfg)" value={f.cfg} nullable min={0} step={0.1} placeholder={String(d?.cfg ?? "")} onChange={(v) => page.set("cfg", v)} />
      </div>
      <Section page={page} id="advanced" title="Advanced">
        <Options page={page} specs={SPECS} />
      </Section>
    </Shell>
  );
}
