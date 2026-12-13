/** Budget3D-Idol: a picture of an object to 3D Gaussian splats (a PLY, shown from the camera the picture was seen from). Its controls
 *  only: the token budget (faster, coarser), the number of Gaussians, how the picture is cropped; steps, and guidance only on the
 *  card that has some. No triangles, texture or resolution. */
import { jsx } from "../jsx.js";
import { NumberField, SeedField } from "../../../kit/Fields.js";
import { Section } from "../../../kit/Panel.js";
import { Check, Options, Pictures } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { guided, SPECS } from "../request.js";
import type { Made } from "../../../kit3d/types.js";

const PHASES = [phase("image", "reading the picture"), phase("denoise", "denoising the latent"), phase("decode", "decoding the Gaussians")];

/** a result's own settings: the budget and the Gaussians asked for */
const detail = (m: Made): string => {
  const o = m.options ?? {};
  return [o["budget"] !== undefined ? `budget ${Math.round(Number(o["budget"]) * 100)} %` : "", o["gaussians"] !== undefined ? `${o["gaussians"]} requested` : "",
          o["mode"] !== undefined ? String(o["mode"]) : ""].filter(Boolean).join(" · ");
};

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  return (
    <Shell page={page} title="Budget3D-Idol" what="a picture to 3D Gaussian splats" phases={PHASES} empty="nothing made yet: a picture of an object, then Make" detail={detail}
           defaults={d ? [`${d.steps} steps`, guided(page.info) ? `cfg ${d.cfg}` : "unguided"] : ["—", ""]}
           go={{ label: "Make splats", busy: "Making…", icon: "&#xf1b2;", missing: missing(), run: go }}>
      <Pictures page={page} />
      <div class="row">
        <Check label="cut out the background" checked={f.removeBackground} onChange={(v) => page.set("removeBackground", v)} />
        <SeedField value={f.seed} onChange={(v) => page.set("seed", v)} />
      </div>
      <Options page={page} specs={SPECS.slice(0, 2)} />
      <Section page={page} id="advanced" title="Advanced">
        <div class="row">
          <NumberField label="steps" value={f.steps} nullable min={1} placeholder={String(d?.steps ?? "")} onChange={(v) => page.set("steps", v)} />
          {guided(page.info)
            ? <NumberField label="guidance (cfg)" value={f.cfg} nullable min={0} step={0.1} placeholder={String(d?.cfg ?? "")} onChange={(v) => page.set("cfg", v)} />
            : null}
        </div>
        <Options page={page} specs={SPECS.slice(2)} />
      </Section>
    </Shell>
  );
}
