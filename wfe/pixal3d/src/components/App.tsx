/** Pixal3D: a picture to a textured mesh, TRELLIS.2 with pixel-aligned features: the picture is a camera view, so its field of view is a control (or MoGe-2's
 *  estimate). What the pictures are (one, a turnaround sheet, several views: with the card's multi-view flows), NAF's upsampler, the shape resolution the card has
 *  (and the 1536 cascade), the triangle budget, the texture size; steps and guidance, the cascade's token budget, remesh and the bake's push under Advanced. */
import { jsx } from "../jsx.js";
import { NumberField, SeedField, SelectField } from "../../../kit/Fields.js";
import { Section } from "../../../kit/Panel.js";
import { Check, Options, Pictures } from "../../../kit3d/Inputs.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page } from "../state.js";
import { maxPictures, modes, multiview, resolutions, SPECS } from "../request.js";
import type { Mode } from "../request.js";

const PHASES = [phase("image", "reading the picture"), phase("structure", "the sparse structure"), phase("shape", "the shape"), phase("texture", "the texture"),
                phase("decode", "decoding"), phase("mesh", "the mesh"), phase("bake", "baking the textures")];

const HINTS: Record<Mode, string> = {
  one: "the camera view the mesh is aligned to: a plain or transparent background; set its field of view below",
  sheet: "one picture of the object's turnaround, its panels side by side left to right (front first), the same size each",
  views: "a picture from each side, the front first; give each its side (left: the object's left side) or azimuths below",
};

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  const ab = page.info?.abilities;
  const res = resolutions(page.info);
  const mv = multiview(page.info);
  const mode: Mode = mv ? f.mode : "one";
  return (
    <Shell page={page} title="Pixal3D" what="a picture to a textured mesh" phases={PHASES} empty="nothing made yet: a picture of an object, then Make"
           defaults={d ? [`${d.resolution}`, `${d.steps} steps · cfg ${d.cfg} · ${d.faces} faces`] : ["—", ""]}
           go={{ label: "Make", busy: "Making…", icon: "&#xf1b2;", missing: missing(), run: go }}>
      {mv
        ? <div class="row">
            <SelectField label="the pictures" value={mode} title="one picture (Pixal3D's single-view flows), or the multi-view flows on a turnaround sheet or several views"
                         options={modes(page.info)} onChange={(v) => { page.set("mode", v as Mode); if (v !== "views") page.form.pictures = page.form.pictures.slice(0, 1); }} />
            {mode === "sheet" ? <NumberField label="panels" value={f.panels} min={2} max={8} step={1} title="how many views the sheet holds, side by side"
                                             onChange={(v) => page.set("panels", v ?? 4)} /> : null}
            {mode !== "one" ? <label attrs={{ title: "each view's azimuth in degrees, left to right (90: the object's left side); empty: the sides given, else evenly spaced" }}>azimuths
                                <input attrs={{ type: "text", placeholder: mode === "sheet" ? "0,90,180,270" : "from the sides" }} props={{ value: f.azimuths }}
                                       on={{ input: (e: Event) => page.set("azimuths", (e.target as HTMLInputElement).value) }} />
                              </label> : null}
          </div>
        : null}
      <Pictures page={page} max={maxPictures(page.info, f)} hint={HINTS[mode]} />
      <div class="row">
        {ab?.texture ? <Check label="textured" checked={f.texture} onChange={(v) => page.set("texture", v)} title="PBR textures; off: the shape alone" /> : null}
        <Check label="cut out the background" checked={f.removeBackground} onChange={(v) => page.set("removeBackground", v)} />
        <SeedField value={f.seed} onChange={(v) => page.set("seed", v)} />
        <SelectField label="shape resolution" value={f.resolution === null ? "" : String(f.resolution)} title="512: one pass; 1024: the cascade, finer; 1536: Pixal3D's 1536 cascade (slower, more memory)"
                     options={[["", `default (${d?.resolution ?? ""})`], ...res.map((r): [string, string] => [String(r), String(r)])]}
                     onChange={(v) => page.set("resolution", v === "" ? null : Number(v))} />
        <NumberField label="triangles" value={f.faces} nullable min={1000} step={1000} placeholder={String(d?.faces ?? "")} onChange={(v) => page.set("faces", v)} />
        {ab?.texture && f.texture ? <NumberField label="texture size" value={f.textureSize} nullable min={256} step={256} placeholder={String(d?.texture_size ?? "")}
                                                  onChange={(v) => page.set("textureSize", v)} /> : null}
      </div>
      <div class="row">
        <Check label="estimate the field of view (MoGe-2)" checked={f.autoFov} onChange={(v) => page.set("autoFov", v)}
               title="MoGe-2 estimates the picture's field of view (needs the card's MoGe-2 file; its weights are non-commercial, CC BY-NC-SA 4.0)" />
      </div>
      {f.autoFov ? <Options page={page} specs={SPECS.slice(1, 2)} /> : <Options page={page} specs={SPECS.slice(0, 2)} />}
      <Section page={page} id="advanced" title="Advanced">
        <div class="row">
          <NumberField label="steps" value={f.steps} nullable min={1} placeholder={String(d?.steps ?? "")} onChange={(v) => page.set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} nullable min={0} step={0.1} placeholder={String(d?.cfg ?? "")} onChange={(v) => page.set("cfg", v)} />
        </div>
        <Options page={page} specs={SPECS.slice(2)} />
      </Section>
    </Shell>
  );
}
