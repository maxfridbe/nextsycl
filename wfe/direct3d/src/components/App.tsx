/** Direct3D-V3. Keep the original image separate from the optional geometry
 *  reference so switching to an albedo-only pass cannot use the normal map. */
import { jsx } from "../jsx.js";
import { NumberField, SeedField, SelectField } from "../../../kit/Fields.js";
import { Section } from "../../../kit/Panel.js";
import { Check, Options, Pictures } from "../../../kit3d/Inputs.js";
import { baseName, kilo } from "../../../kit3d/fmt.js";
import { phase, Shell } from "../../../kit3d/Shell.js";
import { go, missing, page, selectMesh, upload } from "../state.js";
import { controls, RESOLUTIONS, stageSpecs } from "../request.js";
import type { Mode } from "../request.js";

const PHASES = [
  phase("enhance", "generating the reference with Qwen"), phase("vecshape", "building the coarse mesh"), phase("voxels", "voxelizing"), phase("image", "encoding the reference"),
  phase("shape", "refining the surface"), phase("mesh", "extracting the mesh"), phase("texture", "sampling albedo"), phase("bake", "baking the texture"),
];

// This picker accepts PLY triangle meshes too. Never offer Gaussian splats.
function MeshInput({ geometry }: { geometry: boolean }) {
  const f = page.form;
  const optional = geometry && !!page.info?.abilities?.generate;
  const meshes = page.meshes.filter(m => m.kind !== "splats" && m.url.endsWith(".glb"));
  const title = geometry ? "Aligned coarse mesh" : "Final mesh";
  return (
    <div class="direct-mesh meshpick">
      <div class="lab">{title}{optional ? " (optional)" : ""}<span class="hint">GLB, OBJ or PLY</span></div>
      <div class="row">
        <input attrs={{ type: "file", "aria-label": title, accept: ".glb,.obj,.ply,model/gltf-binary" }}
               on={{ change: (e: Event) => void upload(e.target as HTMLInputElement) }} />
        {meshes.length ? <select attrs={{ "aria-label": "Use a saved mesh" }} on={{ change: (e: Event) => selectMesh((e.target as HTMLSelectElement).value) }}>
          <option attrs={{ value: "" }} props={{ selected: !f.file }}>Choose a saved mesh</option>
          {meshes.map(m => {
            const name = baseName(m.url, "");
            return <option attrs={{ value: name }} props={{ selected: f.file === name }}>{name}{m.triangles ? ` · ${kilo(m.triangles)} triangles` : ""}</option>;
          })}
        </select> : null}
        {f.meshName ? <span class="hint">{f.meshName}</span> : null}
        {f.mesh || f.file ? <button type="button" class="tbtn" on={{ click: () => selectMesh("") }}>Clear mesh</button> : null}
      </div>
      <div class="hint">{optional && !f.file && !f.mesh ? "VecShape will build a coarse mesh from the RGB image." :
        geometry ? "Match the view and pose of the reference image." : "Albedo baking keeps the original shape."}</div>
    </div>
  );
}

export function App() {
  const f = page.form;
  const d = page.info?.defaults;
  const { mode, modes, geometry, texture, guide, customRgb, stages, shape, albedo, faces } = controls(page.info, f);
  const vecshape = !!page.info?.abilities?.generate && geometry && !f.file && !f.mesh;
  const label = !geometry ? "Bake albedo" : vecshape ? "Generate" : "Refine";
  const phases = PHASES.filter(({id}) => {
    if (id === page.progress?.phase || id === "image") return true;
    if (id === "vecshape") return vecshape;
    return id === "texture" || id === "bake" ? texture : geometry;
  });
  const albedoPage = { form: f.albedo, info: page.info, render: () => page.render() };
  const refPage = { form: f.guide, info: page.info, render: () => page.render() };
  return (
    <Shell page={page} title="Direct3D-V3" what={geometry ? "a detailed mesh from a reference image" : "a textured GLB from an existing mesh"}
           phases={phases} empty="Your result will appear here. Drag to rotate and scroll to zoom."
           defaults={d ? geometry ? [`${d.resolution} voxels`, `${kilo(d.faces)} triangles`] : [`${d.texture_size} px`, "Albedo texture"] : ["—", ""]}
           go={{ label, busy: geometry ? "Generating…" : "Baking…", icon: "&#xf1b2;", missing: missing(), run: go }}>
      <div class="row">
        {modes.length > 1 ? <SelectField label="Workflow" value={mode} options={modes} onChange={v => page.set("mode", v as Mode)} /> : null}
        {geometry ? <SelectField label="Final resolution" value={f.resolution === null ? "" : String(f.resolution)}
                     options={[["", `Default (${d?.resolution ?? "…"})`], ...RESOLUTIONS.map((r): [string,string] => [String(r),String(r)])]}
                     onChange={v => page.set("resolution", v === "" ? null : Number(v))} /> : null}
        {geometry ? <span class="hint">{`Stages  ${stages.join(" → ")}`}</span> : null}
      </div>
      <div class="direct-references">
        <Pictures page={page} max={1} label="Original RGB image" hint="Use one object on a transparent or plain background." />
        {guide ? <Pictures page={refPage} max={1} label="Normal map or clay render (optional)" hint="Match the RGB image’s view, silhouette and proportions." /> : null}
        {customRgb ? <Pictures page={albedoPage} max={1} label="Albedo reference (optional)" hint="Leave empty to use the original RGB image." /> : null}
      </div>
      <MeshInput geometry={geometry} />
      <div class="row">
        <SeedField value={f.seed} onChange={v => page.set("seed", v)} />
        <Check label="Cut out the background" checked={f.removeBackground} onChange={v => page.set("removeBackground", v)} />
        {faces ? <NumberField label="Triangle budget" value={f.faces} nullable min={10000} step={1000} placeholder={String(d?.faces ?? "")}
                              onChange={v => page.set("faces", v)} /> : null}
        {geometry && page.info?.abilities?.texture ? <Check label="Bake albedo" checked={f.texture} onChange={v => page.set("texture", v)} /> : null}
        {texture ? <NumberField label="Texture size (px)" value={f.textureSize} nullable min={2048} max={4096} placeholder={String(d?.texture_size || 2048)}
                                onChange={v => page.set("textureSize", v)} /> : null}
      </div>
      <Section page={page} id="advanced" title="Sampling and quality">
        {geometry ? <div>
          <div class="row">
            <NumberField label="Steps per stage" value={f.steps} nullable min={1} max={1000} placeholder={String(d?.steps ?? "")} onChange={v => page.set("steps",v)} />
            <NumberField label="Guidance per stage" value={f.cfg} nullable min={0} step={0.1} placeholder={String(d?.cfg ?? "")} onChange={v => page.set("cfg",v)} />
          </div>
          <Options page={page} specs={shape} />
          <div class="hint">Per-stage settings override shared values. Lower the token budget to use less memory at the cost of fine detail.</div>
          <div class="direct-stage">{stages.map(r => <Options page={page} specs={stageSpecs(r)} />)}</div>
        </div> : null}
        {texture ? <Options page={page} specs={albedo} /> : null}
      </Section>
    </Shell>
  );
}
