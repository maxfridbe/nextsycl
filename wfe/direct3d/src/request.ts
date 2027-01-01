/** Direct3D-V3 shares the generate endpoint. Image order matters. The color
 *  reference also drives VecShape, while a second image only guides geometry. */
import { emptyMake, makeBody, missing, visibleOptions } from "../../kit3d/request.js";
import type { MakeFields, OptSpec } from "../../kit3d/request.js";
import type { Info, Pic } from "../../kit3d/types.js";

export type Mode = "cascade" | "single" | "texture";
export interface Form extends MakeFields {
  mode: Mode;
  guide: { pictures: Pic[] };
  albedo: { pictures: Pic[] };
}
export const emptyForm = (): Form => ({ ...emptyMake(), seed: 2026, texture: false, mode: "cascade", guide: { pictures: [] }, albedo: { pictures: [] } });
export const RESOLUTIONS = [512, 1024, 1536];

const VECSHAPE: OptSpec[] = [
  { name: "vecshape-cells", label: "VecShape grid cells per axis", kind: "number", min: 64, max: 512, placeholder: "160" },
  { name: "vecshape-steps", label: "VecShape steps", kind: "number", min: 1, max: 1000, placeholder: "50" },
  { name: "vecshape-cfg", label: "VecShape guidance", kind: "number", step: "any", placeholder: "5" },
  { name: "vecshape-latents", label: "VecShape latents", kind: "number", min: 1, max: 16384, placeholder: "4096" },
];
const GEOMETRY: OptSpec[] = [
  { name: "enhance", label: "Qwen research editor", kind: "choice", choices: [["off", "Use the supplied reference"], ["normal", "Generate a normal map"], ["clay", "Generate white clay"]] },
  { name: "max-tokens", label: "token budget per stage", kind: "number", min: 1, placeholder: "180000" },
  { name: "time-shift", label: "geometry time shift", kind: "number", min: 0.0001, step: "any", placeholder: "1" },
  { name: "mc-threshold", label: "surface threshold", kind: "number", step: "any" },
  { name: "clamp-min", label: "SDF minimum", kind: "number", step: "any", placeholder: "-1" },
  { name: "clamp-max", label: "SDF maximum", kind: "number", step: "any", placeholder: "1" },
  { name: "no-simplify", label: "keep all triangles", kind: "flag" },
];
const ALBEDO: OptSpec[] = [
  { name: "texture-steps", label: "albedo steps", kind: "number", min: 1, max: 1000, placeholder: "15" },
  { name: "texture-cfg", label: "albedo guidance", kind: "number", min: 0, step: "any", placeholder: "2" },
  { name: "texture-time-shift", label: "albedo time shift", kind: "number", min: 0.0001, step: "any", placeholder: "2" },
];
export const stageSpecs = (r: number): OptSpec[] => [
  { name: `steps-${r}`, label: `${r} steps`, kind: "number", min: 1, max: 1000 },
  { name: `cfg-${r}`, label: `${r} guidance`, kind: "number", min: 0, step: "any" },
];

export function controls(info: Info | null, f: Form) {
  const modes: [string, string][] = [["cascade", "Full cascade"]];
  if (info?.options?.some(o => o.name === "mode")) {
    modes.push(["single", "Single resolution"]);
    if (info.abilities?.texture) modes.push(["texture", "Texture only"]);
  }
  const paintOnly = info?.abilities?.texture && !info.abilities.generate && !info.abilities.refine;
  if (paintOnly) modes.splice(0, modes.length, ["texture", "Texture only"]);
  const mode = paintOnly ? "texture" : modes.some(([m]) => m === f.mode) ? f.mode : "cascade";
  const geometry = mode !== "texture";
  const texture = !!info?.abilities?.texture && (f.texture || !geometry);
  const editing = info?.options?.some(o => o.name === "enhance") && ["normal", "clay"].includes(String(f.options.enhance));
  const guide = geometry && !editing && (info?.abilities?.views ?? 1) >= 2;
  const customRgb = geometry && texture && (info?.abilities?.views ?? 1) >= 3;
  const res = f.resolution ?? info?.defaults?.resolution ?? 1024;
  const stages = geometry ? RESOLUTIONS.filter(r => mode === "single" ? r === res : r <= res) : [];
  const vecshape = geometry && !!info?.abilities?.generate && !f.mesh && !f.file;
  const shape = geometry ? visibleOptions(vecshape ? [...VECSHAPE, ...GEOMETRY] : GEOMETRY, info) : [];
  const albedo = texture ? visibleOptions(ALBEDO, info) : [];
  const faces = geometry && !(shape.some(o => o.name === "no-simplify") && f.options["no-simplify"] === "1");
  return { mode, modes, geometry, texture, guide, customRgb, stages, shape, albedo, faces };
}

export function body(info: Info | null, f: Form): Record<string, unknown> {
  const { mode, geometry, texture, guide, customRgb, stages, shape, albedo, faces } = controls(info, f);
  const pictures = [...f.pictures.slice(0,1), ...(guide ? f.guide.pictures.slice(0,1) : [])].map(p => ({ ...p, side: "front" }));
  const paint = customRgb && f.albedo.pictures[0];
  if (paint && pictures[0]) {
    if (!pictures[1]) pictures.push(pictures[0]);
    pictures.push({ ...paint, side: "front" });
  }
  const options = { ...f.options, mode };
  const specs: OptSpec[] = [...shape, ...stages.flatMap(stageSpecs), ...albedo, { name: "mode", kind: "choice", label: "workflow", choices: [] }];
  return makeBody(info, { ...f, pictures, options, texture }, {
    steps: geometry, cfg: geometry, resolution: geometry, faces, texture: true, textureSize: texture, background: true,
  }, specs, true);
}

export function problem(info: Info | null, f: Form): string | null {
  const { geometry, texture, stages, faces, shape, albedo } = controls(info, f);
  if (!info?.defaults) return "Waiting for the model settings";
  if (!f.mesh && !f.file && (!geometry || !info.abilities?.generate)) return "Choose a GLB, OBJ or PLY mesh";
  if (f.seed !== null && (!Number.isSafeInteger(f.seed) || f.seed < 0)) return "Use a nonnegative integer seed";
  if (texture && f.textureSize !== null && (!Number.isInteger(f.textureSize) || f.textureSize < 2048 || f.textureSize > 4096))
    return "Choose a whole texture size from 2048 to 4096";
  if (faces && f.faces !== null && (!Number.isInteger(f.faces) || f.faces < 10000)) return "Use a budget of at least 10,000 triangles";
  if (geometry && f.steps !== null && (!Number.isInteger(f.steps) || f.steps < 1 || f.steps > 1000)) return "Choose a step count from 1 to 1000";
  if (geometry && f.cfg !== null && (!Number.isFinite(f.cfg) || f.cfg < 0)) return "Use nonnegative guidance";
  if (geometry && f.resolution !== null && !RESOLUTIONS.includes(f.resolution)) return "Choose a supported resolution";
  for (const s of visibleOptions([...shape, ...stages.flatMap(stageSpecs), ...albedo], info)) {
    const v = f.options[s.name];
    if (!v || s.kind !== "number") continue;
    const n = Number(v);
    if (!Number.isFinite(n) || (s.step !== "any" && !Number.isInteger(n)) || (s.min !== undefined && n < s.min) || (s.max !== undefined && n > s.max))
      return `Check ${s.label}`;
  }
  if (shape.some(s => s.name === "clamp-min") && Number(f.options["clamp-min"] ?? -1) > Number(f.options["clamp-max"] ?? 1))
    return "The SDF minimum exceeds the maximum";
  return missing(f, { picture: true });
}
