/** Hunyuan3D's request (2.1 and 2mini-turbo: one engine, one set of inputs), without any DOM (node tests run it). What the engine
 *  reads (model3d/hunyuan3d): one picture; steps, cfg, resolution (the grid, 16 to 1024), faces, remove_background; its options
 *  tokens, decode, chunk; and, when the paint model is loaded (2.1, abilities.texture), texture, texture_size and paint-steps -
 *  or a mesh given, which it paints from the picture instead of making one. 2mini-turbo makes the shape alone. */
import { emptyMake, makeBody, missing } from "../../kit3d/request.js";
import type { MakeFields, OptSpec, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export interface Form extends MakeFields {
  /** make a mesh from the picture, or paint a mesh given (2.1 with its paint model) */
  mode: "make" | "paint";
}
export const emptyForm = (): Form => ({ ...emptyMake(), mode: "make" });

export const USE_MAKE: Use = { texture: true, resolution: true, faces: true, steps: true, cfg: true, textureSize: true, background: true };
/** painting a mesh given: the mesh is decimated to `faces` first, the atlas is `texture_size`; no steps or guidance (paint-steps is an option) */
export const USE_PAINT: Use = { faces: true, textureSize: true };

const PAINT_STEPS: OptSpec = { name: "paint-steps", label: "paint steps", kind: "number", min: 1, step: 1, placeholder: "15" };
const SHAPE_SPECS: OptSpec[] = [
  { name: "tokens", label: "latent tokens", kind: "number", min: 64, max: 16384, step: 64, placeholder: "4096 (2mini: 3072)" },
  { name: "decode", label: "grid decode", kind: "choice", choices: [["fast", "fast (coarse to fine)"], ["dense", "dense (every point)"]] },
  { name: "chunk", label: "points a query", kind: "number", min: 1, step: 1000 },
];

/** The mode in force: painting a mesh is for a model with its paint model loaded */
export const modeOf = (info: Info | null, f: Form): "make" | "paint" => (info?.abilities?.texture && f.mode === "paint" ? "paint" : "make");

/** The options this request can carry: the shape's, and paint-steps when a texture is painted */
export function specsFor(info: Info | null, f: Form): OptSpec[] {
  if (modeOf(info, f) === "paint") return [PAINT_STEPS];
  return f.texture && info?.abilities?.texture ? [...SHAPE_SPECS, PAINT_STEPS] : SHAPE_SPECS;
}

export function body(info: Info | null, f: Form): Record<string, unknown> {
  return modeOf(info, f) === "paint" ? makeBody(info, f, USE_PAINT, specsFor(info, f), true) : makeBody(info, f, USE_MAKE, specsFor(info, f));
}

export const problem = (info: Info | null, f: Form): string | null => missing(f, { picture: true, mesh: modeOf(info, f) === "paint" });
