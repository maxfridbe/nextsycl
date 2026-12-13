/** AnimateAnyMesh's request, without any DOM (node tests run it): any mesh (no skeleton) set in motion by a sentence, as morph
 *  targets on its own vertices (UVs and textures kept). What the engine reads (model3d/animateanymesh): the mesh, the prompt
 *  (required), seed, steps (63), cfg (3.0), frames (the 16 the VAE makes, resampled to 2 to 240), fps (10), and its option traj
 *  (trajectory tokens the VAE samples). No picture. */
import { emptyRig, missing, rigBody } from "../../kit3d/request.js";
import type { OptSpec, RigFields, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = RigFields;
export const emptyForm = (): Form => emptyRig();

export const USE: Use = { prompt: true, steps: true, cfg: true, frames: true, fps: true };
export const SPECS: OptSpec[] = [{ name: "traj", label: "trajectory tokens", kind: "number", min: 1, step: 64, placeholder: "max(512, vertices / 8)" }];

export const body = (info: Info | null, f: Form): Record<string, unknown> => rigBody(info, f, USE, SPECS);
export const problem = (f: Form): string | null => missing(f, { mesh: true, prompt: true });
