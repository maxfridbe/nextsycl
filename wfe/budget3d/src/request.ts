/** Budget3D-Idol's request (budget3d-idol and -turbo), without any DOM (node tests run it): one picture to 3D Gaussian splats (a
 *  PLY). What the engine reads (model3d/budget3d): steps, cfg (the turbo card runs unguided: its default cfg is 0, so no guidance is
 *  offered or sent), remove_background; its options budget (0.0625 to 1 of the 8192 latent tokens), gaussians (32768 to 1048576),
 *  mode (synthetic | real: how tightly the object is cropped) and crop-margin (1 to 4, overrides mode). No faces, resolution or
 *  texture: splats have none. */
import { emptyMake, makeBody, missing } from "../../kit3d/request.js";
import type { MakeFields, OptSpec, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = MakeFields;
export const emptyForm = (): Form => emptyMake();

/** guidance is the model's only when its card has some (the turbo card's default is 0: unguided) */
export const guided = (info: Info | null): boolean => (info?.defaults?.cfg ?? 0) > 0;

export const USE: Use = { steps: true, background: true };

export const SPECS: OptSpec[] = [
  { name: "budget", label: "token budget", kind: "range", min: 0.0625, max: 1, step: 0.0625, def: 1 },
  { name: "gaussians", label: "Gaussians", kind: "number", min: 32768, max: 1048576, step: 32768, placeholder: "262144" },
  { name: "mode", label: "picture is", kind: "choice", choices: [["synthetic", "a render or generated picture (1.2x crop)"], ["real", "a photograph (1.7x crop)"]] },
  { name: "crop-margin", label: "crop margin", kind: "number", min: 1, max: 4, step: "any", placeholder: "by mode" },
];

export function body(info: Info | null, f: Form): Record<string, unknown> {
  const b = makeBody(info, f, USE, SPECS);
  if (guided(info) && f.cfg !== null) b["cfg"] = f.cfg;
  return b;
}
export const problem = (f: Form): string | null => missing(f, { picture: true });
