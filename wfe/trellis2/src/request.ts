/** TRELLIS.2's request, without any DOM (node tests run it): a picture to a textured mesh. What the engine reads
 *  (model3d/trellis2): steps, cfg (the structure and shape stages), resolution (512; 1024 the cascade, when the card has its flows),
 *  faces, texture_size, texture on or off, remove_background, and its options max-tokens, remesh, bake-push. One picture, no mesh in. */
import { emptyMake, makeBody, missing, resolutionsUpTo } from "../../kit3d/request.js";
import type { MakeFields, OptSpec, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = MakeFields;
export const emptyForm = (): Form => emptyMake();

export const USE: Use = { texture: true, resolution: true, faces: true, steps: true, cfg: true, textureSize: true, background: true };

export const SPECS: OptSpec[] = [
  { name: "max-tokens", label: "token budget", kind: "number", min: 4096, step: 1024, placeholder: "49152" },
  { name: "remesh", label: "remesh before decimating", kind: "flag" },
  { name: "bake-push", label: "bake push (voxels)", kind: "number", min: 0, step: "any", placeholder: "2" },
];

/** The shape resolutions the loaded card has: 512 always, the 1024 cascade when its default says it has the flows */
export const resolutions = (info: Info | null): number[] => resolutionsUpTo([512, 1024], info);

export const body = (info: Info | null, f: Form): Record<string, unknown> => makeBody(info, f, USE, SPECS);
export const problem = (f: Form): string | null => missing(f, { picture: true });
