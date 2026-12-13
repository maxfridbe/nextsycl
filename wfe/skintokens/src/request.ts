/** SkinTokens' request (TokenRig), without any DOM (node tests run it): a mesh in, a skeleton and skin weights out (model3d.rig),
 *  both written as one token sequence. What the engine reads (model3d/skintokens): the mesh, the seed and its options beams (the
 *  decoder's beams: 10 by default, 1 is greedy) and skin-end (upstream: the reference's early end token; fix: lets the model say
 *  it). No prompt, steps, guidance or picture. */
import { emptyRig, missing, rigBody } from "../../kit3d/request.js";
import type { OptSpec, RigFields, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = RigFields;
export const emptyForm = (): Form => emptyRig();

export const USE: Use = {};
export const SPECS: OptSpec[] = [
  { name: "beams", label: "decoder beams (1: greedy)", kind: "number", min: 1, max: 64, step: 1, placeholder: "10" },
  { name: "skin-end", label: "skin tokens end", kind: "choice", choices: [["upstream", "upstream (the reference's)"], ["fix", "fix (the model says it)"]] },
];

export const body = (info: Info | null, f: Form): Record<string, unknown> => rigBody(info, f, USE, SPECS);
export const problem = (f: Form): string | null => missing(f, { mesh: true });
