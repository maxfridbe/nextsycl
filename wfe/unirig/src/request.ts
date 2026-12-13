/** UniRig's request, without any DOM (node tests run it): a mesh in, a skeleton and skin weights out (model3d.rig) - any mesh:
 *  characters, animals, objects. What the engine reads (model3d/unirig): the mesh, the seed (the skeleton decoder samples) and its
 *  option beams (the decoder's beams: 15 by default, 1 is greedy: the same skeleton every time). No prompt, steps, guidance or
 *  picture. */
import { emptyRig, missing, rigBody } from "../../kit3d/request.js";
import type { OptSpec, RigFields, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = RigFields;
export const emptyForm = (): Form => emptyRig();

export const USE: Use = {};
export const SPECS: OptSpec[] = [{ name: "beams", label: "decoder beams (1: greedy)", kind: "number", min: 1, max: 64, step: 1, placeholder: "15" }];

export const body = (info: Info | null, f: Form): Record<string, unknown> => rigBody(info, f, USE, SPECS);
export const problem = (f: Form): string | null => missing(f, { mesh: true });
