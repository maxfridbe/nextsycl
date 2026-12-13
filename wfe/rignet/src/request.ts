/** RigNet's request, without any DOM (node tests run it): a mesh in, a skeleton and skin weights out (model3d.rig). What the engine
 *  reads (model3d/rignet): the mesh and the seed (its surface sampling), and its options faces (triangles the mesh is decimated to
 *  before rigging), bandwidth (the joints' mean-shift) and threshold (the joints' density cut). No prompt, steps, guidance or
 *  picture. */
import { emptyRig, missing, rigBody } from "../../kit3d/request.js";
import type { OptSpec, RigFields, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = RigFields;
export const emptyForm = (): Form => emptyRig();

export const USE: Use = {};
export const SPECS: OptSpec[] = [
  { name: "faces", label: "triangles before rigging", kind: "number", min: 100, step: 500, placeholder: "4000" },
  { name: "bandwidth", label: "joint bandwidth", kind: "number", min: 0, step: "any", placeholder: "0.0429" },
  { name: "threshold", label: "joint density threshold", kind: "number", min: 0, step: "any", placeholder: "1e-5" },
];

export const body = (info: Info | null, f: Form): Record<string, unknown> => rigBody(info, f, USE, SPECS);
export const problem = (f: Form): string | null => missing(f, { mesh: true });
