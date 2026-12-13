/** Hunyuan3D 2.1 paint's request, without any DOM (node tests run it): a mesh you give, painted like a picture. What the engine
 *  reads (model3d/hunyuan3d, the painter): the picture, the mesh (mesh or file: required), seed, faces (the mesh is decimated to it
 *  first), texture_size (256 to 8192), and its option paint-steps. It makes no shape: no steps, guidance, resolution, background
 *  cut or texture switch (it always paints). */
import { emptyMake, makeBody, missing } from "../../kit3d/request.js";
import type { MakeFields, OptSpec, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = MakeFields;
export const emptyForm = (): Form => emptyMake();

export const USE: Use = { faces: true, textureSize: true };
export const SPECS: OptSpec[] = [{ name: "paint-steps", label: "paint steps", kind: "number", min: 1, step: 1, placeholder: "15" }];

export const body = (info: Info | null, f: Form): Record<string, unknown> => makeBody(info, f, USE, SPECS, true);
export const problem = (f: Form): string | null => missing(f, { picture: true, mesh: true });
