/** Hi3D's request (hi3d-1.0 and hi3d-1.0-512), without any DOM (node tests run it): a coarse mesh and a picture of the same object,
 *  refined to a high-resolution geometry-only mesh. What the engine reads (model3d/hi3d): the picture, the mesh (mesh or file:
 *  required here; the front door's model3d.refine makes a coarse one first when none is given, this server does not), resolution
 *  (512, 1024 or 1536, up to what the card has), steps (the scheduler's updates a pass), faces, seed, remove_background and its
 *  option euler. No guidance (its schedule's own), no texture. */
import { emptyMake, makeBody, missing } from "../../kit3d/request.js";
import type { MakeFields, OptSpec, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = MakeFields;
export const emptyForm = (): Form => emptyMake();

export const USE: Use = { resolution: true, faces: true, steps: true, background: true };
export const SPECS: OptSpec[] = [{ name: "euler", label: "first-order (Euler) updates: half the work, a little softer", kind: "flag" }];

/** 512 always; 1024 (the default) and 1536 when the card has its 1024 transformer (the 512 card's default says it has not) */
export const resolutions = (info: Info | null): number[] => ((info?.defaults?.resolution ?? 1024) <= 512 ? [512] : [512, 1024, 1536]);

export const body = (info: Info | null, f: Form): Record<string, unknown> => makeBody(info, f, USE, SPECS, true);
export const problem = (f: Form): string | null => missing(f, { picture: true, mesh: true });
