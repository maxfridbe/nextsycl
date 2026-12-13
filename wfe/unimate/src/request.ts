/** UniMate's request, without any DOM (node tests run it): the skeleton of a rigged mesh set in motion by a sentence (60 frames
 *  of joint rotations and a root path as glTF skeletal animation). What the engine reads (model3d/unimate): the rigged mesh (one
 *  with skin weights: rig it first with UniRig, RigNet or SkinTokens), the prompt (required), seed, cfg (3.0), frames (the model's
 *  60, resampled to 2 to 600), fps (30), and its options facing and names. It has no steps (its default is 0) and takes no picture. */
import { emptyRig, missing, rigBody } from "../../kit3d/request.js";
import type { OptSpec, RigFields, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

export type Form = RigFields;
export const emptyForm = (): Form => emptyRig();

export const USE: Use = { prompt: true, cfg: true, frames: true, fps: true };
export const SPECS: OptSpec[] = [
  { name: "facing", label: "the rig faces", kind: "choice", choices: [["auto", "auto"], ["+z", "+Z"], ["-z", "-Z"], ["+x", "+X"], ["-x", "-X"]] },
  { name: "names", label: "joint names", kind: "choice", choices: [["auto", "auto (cleaned by rules)"], ["structure", "structure (the graph alone)"]] },
];

export const body = (info: Info | null, f: Form): Record<string, unknown> => rigBody(info, f, USE, SPECS);
export const problem = (f: Form): string | null => missing(f, { mesh: true, prompt: true });
