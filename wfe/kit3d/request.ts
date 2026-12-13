/** What a 3D page sends, without any DOM (node tests run it): the pictures, the mesh, the settings a model takes and the
 *  engine's own options. Each page says which of the fields its model really takes (`Use`) and which options (`OptSpec`);
 *  a field the model does not take is never sent, whatever the form holds. */
import { chosenOptions } from "../kit/options.js";
import type { Info, Pic } from "./types.js";

/** The sides a view can show, in the order they are offered */
export const SIDES = ["front", "back", "left", "right", "top", "bottom"];

/** The side for the next picture added: the first not taken yet */
export function nextSide(pics: Pic[]): string {
  return SIDES.find((s) => !pics.some((p) => p.side === s)) ?? "front";
}

/** One of an engine's own per-request options, as this page shows it */
export type OptSpec =
  | { name: string; label: string; kind: "number"; min?: number; max?: number; step?: number | "any"; placeholder?: string }
  | { name: string; label: string; kind: "choice"; choices: [string, string][] }
  | { name: string; label: string; kind: "flag" }
  | { name: string; label: string; kind: "range"; min: number; max: number; step: number; def: number };

/** The specs the loaded engine really lists (info.options names them): a page names the options its model takes, the engine
 *  says whether this checkpoint has them */
export function visibleOptions(specs: OptSpec[], info: Info | null): OptSpec[] {
  return specs.filter((s) => (info?.options ?? []).some((o) => o.name === s.name));
}

/** The request's `options` from what the user set: only the specs' names, only what differs from the engine's own (an
 *  empty value, an unticked flag, a slider at its default are left out: a flag is on by being present) */
export function optionBody(specs: OptSpec[], values: Record<string, string>, info: Info | null): Record<string, string> | undefined {
  const mine: Record<string, string> = {};
  for (const s of visibleOptions(specs, info)) {
    const v = (values[s.name] ?? "").trim();
    if (s.kind === "flag") {
      if (v === "1") mine[s.name] = "1";
    } else if (s.kind === "range") {
      if (v !== "" && Number(v) !== s.def) mine[s.name] = v;
    } else if (v !== "") {
      mine[s.name] = v;
    }
  }
  return chosenOptions(mine, info?.options);
}

/** The fields a model takes: a page lists the ones its model reads */
export interface Use {
  texture?: boolean;
  resolution?: boolean;
  faces?: boolean;
  steps?: boolean;
  cfg?: boolean;
  textureSize?: boolean;
  background?: boolean;
  frames?: boolean;
  fps?: boolean;
  prompt?: boolean;
}

export interface Fields {
  seed: number | null;
  steps: number | null;
  cfg: number | null;
  options: Record<string, string>;
}

export interface MakeFields extends Fields {
  pictures: Pic[];
  texture: boolean;
  resolution: number | null;
  faces: number | null;
  textureSize: number | null;
  removeBackground: boolean;
  /** a mesh to paint or refine (a data: URL), or one made here (its file name) */
  mesh: string;
  meshName: string;
  file: string;
}

export interface RigFields extends Fields {
  mesh: string;
  meshName: string;
  file: string;
  prompt: string;
  frames: number | null;
  fps: number | null;
}

export const emptyFields = (): Fields => ({ seed: null, steps: null, cfg: null, options: {} });
export const emptyMake = (): MakeFields => ({ ...emptyFields(), pictures: [], texture: true, resolution: null, faces: null, textureSize: null,
                                              removeBackground: true, mesh: "", meshName: "", file: "" });
export const emptyRig = (): RigFields => ({ ...emptyFields(), mesh: "", meshName: "", file: "", prompt: "", frames: null, fps: null });

/** The pictures of a request: `image` for one, `images` (each with its side) for several */
export function pictureFields(pics: Pic[]): Record<string, unknown> {
  if (pics.length === 1) return { image: pics[0]!.data };
  return { images: pics.map((p) => ({ image: p.data, side: p.side })) };
}

/** The mesh of a request: the file sent, else one made here; none: nothing */
export function meshFields(f: { mesh: string; file: string }): Record<string, unknown> {
  if (f.mesh) return { mesh: f.mesh };
  if (f.file) return { file: f.file };
  return {};
}

const put = (b: Record<string, unknown>, k: string, v: unknown): void => {
  if (v !== null && v !== undefined && v !== "") b[k] = v;
};

/** model3d.generate's body for the fields `use` names. A mesh in the form is sent only when `withMesh` (painting, refining). */
export function makeBody(info: Info | null, f: MakeFields, use: Use, specs: OptSpec[], withMesh = false): Record<string, unknown> {
  const b: Record<string, unknown> = { response_format: "url", ...pictureFields(f.pictures) };
  if (withMesh) Object.assign(b, meshFields(f));
  put(b, "seed", f.seed);
  if (use.steps) put(b, "steps", f.steps);
  if (use.cfg) put(b, "cfg", f.cfg);
  if (use.resolution) put(b, "resolution", f.resolution);
  if (use.faces) put(b, "faces", f.faces);
  if (use.texture) b["texture"] = f.texture && !!info?.abilities?.texture;
  if (use.textureSize && (!use.texture || b["texture"] === true)) put(b, "texture_size", f.textureSize);
  if (use.background) b["remove_background"] = f.removeBackground;
  const o = optionBody(specs, f.options, info);
  if (o) b["options"] = o;
  return b;
}

/** model3d.rig's body (a rigger rigs, an animator animates) for the fields `use` names */
export function rigBody(info: Info | null, f: RigFields, use: Use, specs: OptSpec[]): Record<string, unknown> {
  const b: Record<string, unknown> = { response_format: "url", ...meshFields(f) };
  put(b, "seed", f.seed);
  if (use.prompt) put(b, "prompt", f.prompt.trim());
  if (use.steps) put(b, "steps", f.steps);
  if (use.cfg) put(b, "cfg", f.cfg);
  if (use.frames) put(b, "frames", f.frames);
  if (use.fps) put(b, "fps", f.fps);
  const o = optionBody(specs, f.options, info);
  if (o) b["options"] = o;
  return b;
}

/** What a request still needs, in words (none: ready) */
export function missing(f: { pictures?: Pic[]; mesh: string; file: string; prompt?: string }, needs: { picture?: boolean; mesh?: boolean; prompt?: boolean }): string | null {
  if (needs.mesh && !f.mesh && !f.file) return "choose a mesh (GLB or OBJ) or one made here";
  if (needs.picture && !(f.pictures ?? []).length) return "choose a picture of the object first";
  if (needs.prompt && !(f.prompt ?? "").trim()) return "write the motion first";
  return null;
}

/** The resolutions a model offers, from a ladder, up to the one its files reach (its default says: hi3d-1.0-512 stops at 512) */
export function resolutionsUpTo(ladder: number[], info: Info | null): number[] {
  const top = info?.defaults?.resolution ?? ladder[0] ?? 0;
  return ladder.filter((r) => r <= Math.max(top, ladder[0] ?? 0));
}
