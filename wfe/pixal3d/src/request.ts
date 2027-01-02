/** Pixal3D's request, without any DOM (node tests run it): TRELLIS.2 with pixel-aligned features, so the picture's camera matters (fov). What the engine reads
*  (model3d/trellis2, arch pixal3d): steps, cfg (the structure and shape stages), resolution (512; 1024 the cascade, when the card has its flows; 1536 its
 *  1536 cascade), faces, texture_size, texture on or off, remove_background, and its options fov (degrees, or auto: MoGe-2), naf, multiview (views, or the
 *  panels of a turnaround sheet), azimuths, max-tokens, remesh, raw-colours, raw-detail, bake-push. One picture by default; a sheet, or several views, with the multi-view flows. */
import { emptyMake, makeBody, missing, resolutionsUpTo } from "../../kit3d/request.js";
import type { MakeFields, OptSpec, Use } from "../../kit3d/request.js";
import type { Info } from "../../kit3d/types.js";

/** What the pictures are: one picture (the default), a turnaround sheet (one picture of N panels side by side), several views */
export type Mode = "one" | "sheet" | "views";

export interface Form extends MakeFields {
  mode: Mode;
  /** a sheet's panels */
  panels: number;
  /** each view's azimuth in degrees, comma separated (empty: the sides, else evenly spaced) */
  azimuths: string;
  /** MoGe-2 estimates the field of view */
  autoFov: boolean;
}

export const emptyForm = (): Form => ({ ...emptyMake(), mode: "one", panels: 4, azimuths: "", autoFov: false });

export const USE: Use = { texture: true, resolution: true, faces: true, steps: true, cfg: true, textureSize: true, background: true };

export const SPECS: OptSpec[] = [
  { name: "fov", label: "picture field of view (degrees)", kind: "number", min: 1, max: 170, step: "any", placeholder: "49.1" },
  { name: "naf", label: "NAF upsampler (for photos or renders that agree to the pixel; smears views drawn one by one)", kind: "flag" },
  { name: "max-tokens", label: "token budget", kind: "number", min: 4096, step: 1024, placeholder: "49152" },
  { name: "remesh", label: "remesh before decimating", kind: "flag" },
  { name: "raw-colours", label: "the model's own colours (not matched to the pictures)", kind: "flag" },
  { name: "raw-detail", label: "the model's own fine detail (not the pictures')", kind: "flag" },
  { name: "bake-push", label: "bake push (voxels)", kind: "number", min: 0, step: "any", placeholder: "2" },
];

const has = (info: Info | null, name: string): boolean => (info?.options ?? []).some((o) => o.name === name);

/** Whether the loaded card has the multi-view flows (it then takes several views) */
export const multiview = (info: Info | null): boolean => has(info, "multiview") && (info?.abilities?.views ?? 1) > 1;

/** The modes the loaded card offers */
export const modes = (info: Info | null): [Mode, string][] =>
  multiview(info) ? [["one", "one picture"], ["sheet", "a turnaround sheet"], ["views", "several views"]] : [["one", "one picture"]];

/** How many pictures the mode takes */
export const maxPictures = (info: Info | null, f: Form): number => (f.mode === "views" && multiview(info) ? Math.max(info?.abilities?.views ?? 1, 1) : 1);

/** The shape resolutions the loaded card has: 512 always, the 1024 cascade when its default says it has the flows, and then Pixal3D's 1536 cascade */
export const resolutions = (info: Info | null): number[] => {
  const r = resolutionsUpTo([512, 1024], info);
  return r.includes(1024) ? [...r, 1536] : r;
};

export const body = (info: Info | null, f: Form): Record<string, unknown> => {
  const mv = f.mode !== "one" && multiview(info);
  const pics = mv && f.mode === "views" ? f.pictures : f.pictures.slice(0, 1);
  const b = makeBody(info, { ...f, pictures: pics }, USE, SPECS);
  const o: Record<string, string> = { ...((b["options"] as Record<string, string> | undefined) ?? {}) };
  if (f.autoFov && has(info, "fov")) o["fov"] = "auto";
  if (mv) {
    o["multiview"] = f.mode === "sheet" ? String(Math.min(8, Math.max(2, Math.round(f.panels)))) : "views";
    if (f.azimuths.trim() !== "" && has(info, "azimuths")) o["azimuths"] = f.azimuths.replace(/\s+/g, "");
  }
  if (Object.keys(o).length) b["options"] = o;
  else delete b["options"];
  return b;
};

export const problem = (f: Form): string | null => {
  const m = missing(f, { picture: true });
  if (m) return m;
  if (f.mode === "views" && f.pictures.length < 2) return "add the other views (two at least), each with its side";
  return null;
};
