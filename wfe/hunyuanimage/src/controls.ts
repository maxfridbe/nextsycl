/** The loaded card's request rules (its `controls`, model-cards/README.md, Image controls), which the front door hands
 *  the page at internal_api/trained next to what the model was trained at. A page opened on the server's own port (no
 *  door) has none: the engine's /api/info answers then, and every rule below falls back to it. */
import { state } from "./state.js";

export interface Range { min: number; max: number; default: number }

export interface Controls {
  version?: number;
  steps?: Range | null;
  cfg?: Range | null;
  negative?: boolean;
  size?: { min_side: number; max_side: number; multiple: number; max_pixels: number; default: string; presets?: { ratios: string[]; pixels: number[] } };
  seed?: boolean;
  n?: number;
  loras?: boolean;
  edit?: { images: number; mask?: boolean; strength?: boolean; reference?: boolean; strength_with_reference?: boolean } | null;
  transparent?: boolean;
  sampler?: { values: string[]; default: string };
  shift?: Range | null;
  options?: { name: string; type?: string; default?: string; help?: string }[];
  note?: string;
}

const c = (): Controls | null => state.controls;

/** steps: the card's range, else 1 to 200; min = max is a few-step distill with its own count */
export function stepsRange(): { min: number; max: number; fixed: boolean } {
  const r = c()?.steps;
  return r ? { min: r.min, max: r.max, fixed: r.min === r.max } : { min: 1, max: 200, fixed: false };
}

/** guidance (cfg above 1): the card's range; none for a distilled model */
export function cfgRange(): { min: number; max: number } | null {
  const k = c();
  if (k) return k.cfg ? { min: k.cfg.min, max: k.cfg.max } : null;
  return state.info?.guidance === false ? null : { min: 1, max: 20 };
}

/** a negative prompt: the card's say, else the engine's */
export const takesNegativePrompt = (): boolean => (c() ? c()?.negative === true : state.info?.guidance !== false);

/** edits with pictures (and how many): the card's say, else the engine's */
export const editsOn = (): boolean => (c() ? !!c()?.edit : !!state.info?.edits);
export const maxPictures = (): number => c()?.edit?.images ?? state.info?.max_pictures ?? 8;
export const strengthOn = (): boolean => (c() ? !!c()?.edit?.strength : !!state.info?.edits);
export const referenceOn = (): boolean => (c() ? !!c()?.edit?.reference : !!state.info?.edits);

export const lorasOn = (): boolean => (c() ? c()?.loras === true : true);
export const transparentOn = (): boolean => (c() ? c()?.transparent === true : state.info?.transparent !== false);
export const maxN = (): number => c()?.n ?? 8;

/** sampler names: the card's list, else the engine's */
export const samplerNames = (): string[] => c()?.sampler?.values ?? state.info?.samplers ?? [];

/** the shift is offered when the engine takes one; the card's range narrows it */
export const shiftOn = (): boolean => state.info?.shift !== false;
export const shiftRange = (): { min: number; max: number; default: number | null } => {
  const r = c()?.shift;
  return r ? { min: r.min, max: r.max, default: r.default } : { min: 0, max: 20, default: state.info?.defaults?.shift ?? null };
};

/** the size rules: sides' range, the grid, the pixel cap */
export function sizeRules(): { min: number; max: number; grid: number; maxPixels: number } {
  const s = c()?.size;
  return {
    min: s?.min_side ?? (state.info?.sizes ? 64 : 256), max: s?.max_side ?? 4096, grid: s?.multiple ?? state.info?.grid ?? 16,
    maxPixels: s?.max_pixels ?? Infinity,
  };
}

/** the presets the card lists (ratios and budgets), else the engine's */
export const sizePresets = (): { ratios: string[]; pixels: number[] } | null => c()?.size?.presets ?? state.info?.sizes ?? null;

/** whether width x height is over the card's pixel cap (a request above it is refused) */
export const overCap = (w: number, h: number): number | null => { const m = sizeRules().maxPixels; return w * h > m ? m : null; };

/** the engine's own request options the card lists: with the door's controls, only those (an option the card does not list is not this card's:
 *  the distilled card has no `guidance` mode), else all the engine has */
export function optionsShown(): { name: string; value: string; help: string }[] {
  const all = state.info?.options ?? [];
  const k = c();
  if (!k) return all;
  const names = new Set((k.options ?? []).map((o) => o.name));
  return all.filter((o) => names.has(o.name));
}
