/** What MiniMax-H3-Image takes (its model cards' `controls:`): this page offers exactly these and nothing else. The loaded card's own
 *  defaults come from /api/info; the ranges are the cards'. */

export const TITLE = "MiniMax-H3-Image";
export const ABOUT = "MiniMax-H3-Image: 6 steps (4 to 12), no guidance, 1 to 20 MP; edits with up to 7 references and a strength; LoRAs";
export const GRID = 32;
export const MIN_SIDE = 512;
export const MAX_SIDE = 5056;
export const MAX_PIXELS = 20971520;
/** the most pictures a request makes */
export const N_MAX = 8;
/** whether a request may carry a negative prompt (the model reads one) */
export const NEGATIVE = false;
/** whether the model's own text encoder can describe a picture (image.describe's describer native) */
export const NATIVE_DESCRIBER = false;
/** the prompt style the Describe panel writes for (image.describe's target family; the request names the model itself) */
export const DESCRIBE_FAMILY = "h3";
export const STORAGE = "nsmmx";
export const CFG: [number, number] | null = null;
export const SHIFT: [number, number] | null = [0, 20];
/** its trained sizes, as buttons */
export const CHIPS: string[] = [];

/** the steps a card allows: the pDMD 2-step card runs 2 to 4 (1 is a blur), the others 4 to 12 (distilled for 6) */
export function stepsFor(model: string | undefined): [number, number] {
  return model?.endsWith("pdmd2") ? [2, 4] : [4, 12];
}
