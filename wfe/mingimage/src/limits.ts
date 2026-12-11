/** What Ming-Image design takes (its model cards' `controls:`): this page offers exactly these and nothing else. The loaded card's own
 *  defaults come from /api/info; the ranges are the cards'. */

export const TITLE = "Ming-Image design";
export const ABOUT = "A design model (UI, posters, slides, logos with their words spelled right): 12 steps, made at its nearest trained size (1024 or 2048)";
export const GRID = 32;
export const MIN_SIDE = 512;
export const MAX_SIDE = 4096;
export const MAX_PIXELS = 4194304;
/** the most pictures a request makes */
export const N_MAX = 8;
/** whether a request may carry a negative prompt (the model reads one) */
export const NEGATIVE = false;
/** whether the model's own text encoder can describe a picture (image.describe's describer native) */
export const NATIVE_DESCRIBER = false;
/** the prompt style the Describe panel writes for (image.describe's target family; the request names the model itself) */
export const DESCRIBE_FAMILY = "ming-image";
export const STORAGE = "nsming";
export const CFG: [number, number] | null = [1, 10];
export const SHIFT: [number, number] | null = null;
/** its trained sizes, as buttons */
export const CHIPS: string[] = ["1024x1024", "2048x2048"];

export function stepsFor(_model: string | undefined): [number, number] {
  return [8, 50];
}
