/** What Jeveration takes (its model cards' `controls:`): this page offers exactly these and nothing else. The loaded card's own
 *  defaults come from /api/info; the ranges are the cards'. */

export const TITLE = "Jeveration";
export const ABOUT = "One pass, no guidance: a prompt, a seed and a count; 512 x 512 only (its decoder is fine-tuned for 512)";
export const GRID = 16;
export const MIN_SIDE = 512;
export const MAX_SIDE = 512;
export const MAX_PIXELS = 262144;
/** the most pictures a request makes */
export const N_MAX = 8;
/** whether a request may carry a negative prompt (the model reads one) */
export const NEGATIVE = false;
/** whether the model's own text encoder can describe a picture (image.describe's describer native) */
export const NATIVE_DESCRIBER = false;
/** the prompt style the Describe panel writes for (image.describe's target family; the request names the model itself) */
export const DESCRIBE_FAMILY = "natural";
export const STORAGE = "nsjev";
export const CFG: [number, number] | null = null;
export const SHIFT: [number, number] | null = null;
/** its trained sizes, as buttons */
export const CHIPS: string[] = [];

/** the steps are set by the model, not asked */
export const FIXED_STEPS = 1;
