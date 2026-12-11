/** What Janus-Pro 7B takes (its model cards' `controls:`): this page offers exactly these and nothing else. The loaded card's own
 *  defaults come from /api/info; the ranges are the cards'. */

export const TITLE = "Janus-Pro 7B";
export const ABOUT = "Text to image at 384 x 384 only (what it was trained on): a 576-token picture is 576 two-row steps";
export const GRID = 16;
export const MIN_SIDE = 384;
export const MAX_SIDE = 384;
export const MAX_PIXELS = 147456;
/** the most pictures a request makes */
export const N_MAX = 4;
/** whether a request may carry a negative prompt (the model reads one) */
export const NEGATIVE = false;
/** whether the model's own text encoder can describe a picture (image.describe's describer native) */
export const NATIVE_DESCRIBER = false;
/** the prompt style the Describe panel writes for (image.describe's target family; the request names the model itself) */
export const DESCRIBE_FAMILY = "natural";
export const STORAGE = "nsjanus";
export const CFG: [number, number] | null = [0, 20];
export const SHIFT: [number, number] | null = null;
/** its trained sizes, as buttons */
export const CHIPS: string[] = [];

/** the steps are set by the model, not asked */
export const FIXED_STEPS = 576;
