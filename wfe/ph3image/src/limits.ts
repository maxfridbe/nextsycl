/** What P-H3-Image takes (its model cards' `controls:`): this page offers exactly these and nothing else. The loaded card's own
 *  defaults come from /api/info; the ranges are the cards'. */

export const TITLE = "P-H3-Image";
export const ABOUT = "Pruna's 8-step H3 image model: up to 8.9 MP, no guidance; edits with up to 7 references; LoRAs merged at a reload";
export const GRID = 32;
export const MIN_SIDE = 256;
export const MAX_SIDE = 4096;
export const MAX_PIXELS = 8912896;
/** the most pictures a request makes */
export const N_MAX = 8;
/** whether a request may carry a negative prompt (the model reads one) */
export const NEGATIVE = false;
/** whether the model's own text encoder can describe a picture (image.describe's describer native) */
export const NATIVE_DESCRIBER = true;
/** the prompt style the Describe panel writes for (image.describe's target family; the request names the model itself) */
export const DESCRIBE_FAMILY = "h3";
export const STORAGE = "nsph3";
export const CFG: [number, number] | null = null;
export const SHIFT: [number, number] | null = null;
/** its trained sizes, as buttons */
export const CHIPS: string[] = ["2912x2912", "3360x2496", "2496x3360", "3552x2368", "2368x3552", "3872x2176", "2176x3872"];

/** the steps are set by the model, not asked */
export const FIXED_STEPS = 8;
