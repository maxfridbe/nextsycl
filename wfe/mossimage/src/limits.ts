/** What MOSS-Image takes (its model cards' `controls:`): this page offers exactly these and nothing else. The loaded card's own
 *  defaults come from /api/info; the ranges are the cards'. */

export const TITLE = "MOSS-Image";
export const ABOUT = "OpenMOSS's SFT model: 50 steps with guidance and a negative prompt; 1:8 to 8:1 up to 4 MP; LoRAs merged at a reload";
export const GRID = 16;
export const MIN_SIDE = 64;
export const MAX_SIDE = 4096;
export const MAX_PIXELS = 4220160;
/** the most pictures a request makes */
export const N_MAX = 8;
/** whether a request may carry a negative prompt (the model reads one) */
export const NEGATIVE = true;
/** whether the model's own text encoder can describe a picture (image.describe's describer native) */
export const NATIVE_DESCRIBER = false;
/** the prompt style the Describe panel writes for (image.describe's target family; the request names the model itself) */
export const DESCRIBE_FAMILY = "moss-image";
export const STORAGE = "nsmoss";
export const CFG: [number, number] | null = [1, 30];
export const SHIFT: [number, number] | null = [0.1, 20];
/** its trained sizes, as buttons */
export const CHIPS: string[] = [];

export function stepsFor(_model: string | undefined): [number, number] {
  return [20, 100];
}
