/** Formatting and small numbers. */

export const fmtT = (x: number | null | undefined): string => {
  if (x === null || x === undefined) return "—";
  if (x >= 3600) return `${(x / 3600).toFixed(1)} h`;
  if (x >= 60) return `${Math.floor(x / 60)}m ${String(Math.round(x % 60)).padStart(2, "0")}s`;
  return x < 10 ? `${x.toFixed(1)}s` : `${Math.round(x)}s`;
};

/** A length as m:ss */
export const mss = (x: number): string => `${Math.floor(x / 60)}:${String(Math.round(x % 60)).padStart(2, "0")}`;

export const clamp = (x: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, x));

/** "uncle_fu" -> "Uncle Fu" */
export const pretty = (v: string): string => v.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

/** The file name of a link ("/v1/audio/files/a.wav" -> "a.wav") */
export const baseName = (u: string, fallback: string): string => u.split("/").pop() || fallback;
