/** The Describe panel's rules, apart from the page so a test can run them: the model the page serves is the target (the prompt is
 *  written in the ming-image style), the size a description suggests when the form can take it, and an error in words.
 *  (docs/api/image-describe.md is the contract; the server's table is glue/serve/src/describe.rs.) */
import { GRID, MAX_SIDE, MIN_SIDE, NEGATIVE } from "./limits.js";
import type { DescribeJob, Info } from "./types.js";

/** What the request names as `target`: the model this page serves (its id is a target). */
export function targetOf(info: Info | null): string {
  return info?.model ?? "ming-image";
}

/** Whether this model reads a negative prompt (so the Describe panel offers to write one). */
export function takesNegative(): boolean {
  return NEGATIVE;
}

/** The size a description suggests, when the sides are on this model's grid and in its range; else none. */
export function sizeToApply(sug: { width: number; height: number } | null | undefined): [number, number] | null {
  if (!sug) return null;
  const ok = (x: number): boolean => x % GRID === 0 && x >= MIN_SIDE && x <= MAX_SIDE;
  return ok(sug.width) && ok(sug.height) ? [sug.width, sug.height] : null;
}

/** An error in words: its code is the first thing the reader needs ("conflict" is a model not enabled). */
export function errorText(e: { code?: string; message?: string; field?: string | null } | undefined): string {
  if (!e) return "the describe failed";
  const m = e.message ?? "the describe failed";
  switch (e.code) {
    case "conflict": return `${m}\n(409: no model that can describe is enabled for this choice - enable one, or pick another describer or family)`;
    case "model_not_downloaded": return `${m}\n(the describer is a card's, not registered here yet)`;
    case "no_room": return `${m}\n(no room on a card for the describer now: try again when the box is less busy)`;
    case "cancelled": return "cancelled";
    default: return e.code ? `${e.code}: ${m}${e.field ? ` (field ${e.field})` : ""}` : m;
  }
}

/** Where a job is, in words, for the progress line. */
export function jobStage(j: DescribeJob | null, seconds: number): string {
  if (!j) return "sending the picture";
  if (j.state === "queued") return j.waiting_for ? `waiting: ${j.waiting_for}` : j.position ? `queued, place ${j.position}` : "queued";
  const cold = seconds > 8 ? " - the first describe loads the describer (about 45 s cold)" : "";
  return `${j.stage === "loading" ? "loading the describer" : "reading the picture"}${cold}`;
}
