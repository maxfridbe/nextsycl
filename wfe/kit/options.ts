/** Request options without any DOM: what the page sends of the engine's own options. */
import type { EngineOpt } from "./types.js";

/** The options the user set, those the engine really has, for the request's `options` (none set: undefined) */
export function chosenOptions(values: Record<string, string>, have: EngineOpt[] | undefined): Record<string, string> | undefined {
  const out = Object.fromEntries(Object.entries(values).filter(([k, v]) => v.trim() !== "" && (have ?? []).some((o) => o.name === k)));
  return Object.keys(out).length ? out : undefined;
}
