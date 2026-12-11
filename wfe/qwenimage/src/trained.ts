/** What the model was trained at (its model card's trained_resolution), from the front door: the page under
 *  /open/<id>/ asks `internal_api/trained`, which the door answers itself (the image server does not read the cards).
 *  The size row shows it and warns - never refuses - when the chosen size is smaller. Opened on the server's own port
 *  (no door), there is none: nothing is shown. */
import type { Controls } from "./controls.js";
import { adoptDefaults } from "./actions.js";
import { render, state } from "./state.js";

export interface Trained { sizes?: string[]; pixels?: number[]; min_pixels?: number; note: string }

let trained: Trained | null = null;

export async function loadTrained(): Promise<void> {
  try {
    const r = await fetch("internal_api/trained");
    if (!r.ok) return;
    const j = (await r.json()) as { trained_resolution?: Trained | null; controls?: Controls | null };
    trained = j.trained_resolution ?? null;
    state.controls = j.controls ?? null;
    adoptDefaults();
    render();
  } catch { /* not through the front door: nothing to show */ }
}

const area = (s: string) => { const [w, h] = s.split("x").map(Number); return (w ?? 0) * (h ?? 0); };
// (an area of whole quarter-MiPx - 4194304 - reads as MiniMax and the guides say it: 4 MP)
const mp = (p: number) => p % 262144 === 0 ? `${p / 1048576} MP` : `${(p / 1e6).toFixed(p < 1e6 ? 2 : 1)} MP`;

/** The area below which the model is worse: its min_pixels, else its smallest trained size or area */
export function floorOf(t: Trained): number {
  return t.min_pixels ?? Math.min(...(t.sizes ?? []).map(area), ...(t.pixels ?? []));
}

/** The line under the size: what it was trained at, and a warning when width x height is below that */
export function trainedLine(width: number, height: number): { text: string; warn: boolean; title: string } | null {
  if (!trained) return null;
  const what = [...(trained.sizes ?? []), ...(trained.pixels ?? []).map(mp)].join(", ");
  const floor = floorOf(trained);
  const warn = isFinite(floor) && width * height < floor;
  return {
    text: warn ? `${width}x${height} is smaller than it was trained at (${what}): expect worse pictures` : `trained at ${what}`,
    warn, title: trained.note,
  };
}
