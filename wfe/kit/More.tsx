/** A long list shown a page at a time: the first `step` entries, then a "show more" button that adds the next `step`.
 *  How many are shown is kept per list (by `name`) for this page view only. A history can hold hundreds of takes
 *  (2026-12-12: cosyvoice3-vc's ran to ~80 players, an 8,800 px page); this keeps the page short. */
import { jsx } from "./jsx.js";
import type { VNode } from "../vendor/snabbdom/vnode.js";

const shownBy = new Map<string, number>();
let repaint: () => void = () => {};

/** The page's repaint, called when "show more" is pressed (Page.onRender sets it; a page without a Page calls it itself). */
export function setRepaint(fn: () => void): void {
  repaint = fn;
}

/** How many of a list are shown now. */
export function shownCount(key: string, step: number): number {
  return shownBy.get(key) ?? step;
}

/** Show `n` more of the list `key` (from `step` when none were added yet). */
export function showMore(key: string, step: number, n: number = step): void {
  shownBy.set(key, shownCount(key, step) + n);
  repaint();
}

export function More<T>(props: { items: T[]; name: string; step?: number; cls?: string; each: (item: T) => VNode }) {
  const step = props.step ?? 12;
  const n = shownCount(props.name, step);
  const left = props.items.length - n;
  return (
    <div class={props.cls ?? "songs"}>
      {props.items.slice(0, n).map(props.each)}
      {left > 0
        ? <div class="more">
            <button type="button" class="tbtn" on={{ click: () => showMore(props.name, step) }}>{`show ${Math.min(step, left)} more`}</button>
            <span class="hint">{` ${n} of ${props.items.length} shown`}</span>
            {left > step ? <button type="button" class="tbtn" on={{ click: () => showMore(props.name, step, left) }}>show all</button> : null}
          </div>
        : null}
    </div>
  );
}
