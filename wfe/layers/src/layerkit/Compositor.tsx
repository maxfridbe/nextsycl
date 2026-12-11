/** A canvas showing the visible layers composited (alpha-over, composite.ts) on the checkerboard. It repaints only when
 *  what it shows changed (the order, which layers are visible), not on every render of the page. */
import { jsx } from "../jsx.js";
import { composite } from "./composite.js";
import type { Item, Order } from "./composite.js";
import { Checkerboard } from "./Checkerboard.js";

export interface CompositorLayer extends Item {
  /** a stable id: what the repaint decision looks at */
  id: string;
}

const painted = new WeakMap<HTMLCanvasElement, string>();

export const compositeKey = (layers: readonly CompositorLayer[], order: Order): string =>
  `${order}|${layers.map((l) => `${l.id}${l.visible ? "+" : "-"}`).join(",")}`;

function paint(cv: HTMLCanvasElement, layers: readonly CompositorLayer[], width: number, height: number, order: Order): void {
  const key = `${width}x${height}|${compositeKey(layers, order)}`;
  if (painted.get(cv) === key) return;
  const cx = cv.getContext("2d");
  if (!cx) return;
  if (cv.width !== width) cv.width = width;
  if (cv.height !== height) cv.height = height;
  const out = composite(layers, width, height, order);
  cx.putImageData(new ImageData(out.data, width, height), 0, 0);
  painted.set(cv, key);
}

export function Compositor(props: { layers: readonly CompositorLayer[]; width: number; height: number; order: Order; label: string }) {
  const { layers, width, height, order } = props;
  return (
    <Checkerboard class="comp">
      <canvas attrs={{ width, height, role: "img", "aria-label": props.label }}
              hook={{
                insert: (v: { elm?: Node }) => paint(v.elm as HTMLCanvasElement, layers, width, height, order),
                postpatch: (_o: unknown, v: { elm?: Node }) => paint(v.elm as HTMLCanvasElement, layers, width, height, order),
              }} />
    </Checkerboard>
  );
}
