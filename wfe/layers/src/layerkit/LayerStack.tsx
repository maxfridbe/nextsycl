/** The list of layers: a thumbnail on the checkerboard, a visibility toggle, a name, and what the caller wants beside
 *  each (download, decompose ...). The top layer is listed first, as a layer panel does. No model knowledge. */
import { jsx } from "../jsx.js";
import type { VNode } from "../../../vendor/snabbdom/vnode.js";
import type { Order } from "./composite.js";
import { Checkerboard } from "./Checkerboard.js";

export interface StackLayer {
  id: string;
  label: string;
  /** a URL an <img> shows */
  src: string;
  visible: boolean;
  width: number;
  height: number;
}

export interface StackProps {
  layers: readonly StackLayer[];
  /** the order `layers` is given in (bottom first for the decomposer) */
  order: Order;
  selected: string | null;
  onToggle: (id: string) => void;
  onSelect: (id: string) => void;
  /** buttons for a layer's row */
  actions?: (l: StackLayer) => (VNode | null)[];
}

export function LayerStack(props: StackProps) {
  const top = props.order === "bottom-first" ? [...props.layers].reverse() : [...props.layers];
  return (
    <ul class="lstack" attrs={{ "aria-label": "layers, top first" }}>
      {top.map((l) => (
        <li class={{ lrow: true, sel: props.selected === l.id, off: !l.visible }}>
          <label class="vis" attrs={{ title: l.visible ? `hide ${l.label}` : `show ${l.label}` }}>
            <input attrs={{ type: "checkbox", "aria-label": `show ${l.label}` }} props={{ checked: l.visible }}
                   on={{ change: () => props.onToggle(l.id) }} />
          </label>
          <button type="button" class="thumbbtn" attrs={{ "aria-label": `select ${l.label}`, "aria-pressed": String(props.selected === l.id) }}
                  on={{ click: () => props.onSelect(l.id) }}>
            <Checkerboard class="mini"><img attrs={{ src: l.src, alt: l.label, loading: "lazy" }} /></Checkerboard>
          </button>
          <span class="lname">{l.label}<span class="hint"> {l.width}×{l.height}</span></span>
          <span class="lacts">{props.actions ? props.actions(l) : null}</span>
        </li>
      ))}
    </ul>
  );
}
