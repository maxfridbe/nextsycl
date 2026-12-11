/** The transparency checkerboard: a box that shows what is transparent in whatever it holds (CSS only, .checker). */
import { jsx } from "../jsx.js";
import type { VNode } from "../../../vendor/snabbdom/vnode.js";

type Child = VNode | string | null | undefined | false;

export function Checkerboard(props: { class?: string; children?: Child | Child[] }) {
  const kids = props.children === undefined ? [] : Array.isArray(props.children) ? props.children : [props.children];
  return <div class={`checker ${props.class ?? ""}`.trim()}>{kids}</div>;
}
