/** A collapsible region (Panel) and a sub-section inside one (Section). They replace <details>, which snabbdom cannot drive
 *  reliably: the browser owns `open` once the user clicks it, so the vdom and the DOM disagree on the next patch. Here the
 *  open flag lives in the page (and survives a reload). Model-agnostic: the page is only asked for panelOpen/togglePanel. */
import { jsx } from "./jsx.js";
import type { VNode } from "../vendor/snabbdom/vnode.js";

export interface Panels {
  panelOpen(id: string): boolean;
  togglePanel(id: string): void;
}

type Child = VNode | string | null;

/** TSX hands over a single child bare and several as an array, so accept both. */
const kids = (c: Child | Child[] | undefined): Child[] => (c === undefined ? [] : Array.isArray(c) ? c : [c]);

export interface PanelProps {
  page: Panels;
  id: string;
  /** a Nerd Font glyph as an HTML entity ("&#xf130;") */
  icon: string;
  title: string;
  /** small grey text after the title: counts, totals, anything at a glance */
  hint?: string;
  /** buttons and inputs for the header; clicks inside do not collapse the panel */
  tools?: Child[];
  children?: Child | Child[];
}

export function Panel(props: PanelProps) {
  const open = props.page.panelOpen(props.id);
  const toggle = () => props.page.togglePanel(props.id);
  const tools = (props.tools ?? []).filter((x): x is VNode | string => x !== null);
  return (
    <section class={{ panel: true, open }}>
      <header
        class="phead"
        attrs={{ role: "button", tabindex: 0, "aria-expanded": String(open) }}
        on={{
          click: toggle,
          keydown: (e: KeyboardEvent) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              toggle();
            }
          },
        }}
      >
        <span class="chev">{open ? "▾" : "▸"}</span>
        <span class="i" props={{ innerHTML: props.icon }} />
        <span class="ptitle">{props.title}</span>
        {props.hint ? <span class="hint">{props.hint}</span> : null}
        {tools.length ? <span class="ptools" on={{ click: (e: Event) => e.stopPropagation() }}>{tools}</span> : null}
      </header>
      {open ? <div class="pbody">{kids(props.children)}</div> : null}
    </section>
  );
}

export function Section(props: { page: Panels; id: string; title: string; children?: Child | Child[] }) {
  const open = props.page.panelOpen(props.id);
  return (
    <div class="sub">
      <div class="subhead" on={{ click: () => props.page.togglePanel(props.id) }}>
        <span class="chev">{open ? "▾" : "▸"}</span> {props.title}
      </div>
      {open ? <div class="subbody">{kids(props.children)}</div> : null}
    </div>
  );
}
