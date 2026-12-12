/** A text box with a clickable tag palette: clicking a tag puts it into the text at the caret (a structure tag on a line of
 *  its own, a vocal event among the words). The palette is the page's - per model: a model that reads no tags shows none.
 *
 *    <TagText id="text" value={f.text} tags={[{ tag: "[sigh]", hint: "a sigh" }]} onInput={...} />
 */
import { jsx } from "./jsx.js";
import type { VNode } from "../vendor/snabbdom/vnode.js";
import { insertAtCursor } from "./tags.js";

export interface TagSpec {
  /** the tag as written: "[verse]", "(laugh)", "[sigh]" */
  tag: string;
  /** what it does (the button's tooltip) */
  hint?: string;
  /** on a line of its own (structure tags) rather than among the words (vocal events) */
  line?: boolean;
}

export interface TagTextProps {
  /** the textarea's DOM id: it must be unique on the page (the palette finds the caret by it) */
  id: string;
  value: string;
  tags?: TagSpec[];
  placeholder?: string;
  /** a css class on the textarea ("lyrics": the tall monospace one) */
  cls?: string;
  /** a line of grey help under the box */
  help?: string;
  onInput: (v: string) => void;
  /** Ctrl+Enter */
  onSubmit?: () => void;
}

/** Put `spec` into the textarea `id` at its caret and hand the new text to `onInput` (the caret is restored after the repaint) */
export function insertTag(id: string, value: string, spec: TagSpec, onInput: (v: string) => void): void {
  const el = document.getElementById(id) as HTMLTextAreaElement | null;
  const start = el?.selectionStart ?? value.length;
  const end = el?.selectionEnd ?? value.length;
  const r = insertAtCursor(value, start, end, spec.tag, !!spec.line);
  onInput(r.text);
  requestAnimationFrame(() => {
    const t = document.getElementById(id) as HTMLTextAreaElement | null;
    if (t) {
      t.focus();
      t.setSelectionRange(r.caret, r.caret);
    }
  });
}

export function TagPalette(props: { id: string; value: string; tags: TagSpec[]; onInput: (v: string) => void }) {
  if (!props.tags.length) return null;
  return (
    <span class="chips tagbar">
      {props.tags.map((t) => (
        <button type="button" class="chip tag" attrs={{ title: t.hint ?? `put ${t.tag} in at the cursor` }}
                on={{ mousedown: (e: Event) => e.preventDefault(), click: () => insertTag(props.id, props.value, t, props.onInput) }}>{t.tag}</button>
      ))}
    </span>
  );
}

export function TagText(props: TagTextProps) {
  return (
    <div class="tagtext">
      <textarea
        class={props.cls ?? ""}
        attrs={{ id: props.id, placeholder: props.placeholder ?? "" }}
        props={{ value: props.value }}
        on={{
          input: (e: Event) => props.onInput((e.target as HTMLTextAreaElement).value),
          keydown: (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) props.onSubmit?.(); },
        }}
      />
      {props.tags?.length ? <div class="row"><span class="hint">click to put in at the cursor:</span><TagPalette id={props.id} value={props.value} tags={props.tags} onInput={props.onInput} /></div> : null}
      {props.help ? <div class="hint">{props.help}</div> : null}
    </div>
  );
}

/** A labelled text box: the label with a grey hint beside it, then the box */
export function Labelled(props: { label: string; hint?: string; children?: VNode | string | (VNode | string | null)[] | null }) {
  return (
    <div>
      <div class="lab">{props.label}{props.hint ? <span class="hint">{props.hint}</span> : null}</div>
      {props.children}
    </div>
  );
}
