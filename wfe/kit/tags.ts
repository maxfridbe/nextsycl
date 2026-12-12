/** Putting a tag into a text at the caret: the pure part of the tag palette (tested: kit/test/kit.test.mjs). */

export interface Inserted {
  text: string;
  /** where the caret goes: just after what was put in */
  caret: number;
}

/** `tag` into `text` over the selection start..end.
 *  line: the tag goes on a line of its own (structure tags: [verse]); the caret lands on the next line.
 *  inline: the tag stands among words ([sigh], (laugh)); a space on each side when the neighbours are not blank. */
export function insertAtCursor(text: string, start: number, end: number, tag: string, line = false): Inserted {
  const a = Math.max(0, Math.min(start, text.length));
  const b = Math.max(a, Math.min(end, text.length));
  const before = text.slice(0, a);
  const after = text.slice(b);
  if (line) {
    const lead = before === "" || before.endsWith("\n") ? "" : "\n";
    const put = `${lead}${tag}\n`;
    const rest = after.startsWith("\n") ? after.slice(1) : after;
    return { text: before + put + rest, caret: (before + put).length };
  }
  const lead = before === "" || /\s$/.test(before) ? "" : " ";
  const trail = after === "" || /^\s/.test(after) ? "" : " ";
  const put = `${lead}${tag}${trail === "" && after === "" ? " " : trail}`;
  return { text: before + put + after, caret: (before + put).length };
}
