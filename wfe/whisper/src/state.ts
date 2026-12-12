/** The page's state: the kit's Page with Whisper's form, and what its buttons do. Whisper keeps no transcripts on the server (it
 *  answers JSON and writes no file), so "this session" below is held here, in the page, until it is reloaded. */
import { Page } from "../../kit/page.js";
import type { Transcript } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

export interface Done {
  /** what the recording was called */
  name: string;
  t: Transcript;
}

const api = routes();
export const page = new Page<Form>("nswhisper", api, emptyForm(), { transient: ["audio", "name"], closed: ["advanced"] });

/** transcripts made since the page was opened, newest first (not kept anywhere else) */
export const session: Done[] = [];
/** the one on show: an index into `session` */
export const shown = { at: 0 };

export const ready = (): boolean => canGo(page.info, page.form);

export async function go(): Promise<void> {
  if (page.busy || !page.info || !ready()) return;
  page.saveForm();
  page.busy = true;
  page.error = null;
  page.status = "starting";
  page.render();
  const name = page.form.name || "recording";
  try {
    const t = (await api.transcriptions(body(page.info, page.form))) as Transcript;
    session.unshift({ name, t });
    if (session.length > 50) session.pop();
    shown.at = 0;
    const n = t.nextsycl;
    page.status = `done: ${n.seconds.toFixed(1)} s of recording in ${n.took.toFixed(2)} s (${(n.seconds / Math.max(n.took, 1e-6)).toFixed(1)}× real time)${n.wh != null ? ` · ${n.wh.toFixed(2)} Wh` : ""}`;
  } catch (e) {
    const ph = page.progress?.phase;
    page.fail(ph ? `transcribing (${ph})` : "transcribing", e);
  }
  page.busy = false;
  page.render();
}

/** The transcript's text back into the prompt box (names and spellings the next run should keep) */
export function usePrompt(text: string): void {
  page.set("prompt", text.trim().slice(-400));
}

export function copy(text: string): void {
  void navigator.clipboard?.writeText(text);
  page.status = "copied";
  page.render();
}

export function download(name: string, type: string, text: string): void {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
