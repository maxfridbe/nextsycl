/** The page's state: the kit's Page with the isolator's form, and what its button does. The answer's two WAVs are files on the
 *  server (this model's own history lists them: each carries its model, role and look-ahead). */
import { Page } from "../../kit/page.js";
import { here } from "../../kit/api.js";
import type { IsolateAnswer } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

const api = routes();
export const page = new Page<Form>("nsisolate", api, emptyForm(), { transient: ["audio", "name"], closed: ["advanced"] });

/** the last answer and the recording it came from (the page's own copy of it, to play beside the answer) */
export const last: { answer: IsolateAnswer | null; source: { url: string; name: string } | null } = { answer: null, source: null };

export const ready = (): boolean => canGo(page.info, page.form);

export async function go(): Promise<void> {
  if (page.busy || !page.info || !ready()) return;
  page.saveForm();
  page.busy = true;
  page.error = null;
  page.status = "starting";
  page.render();
  const source = { url: page.form.audio, name: page.form.name || "recording" };
  try {
    const j = (await api.isolate(body(page.info, page.form) as never)) as IsolateAnswer;
    last.answer = { ...j, data: j.data.map((d) => ({ ...d, url: here(d.url) })) };
    last.source = source;
    const n = j.nextsycl;
    page.status = `done: ${n.seconds.toFixed(1)} s of recording in ${n.took.toFixed(2)} s (${(n.seconds / Math.max(n.took, 1e-6)).toFixed(1)}× real time)`;
    await page.refreshHistory();
  } catch (e) {
    const ph = page.progress?.phase;
    page.fail(ph ? `isolating (${ph})` : "isolating", e);
  }
  page.busy = false;
  page.render();
}
