/** The page's state: the kit's Page with this model's form, and what its buttons do (speaking, and editing a recording). */
import { here } from "../../kit/api.js";
import { Page } from "../../kit/page.js";
import type { GenAnswer, Song } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, editBody, emptyForm } from "./request.js";
import type { Form } from "./request.js";

const client = routes();
export const page = new Page<Form>("nszonos3", client, emptyForm(), { transient: ["refAudio", "refName", "editAudio", "editName"], closed: ["advanced", "voicing"] });

export const ready = (): boolean => canGo(page.info, page.form, page.voices);

/** An edit's regions as the server reports them (the words said anew) */
export interface EditAnswer extends GenAnswer {
  regions?: { original: [number, number]; edited: [number, number]; old_words: string }[];
}
export let lastEdit: EditAnswer["regions"] = undefined;

export function go(): void {
  if (!page.info || !ready()) return;
  if (page.form.mode === "edit") void edit();
  else void page.generate(body(page.info, page.form, page.voices), "speaking");
}

/** Editing does not stream: one request, its file at the end */
async function edit(): Promise<void> {
  if (page.busy || !page.info) return;
  page.saveForm();
  page.busy = true;
  page.error = null;
  page.status = "editing";
  lastEdit = undefined;
  page.render();
  try {
    const j = (await client.edit(editBody(page.info, page.form) as never)) as EditAnswer;
    const data = (j.data ?? []).map((d) => (d.url ? { ...d, url: here(d.url) } : d));
    page.result = data[0] ?? null;
    lastEdit = j.regions;
    const n = j.nextsycl;
    page.status = `done: ${n.seconds.toFixed(1)} s of sound in ${n.took.toFixed(1)} s`;
    await page.refreshHistory();
  } catch (e) {
    const ph = page.progress?.phase;
    page.fail(ph ? `editing (${ph})` : "editing", e);
  }
  page.busy = false;
  page.render();
}

/** Put a result's text and settings back in the form */
export function reuse(s: Song): void {
  const f = page.form;
  f.mode = "speak";
  f.text = s.prompt;
  f.language = s.language ?? "";
  if (s.seed !== undefined) f.seed = s.seed;
  if (s.voice && page.info?.speech?.voices.includes(s.voice)) {
    f.source = "preset";
    f.voice = s.voice;
  }
  page.saveForm();
  page.render();
}
