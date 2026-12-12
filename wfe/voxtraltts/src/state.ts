/** The page's state: the kit's Page with Voxtral's form, the front door's enrolments, and what its buttons do. */
import { Page } from "../../kit/page.js";
import type { Song } from "../../kit/types.js";
import { enroll, enrollState, modelOf, open } from "./enroll.js";
import type { EnrollState } from "./enroll.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nsvxt", routes(), emptyForm(), { closed: ["advanced"] });

/** The door's enrolments (null: this page is not opened through the front door) */
export const enrolls: { state: EnrollState | null } = { state: null };

export const ready = (): boolean => canGo(page.info, page.form, page.voices);

export function go(): void {
  if (!page.info || !ready()) return;
  void page.generate(body(page.info, page.form), "speaking");
}

/** The enrolments again every few seconds while one has not ended (the voices too when one ends) */
export async function refreshEnroll(): Promise<void> {
  const before = (enrolls.state?.jobs ?? []).filter(open).map((j) => j.id);
  enrolls.state = await enrollState();
  const now = (enrolls.state?.jobs ?? []).filter(open);
  if (before.some((id) => !now.some((j) => j.id === id))) await page.refreshVoices();
  page.render();
  if (now.length) setTimeout(() => void refreshEnroll(), 3000);
}

/** Enroll a saved voice for this model: a front-door job that waits for a card (a minute or two once it runs) */
export async function enrollVoice(name: string): Promise<void> {
  const m = modelOf(enrolls.state, page.info?.arch);
  if (!m) return;
  if (!window.confirm(`Enroll ${name} for ${m.title ?? m.id}? (experimental: the voice is fitted on a GPU - a minute or two once a card is free)`)) return;
  try {
    await enroll(name, m.id);
    page.error = null;
    page.status = `enrolling ${name} for ${m.title ?? m.id}`;
  } catch (e) {
    page.fail("enrolling the voice", e);
  }
  await refreshEnroll();
}

/** Put a result's text, voice and seed back in the form */
export function reuse(s: Song): void {
  const f = page.form;
  f.text = s.prompt;
  f.voice = s.voice ?? "";
  f.language = s.language ?? "";
  if (s.seed !== undefined) f.seed = s.seed;
  page.saveForm();
  page.render();
}
