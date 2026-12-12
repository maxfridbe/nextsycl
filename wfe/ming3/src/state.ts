/** The page's state: the kit's Page with this model's form, and what its buttons do. */
import { Page } from "../../kit/page.js";
import type { Song } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nsming3", routes(), emptyForm(), { transient: ["refAudio", "refName"], closed: ["advanced"] });

page.onInfo = (i) => {
  if (page.form.seconds === 30 && i.defaults && i.defaults.seconds !== 30) page.form.seconds = i.defaults.seconds;
};

export const ready = (): boolean => canGo(page.info, page.form, page.voices);

export function go(): void {
  if (!page.info || !ready()) return;
  void page.generate(body(page.info, page.form, page.voices), "speaking");
}

/** Put a result's text and settings back in the form */
export function reuse(s: Song): void {
  const f = page.form;
  f.text = s.prompt;
  f.language = s.language ?? "";
  if (s.seed !== undefined) f.seed = s.seed;
  if (f.mode === "voice" && s.voice) f.voice = s.voice;
  if ((f.mode === "design" || f.mode === "delivery") && s.instructions) f.instructions = s.instructions;
  page.saveForm();
  page.render();
}
