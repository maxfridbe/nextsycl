/** The page's state: the kit's Page with this model's form, and what its buttons do. */
import { Page } from "../../kit/page.js";
import type { Song } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nsvcp2", routes(), emptyForm(), { transient: ["refAudio", "refName"], closed: ["advanced"] });

// the form starts at the model's own length
page.onInfo = (i) => {
  if (page.form.seconds === 60 && i.defaults && i.defaults.seconds !== 60) page.form.seconds = i.defaults.seconds;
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
  if (s.seed !== undefined) f.seed = s.seed;
  if (s.instructions) f.instructions = s.instructions;
  page.saveForm();
  page.render();
}
