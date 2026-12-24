/** The page's state: the kit's Page with this model's form, and what its buttons do. */
import { Page } from "../../kit/page.js";
import type { Song } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nsmsfx", routes(), emptyForm(), { closed: ["advanced"] });

// the length starts at the model's own
page.onInfo = (i) => {
  if (page.form.seconds === 10 && i.defaults && i.defaults.seconds !== 10) page.form.seconds = i.defaults.seconds;
};

export const ready = (): boolean => canGo(page.info, page.form);

export function go(): void {
  if (!page.info || !ready()) return;
  void page.generate(body(page.info, page.form), "making the sound");
}

/** Put a sound's description, length and seed back in the form */
export function reuse(s: Song): void {
  page.form.prompt = s.prompt;
  if (s.seconds) page.form.seconds = Math.round(s.seconds * 10) / 10;
  if (s.seed !== undefined) page.form.seed = s.seed;
  page.saveForm();
  page.render();
}
