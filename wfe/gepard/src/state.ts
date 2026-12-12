/** The page's state: the kit's Page with Gepard's form, and what its buttons do. */
import { Page } from "../../kit/page.js";
import type { Song } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nsgp", routes(), emptyForm(), { transient: ["refAudio", "refName"], closed: ["advanced"] });

export const ready = (): boolean => canGo(page.info, page.form);

export function go(): void {
  if (!page.info || !ready()) return;
  void page.generate(body(page.info, page.form), "speaking");
}

/** Put a result's text, voice and seed back in the form */
export function reuse(s: Song): void {
  const f = page.form;
  f.text = s.prompt;
  if (s.voice) f.voice = s.voice;
  if (s.seed !== undefined) f.seed = s.seed;
  page.saveForm();
  page.render();
}
