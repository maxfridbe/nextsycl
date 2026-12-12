/** The page's state: the kit's Page with VibeVoice's form (the script and each speaker's voice), and what its buttons do. */
import { Page } from "../../kit/page.js";
import type { Song } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nsvv", routes(), emptyForm(), { transient: ["refs", "refNames"], closed: ["advanced"] });

// the form starts at the model's own length (the most; the model ends the speech itself)
page.onInfo = (i) => {
  if (page.form.seconds === 600 && i.defaults && i.defaults.seconds !== 600) page.form.seconds = i.defaults.seconds;
};

export const ready = (): boolean => canGo(page.info, page.form);

export function go(): void {
  if (!page.info || !ready()) return;
  void page.generate(body(page.info, page.form, page.voices), "speaking");
}

/** Put a result's script and seed back in the form */
export function reuse(s: Song): void {
  page.form.text = s.prompt;
  if (s.seed !== undefined) page.form.seed = s.seed;
  page.saveForm();
  page.render();
}
