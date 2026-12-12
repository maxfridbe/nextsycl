/** The page's state: the kit's Page with this model's form, and what its buttons do. */
import { Page } from "../../kit/page.js";
import type { Song } from "../../kit/types.js";
import { routes } from "./gen/routes.js";
import { body, canGo, emptyForm } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nsyue2", routes(), emptyForm(), { transient: ["source", "sourceName"], closed: ["advanced"] });

// the most the song may run starts at the model's own
page.onInfo = (i) => {
  if (page.form.seconds === 360 && i.defaults && i.defaults.seconds !== 360) page.form.seconds = i.defaults.seconds;
};

export const ready = (): boolean => canGo(page.info, page.form);

export function go(): void {
  if (!page.info || !ready()) return;
  void page.generate(body(page.info, page.form), "composing");
}

/** Put a song's style, lyrics and seed back in the form */
export function reuse(s: Song): void {
  page.form.prompt = s.prompt;
  page.form.lyrics = s.lyrics;
  if (s.seed !== undefined) page.form.seed = s.seed;
  page.saveForm();
  page.render();
}

/** Sing a song's score again: it goes in as the score to sing over, with its seed and style - change the lyrics (or the chords)
 *  and the melody stays. The recording, if one is picked, is let go: a score and a recording are one or the other. */
export function singAgain(s: Song): void {
  if (!s.score) return;
  const f = page.form;
  f.abc = s.score;
  f.prompt = s.prompt;
  f.lyrics = s.lyrics;
  if (s.seed !== undefined) f.seed = s.seed;
  f.source = "";
  f.sourceName = "";
  f.scoreOnly = false;
  if (f.cot === "off") f.cot = "";
  page.saveForm();
  page.render();
}
