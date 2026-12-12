/** The page's state: the kit's Page (info, GPU, saved voices, panels) with Haru's form, and the conversation (kit/converse.ts). */
import { Page } from "../../kit/page.js";
import { Conversation } from "../../kit/converse.js";
import { routes } from "./gen/routes.js";
import { canStart, emptyForm, lockstep, session } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nsharu", routes(), emptyForm(), { transient: ["refAudio", "refName"], closed: ["advanced"] });

export const conv = new Conversation(() => page.render(), () => lockstep(page.info), (rate) => session(page.info, page.form, page.voices, rate));

export const ready = (): boolean => canStart(page.info, page.form, page.voices);

export function start(): void {
  if (!ready()) return;
  page.saveForm();
  void conv.start();
}
