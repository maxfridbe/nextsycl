/** The page's state: the kit's Page (info, GPU, saved voices, panels) with Sophon's form, and the conversation (kit/converse.ts). */
import { Page } from "../../kit/page.js";
import { Conversation } from "../../kit/converse.js";
import { routes } from "./gen/routes.js";
import { canStart, emptyForm, session } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page<Form>("nssophon", routes(), emptyForm(), { transient: ["refAudio", "refName", "say"], closed: ["advanced"] });

// a turn-taking model: it answers when you have finished, and stops when you cut in
export const conv = new Conversation(() => page.render(), () => false, (rate) => session(page.info, page.form, page.voices, rate));

export const ready = (): boolean => canStart(page.info);

export function start(): void {
  if (!ready()) return;
  page.saveForm();
  void conv.start();
}

/** The voice, the language: the model takes them at once while a conversation runs */
export function change<K extends keyof Form>(k: K, v: Form[K]): void {
  page.set(k, v);
  conv.update();
}

/** A turn typed as text */
export function say(): void {
  const t = page.form.say.trim();
  if (!t) return;
  conv.say(t);
  page.form.say = "";
  page.render();
}
