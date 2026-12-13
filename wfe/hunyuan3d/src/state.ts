/** The page's state: the 3D kit's Page3d with this model's form, and what its button does. */
import { doneWords } from "../../kit3d/fmt.js";
import { Page3d } from "../../kit3d/page3d.js";
import { routes } from "../../kit3d/routes.js";
import { body, emptyForm, modeOf, problem } from "./request.js";
import type { Form } from "./request.js";

export const page = new Page3d<Form>("nshy3d", routes(), emptyForm(), { transient: ["pictures", "mesh", "meshName", "file"], closed: ["advanced"] });

export const missing = (): string | null => problem(page.info, page.form);

export function go(): void {
  if (!page.info || missing()) return;
  void page.run("generate", body(page.info, page.form), modeOf(page.info, page.form) === "paint" ? "painting the mesh" : "making the mesh", doneWords);
}
