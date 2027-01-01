import { doneWords } from "../../kit3d/fmt.js";
import { Page3d, readFile } from "../../kit3d/page3d.js";
import { routes } from "../../kit3d/routes.js";
import { body, controls, emptyForm, problem } from "./request.js";

export const page = new Page3d("nsdirect3d", routes(), emptyForm(), {
  transient: ["pictures", "guide", "albedo", "mesh", "meshName", "file"],
});
let reading = false;
let selection = 0;
export const missing = (): string | null => reading ? "Reading the mesh…" : problem(page.info, page.form);

export function selectMesh(file: string): void {
  selection++;
  reading = false;
  Object.assign(page.form, { file, mesh: "", meshName: "" });
  page.render();
}

export async function upload(input: HTMLInputElement): Promise<void> {
  const file = input.files?.[0];
  if (!file) return;
  input.value = "";
  reading = true;
  const id = ++selection;
  page.render();
  try {
    const mesh = await readFile(file);
    if (id !== selection) return;
    Object.assign(page.form, { mesh, meshName: file.name, file: "" });
  } catch (e) {
    if (id === selection) page.fail("reading the mesh", e);
  } finally {
    if (id === selection) reading = false;
    page.render();
  }
}

export function go(): void {
  if (!page.info || missing()) return;
  const step = controls(page.info, page.form).geometry ? "generating geometry" : "baking albedo";
  void page.run("generate", body(page.info, page.form), step, doneWords);
}
