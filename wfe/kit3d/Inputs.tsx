/** What a 3D page takes in: pictures of an object (one, or several views for a multi-view model), a mesh (a file, or one in
 *  the output directory), and the engine's own options. Each is controlled by its page and knows no model. */
import { jsx } from "./jsx.js";
import { NumberField, SelectField } from "../kit/Fields.js";
import { addPictures, readFile } from "./page3d.js";
import { nextSide, SIDES, visibleOptions } from "./request.js";
import { baseName, kilo } from "./fmt.js";
import type { OptSpec } from "./request.js";
import type { Info, Made, Pic } from "./types.js";

/** What Pictures needs of its page */
export interface PicHost {
  form: { pictures: Pic[] };
  info: Info | null;
  render(): void;
}

export function Pictures(props: { page: PicHost; label?: string; hint?: string; max?: number }) {
  const page = props.page;
  const max = Math.max(props.max ?? page.info?.abilities?.views ?? 1, 1);
  const multi = max > 1;
  const label = props.label ?? (multi ? `pictures of the object (up to ${max} views)` : "a picture of the object");
  return (
    <div class="pictures">
      <div class="lab">{label}<span class="hint">{props.hint ?? "a plain or transparent background works best"}</span></div>
      <div class="views">
        {page.form.pictures.map((p, i) => (
          <div class="view">
            <button type="button" class="tbtn x" on={{ click: () => { page.form.pictures.splice(i, 1); page.render(); } }}>✕</button>
            <img attrs={{ src: p.data, alt: p.name }} />
            {multi
              ? <select class="sel" on={{ change: (e: Event) => { p.side = (e.target as HTMLSelectElement).value; } }}>
                  {SIDES.map((s) => <option attrs={{ value: s }} props={{ selected: s === p.side }}>{s}</option>)}
                </select>
              : null}
          </div>
        ))}
      </div>
      <label class="drop" on={{
        dragover: (e: DragEvent) => { e.preventDefault(); (e.currentTarget as HTMLElement).classList.add("over"); },
        dragleave: (e: DragEvent) => (e.currentTarget as HTMLElement).classList.remove("over"),
        drop: (e: DragEvent) => { e.preventDefault(); (e.currentTarget as HTMLElement).classList.remove("over"); if (e.dataTransfer) void addPictures(page, e.dataTransfer.files, nextSide, max); },
      }}>
        <input attrs={{ type: "file", accept: "image/png,image/jpeg,image/webp", multiple: multi }} style={{ display: "none" }}
               on={{ change: (e: Event) => { const fl = (e.target as HTMLInputElement).files; if (fl) void addPictures(page, fl, nextSide, max); } }} />
        drop {multi ? "pictures" : "a picture"} here, or click to choose (PNG, JPEG, WebP)
      </label>
    </div>
  );
}

/** What MeshPick needs of its page */
export interface MeshHost {
  form: { mesh: string; meshName: string; file: string };
  meshes: Made[];
  render(): void;
  saveForm(): void;
}

/** The mesh a request works on: a file (GLB or OBJ), or one already in the output directory (`only` keeps those the model can
 *  use: a rigged one for an animator) */
export function MeshPick(props: { page: MeshHost; label: string; hint?: string; only?: (m: Made) => boolean; none?: string }) {
  const page = props.page;
  const f = page.form;
  const list = page.meshes.filter((m) => (m.kind ?? "mesh") === "mesh" && (props.only ? props.only(m) : true));
  return (
    <div class="meshpick">
      <div class="lab">{props.label}<span class="hint">{props.hint ?? "GLB or OBJ, or one made here"}</span></div>
      <div class="row">
        <input attrs={{ type: "file", accept: ".glb,.obj,model/gltf-binary" }}
               on={{ change: async (e: Event) => {
                 const fl = (e.target as HTMLInputElement).files;
                 if (!fl?.[0]) return;
                 f.mesh = await readFile(fl[0]);
                 f.meshName = fl[0].name;
                 f.file = "";
                 page.render();
               } }} />
        <select class="sel" on={{ change: (e: Event) => { f.file = (e.target as HTMLSelectElement).value; if (f.file) { f.mesh = ""; f.meshName = ""; } page.render(); } }}>
          <option attrs={{ value: "" }}>{props.none ?? "…or one made here"}</option>
          {list.map((m) => {
            const name = baseName(m.url, "");
            const what = [m.model, m.triangles ? `${kilo(m.triangles)} tris` : "", m.textured ? "textured" : "", m.rigged ? `${m.rigged} bones` : "", m.animated ? "animated" : ""].filter(Boolean).join(" · ");
            return <option attrs={{ value: name }} props={{ selected: f.file === name }}>{`${name} (${what})`}</option>;
          })}
        </select>
        {f.meshName ? <span class="hint">{f.meshName}</span> : null}
      </div>
    </div>
  );
}

/** What Options needs of its page */
export interface OptHost {
  info: Info | null;
  form: { options: Record<string, string> };
  setOption(name: string, v: string): void;
}

/** The engine's own options this page's model takes (`specs`) and the loaded engine lists: each as the field its kind says.
 *  The engine's own help is the field's tooltip. */
export function Options(props: { page: OptHost; specs: OptSpec[] }) {
  const page = props.page;
  const help = (n: string) => page.info?.options?.find((o) => o.name === n)?.help ?? "";
  const specs = visibleOptions(props.specs, page.info);
  if (!specs.length) return null;
  return (
    <div class="row">
      {specs.map((s) => {
        const v = page.form.options[s.name] ?? "";
        switch (s.kind) {
          case "number":
            return <NumberField label={s.label} value={v === "" ? null : Number(v)} nullable title={help(s.name)} placeholder={s.placeholder ?? ""}
                                {...(s.min !== undefined ? { min: s.min } : {})} {...(s.max !== undefined ? { max: s.max } : {})}
                                step={s.step === "any" ? 0.0001 : s.step ?? 1}
                                onChange={(x) => page.setOption(s.name, x === null ? "" : String(x))} />;
          case "choice":
            return <SelectField label={s.label} value={v} title={help(s.name)} options={[["", "default"], ...s.choices]} onChange={(x) => page.setOption(s.name, x)} />;
          case "flag":
            return (
              <label class="inline" attrs={{ title: help(s.name) }}>
                <input attrs={{ type: "checkbox" }} props={{ checked: v === "1" }} on={{ change: (e: Event) => page.setOption(s.name, (e.target as HTMLInputElement).checked ? "1" : "") }} /> {s.label}
              </label>
            );
          case "range": {
            const cur = v === "" ? s.def : Number(v);
            return (
              <label attrs={{ title: help(s.name) }}>{s.label}
                <span class="slide">
                  <input attrs={{ type: "range", min: s.min, max: s.max, step: s.step }} props={{ value: String(cur) }}
                         on={{ input: (e: Event) => page.setOption(s.name, (e.target as HTMLInputElement).value) }} />
                  <b>{`${Math.round(cur * 100)} %`}</b>
                </span>
              </label>
            );
          }
        }
      })}
    </div>
  );
}

/** A checkbox */
export function Check(props: { label: string; checked: boolean; title?: string; onChange: (v: boolean) => void }) {
  return (
    <label class="inline" attrs={{ title: props.title ?? "" }}>
      <input attrs={{ type: "checkbox" }} props={{ checked: props.checked }} on={{ change: (e: Event) => props.onChange((e.target as HTMLInputElement).checked) }} /> {props.label}
    </label>
  );
}
