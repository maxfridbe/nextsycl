/** The state and actions every 3D page has, in one object (H3's scheme, as wfe/kit's Page: components read it, actions mutate
 *  it and call render()). A model's page makes one with its own form type:
 *
 *    export const page = new Page3d<Form>("nsh3d", routes(), emptyForm(), { transient: ["pictures", "mesh"] });
 *
 *  and writes its own view and its request body; it never re-implements the polling, the request flow, the history, the
 *  viewer's toggles or the panels. */
import { setRepaint } from "../kit/More.js";
import { load, save } from "../kit/store.js";
import { here } from "./api.js";
import type { Routes3d } from "./api.js";
import type { Answer, Gpu, Info, Made, Pic, Progress, StepError, ViewState } from "./types.js";

export interface PageOptions {
  /** form fields not kept across reloads (a picture or a mesh is too big) */
  transient?: string[];
  /** panel ids closed until opened (the rest start open) */
  closed?: string[];
}

/** A link the server gave, made relative to the page */
const local = (m: Made): Made => ({ ...m, url: here(m.url), ...(m.picture ? { picture: here(m.picture) } : {}) });

export class Page3d<F extends object> {
  info: Info | null = null;
  progress: Progress | null = null;
  gpu: Gpu | null = null;
  /** what THIS model made (the server lists its own model's results only), newest first */
  history: Made[] = [];
  /** every mesh in the output directory, whoever made it: what a mesh input can be picked from */
  meshes: Made[] = [];
  historyLoaded = false;
  /** the result in the viewer */
  shown: Made | null = null;
  /** what the viewer says about it once loaded */
  stats = "";
  view: ViewState = { wire: false, flat: false, skeleton: true, playing: true };
  busy = false;
  status = "idle";
  error: StepError | null = null;
  panels: Record<string, boolean> = {};
  form: F;
  /** called with the model's info each time it changes (set form defaults from it) */
  onInfo: (i: Info) => void = () => {};
  private paint: () => void = () => {};
  private readonly closed: Set<string>;

  constructor(readonly key: string, readonly routes: Routes3d, form: F, private opts: PageOptions = {}) {
    this.form = form;
    this.closed = new Set(opts.closed ?? ["advanced"]);
  }

  /* -- rendering and persistence -------------------------------------------------------------------- */

  onRender(fn: () => void): void {
    this.paint = fn;
    setRepaint(fn);
  }
  render(): void {
    this.paint();
  }

  panelOpen(id: string): boolean {
    const v = this.panels[id];
    return v === undefined ? !this.closed.has(id) : v;
  }
  togglePanel(id: string): void {
    this.panels[id] = !this.panelOpen(id);
    save(`${this.key}.panels`, this.panels);
    this.render();
  }

  /** The settings survive a reload, but for the transient fields (the pictures and the mesh). */
  saveForm(): void {
    const keep = { ...this.form } as Record<string, unknown>;
    for (const k of this.opts.transient ?? []) delete keep[k];
    save(`${this.key}.form`, keep);
    save(`${this.key}.view`, this.view);
  }
  restore(): void {
    this.panels = load<Record<string, boolean>>(`${this.key}.panels`, {});
    const f = load<Partial<F> | null>(`${this.key}.form`, null);
    if (f) this.form = { ...this.form, ...f };
    this.view = { ...this.view, ...load<Partial<ViewState>>(`${this.key}.view`, {}) };
  }
  /** Change a form field, keep the form, repaint */
  set<K extends keyof F>(k: K, v: F[K]): void {
    this.form[k] = v;
    this.saveForm();
    this.render();
  }
  /** Set (or clear, with "") one of the engine's own options */
  setOption(name: string, v: string): void {
    const o = (this.form as unknown as { options: Record<string, string> }).options;
    if (v === "") delete o[name];
    else o[name] = v;
    this.saveForm();
    this.render();
  }
  toggleView(k: keyof ViewState): void {
    this.view[k] = !this.view[k];
    this.saveForm();
    this.render();
  }

  /* -- errors that name their step ------------------------------------------------------------------ */

  fail(step: string, e: unknown): void {
    const message = e instanceof Error ? e.message : String(e);
    this.error = message === "cancelled" ? null : { step, message };
    this.status = message === "cancelled" ? "cancelled" : "failed";
  }

  /* -- polling -------------------------------------------------------------------------------------- */

  /** The model and its options; until the server has answered them (it does not while a request runs), again soon. */
  async pollInfo(): Promise<void> {
    try {
      const i = (await this.routes.info()) as Info;
      // a busy server answers only its model's name: keep what is known
      if (i.defaults || !this.info) {
        this.info = i;
        this.onInfo(i);
      }
      if (this.error?.step === "connecting") this.error = null;
    } catch (e) {
      if (!String(e).includes("asleep") && !this.busy) this.error = { step: "connecting", message: `the server does not answer (${String(e)})` };
    }
    this.render();
    setTimeout(() => void this.pollInfo(), this.info?.defaults ? 30000 : 1500);
  }
  /** The request running: often while one runs, rarely when idle. A request from elsewhere (the API) that ends puts its result in the history. */
  async pollProgress(): Promise<void> {
    try {
      const was = !!this.progress?.busy;
      this.progress = (await this.routes.progress()) as Progress;
      if (was && !this.progress.busy && !this.busy) void this.refreshHistory();
    } catch {
      /* transient */
    }
    this.render();
    setTimeout(() => void this.pollProgress(), this.busy || this.progress?.busy ? 700 : 3000);
  }
  async pollGpu(): Promise<void> {
    try {
      this.gpu = (await this.routes.gpu()) as Gpu;
    } catch {
      /* transient */
    }
    this.render();
    setTimeout(() => void this.pollGpu(), 3000);
  }

  /* -- history -------------------------------------------------------------------------------------- */

  async refreshHistory(): Promise<void> {
    try {
      const j = (await this.routes.history()) as { data: Made[]; meshes?: Made[] };
      this.history = j.data.map(local);
      this.meshes = (j.meshes ?? []).map(local);
      if (!this.shown && this.history[0]) this.shown = this.history[0];
    } catch {
      /* transient */
    } finally {
      this.historyLoaded = true;
      this.render();
    }
  }
  show(m: Made): void {
    this.shown = m;
    this.render();
  }

  /* -- a request ------------------------------------------------------------------------------------ */

  /** Send `body` to model3d.generate (`call` "generate") or model3d.rig ("rig") and show the result. `step` names what the
   *  request does, for an error ("making the mesh", "rigging"). `say` words the status line from the result. */
  async run(call: "generate" | "rig", body: Record<string, unknown>, step: string, say: (m: Made | undefined, secs: number) => string): Promise<void> {
    if (this.busy || !this.info) return;
    this.saveForm();
    this.busy = true;
    this.error = null;
    this.status = `${step}…`;
    this.render();
    const t0 = performance.now();
    try {
      const a = (await (call === "rig" ? this.routes.rig(body as never) : this.routes.generate(body as never))) as Answer;
      const made = a.data[0] ? local(a.data[0]) : undefined;
      if (made) this.shown = made;
      this.status = say(made, (performance.now() - t0) / 1000);
      await this.refreshHistory();
    } catch (e) {
      // the phase it was in names the failing step: "making the mesh (shape)"
      const ph = this.progress?.phase;
      this.fail(ph ? `${step} (${ph})` : step, e);
    }
    this.busy = false;
    this.render();
  }

  async cancel(): Promise<void> {
    this.status = "cancelling…";
    this.render();
    await this.routes.cancel({});
  }
}

/** The pictures of a form: add the files chosen or dropped (sides guessed in order), up to what the model takes; one only
 *  replaces the one before */
export async function addPictures(page: { form: { pictures: Pic[] }; info: Info | null; render(): void }, files: FileList | File[], side: (p: Pic[]) => string,
                                  most?: number): Promise<void> {
  const max = Math.max(most ?? page.info?.abilities?.views ?? 1, 1);
  for (const f of Array.from(files)) {
    if (!f.type.startsWith("image/")) continue;
    if (max === 1) page.form.pictures = [];
    if (page.form.pictures.length >= max) break;
    page.form.pictures.push({ name: f.name, data: await readFile(f), side: side(page.form.pictures) });
  }
  page.render();
}

/** A file as a data: URL */
export function readFile(f: File): Promise<string> {
  return new Promise((ok, bad) => {
    const r = new FileReader();
    r.onload = () => ok(String(r.result));
    r.onerror = () => bad(r.error);
    r.readAsDataURL(f);
  });
}
