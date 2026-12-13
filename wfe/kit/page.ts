/** The state and actions every audio page has, in one object (H3's scheme: components read it, actions mutate it and call
 *  render()). A model's page makes one with its own form type:
 *
 *    export const page = new Page<Form>("nsq3t", routes(), initialForm, { transient: ["refAudio"] });
 *
 *  and writes its own view, its form and its request body; it never re-implements the polling, the generate/cancel
 *  flow, the history, the saved voices or the panels. */
import { generateStreamed, here, Player } from "./api.js";
import type { AudioRoutes } from "./api.js";
import { load, save } from "./store.js";
import { setRepaint } from "./More.js";
import type { GenAnswer, Gpu, Info, Progress, SavedVoice, Song, StepError } from "./types.js";

export interface PageOptions {
  /** form fields not kept across reloads (a recording is too big) */
  transient?: string[];
  /** panel ids closed until opened (the rest start open) */
  closed?: string[];
}

export class Page<F extends object> {
  info: Info | null = null;
  progress: Progress | null = null;
  gpu: Gpu | null = null;
  /** what THIS model made (the server lists its own model's sound only), newest first */
  history: Song[] = [];
  historyLoaded = false;
  voices: SavedVoice[] = [];
  /** the last request's sound */
  result: Song | null = null;
  busy = false;
  status = "idle";
  error: StepError | null = null;
  panels: Record<string, boolean> = {};
  /** history entries whose lyrics/text are shown, by url */
  shown: Record<string, boolean> = {};
  form: F;
  /** called with the model's info each time it changes (set form defaults from it) */
  onInfo: (i: Info) => void = () => {};
  private paint: () => void = () => {};
  private readonly closed: Set<string>;

  constructor(readonly key: string, readonly routes: AudioRoutes, form: F, private opts: PageOptions = {}) {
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

  /** The form survives a reload (the text, every setting) but for the transient fields. */
  saveForm(): void {
    const keep = { ...this.form } as Record<string, unknown>;
    for (const k of this.opts.transient ?? []) delete keep[k];
    save(`${this.key}.form`, keep);
  }
  restore(): void {
    this.panels = load<Record<string, boolean>>(`${this.key}.panels`, {});
    const f = load<Partial<F> | null>(`${this.key}.form`, null);
    if (f) this.form = { ...this.form, ...f };
  }
  /** Change a form field, keep the form, repaint */
  set<K extends keyof F>(k: K, v: F[K]): void {
    this.form[k] = v;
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
      // asleep (it went for idleness; polling does not wake it): not an error, the next request loads it
      if (!String(e).includes("asleep") && !this.busy) this.error = { step: "connecting", message: `the server does not answer (${String(e)})` };
    }
    this.render();
    setTimeout(() => void this.pollInfo(), this.info?.defaults ? 30000 : 1500);
  }
  /** The request running: often while one runs, rarely when idle. */
  async pollProgress(): Promise<void> {
    try {
      this.progress = (await this.routes.progress()) as Progress;
    } catch {
      /* transient */
    }
    this.render();
    setTimeout(() => void this.pollProgress(), this.busy || this.progress?.busy ? 500 : 3000);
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

  /* -- history and saved voices --------------------------------------------------------------------- */

  async refreshHistory(): Promise<void> {
    try {
      const j = (await this.routes.history()) as { data: Song[] };
      this.history = j.data.map((s) => ({ ...s, url: here(s.url) }));
    } catch {
      /* transient */
    } finally {
      this.historyLoaded = true;
      this.render();
    }
  }
  async refreshVoices(): Promise<void> {
    try {
      this.voices = ((await this.routes.voices()) as { data: SavedVoice[] }).data;
      this.render();
    } catch {
      /* a server without an output directory */
    }
  }
  /** Ask for a name and save a voice: the recording picked (with its transcript), or a file made here. */
  async saveVoice(from: { sample?: string; text?: string; file?: string; description?: string | null }): Promise<void> {
    const name = (window.prompt("Save this voice as (lowercase letters, digits, - and _):") ?? "").trim();
    if (!name) return;
    try {
      const body: Record<string, unknown> = { name };
      if (from.sample) body.sample = from.sample;
      if (from.file) body.file = from.file;
      if (from.text) body.text = from.text;
      if (from.description) body.description = from.description;
      const v = (await this.routes.voiceAdd(body as never)) as SavedVoice;
      this.status = `saved voice ${v.name} (${v.seconds.toFixed(1)} s)`;
      this.error = null;
      await this.refreshVoices();
    } catch (e) {
      this.fail("saving the voice", e);
      this.render();
    }
  }
  async deleteVoice(name: string, gone?: () => void): Promise<void> {
    if (!window.confirm(`Delete the saved voice ${name}?`)) return;
    try {
      await this.routes.voiceRemove({ name } as never);
      gone?.();
      await this.refreshVoices();
    } catch (e) {
      this.fail("deleting the voice", e);
      this.render();
    }
  }

  /* -- a request ------------------------------------------------------------------------------------ */

  /** Send `body` (the page builds it from its form: the speech route takes songs too) and keep the result. A streaming
   *  engine's speech plays as it is made. `step` names what the request does, for an error ("speaking", "composing"). */
  async generate(body: Record<string, unknown>, step: string): Promise<void> {
    if (this.busy || !this.info) return;
    this.saveForm();
    this.busy = true;
    this.error = null;
    this.status = "starting";
    this.render();
    const live = this.info.speech && this.info.streams ? new Player(this.info.defaults?.rate ?? 24000) : null;
    try {
      const t0 = performance.now();
      let first: number | null = null;
      const j: GenAnswer = live
        ? await generateStreamed(body, (b64) => {
          if (first === null) {
            first = (performance.now() - t0) / 1000;
            this.status = `playing (first sound after ${first.toFixed(2)} s)`;
            this.render();
          }
          live.push(b64);
        })
        : await this.send(body);
      this.result = j.data[0] ?? null;
      const n = j.nextsycl;
      const wh = n.wh != null ? ` · ${n.wh.toFixed(2)} Wh` : "";
      const fs = first !== null ? ` · first sound after ${(first as number).toFixed(2)} s` : "";
      this.status = `done: ${n.seconds.toFixed(1)} s of sound in ${n.took.toFixed(1)} s (${(n.seconds / Math.max(n.took, 1e-6)).toFixed(2)}× real time)${wh}${fs}`;
      await this.refreshHistory();
    } catch (e) {
      // the phase it was in names the failing step: "speaking: decoding window 3/5"
      const ph = this.progress?.phase;
      this.fail(ph ? `${step} (${ph})` : step, e);
      live?.stop();
    }
    this.busy = false;
    this.render();
  }

  private async send(body: Record<string, unknown>): Promise<GenAnswer> {
    const j = (await this.routes.speech(body as never)) as GenAnswer;
    return { ...j, data: (j.data ?? []).map((d) => (d.url ? { ...d, url: here(d.url) } : d)) };
  }

  async cancel(): Promise<void> {
    this.status = "cancelling";
    this.render();
    await this.routes.cancel({});
  }
}
