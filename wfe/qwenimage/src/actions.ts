/** What the buttons do: build the request from the form, send it, keep the results. */
import { api, RpcError } from "./api.js";
import { cfgRange, sizePresets, sizeRules, editsOn, lorasOn, maxPictures, samplerNames, stepsRange, takesNegativePrompt, transparentOn } from "./controls.js";
import { errorText, sizeToApply, takesNegative, targetOf } from "./describe.js";
import { render, saveDescribe, saveForm, state } from "./state.js";
import type { DescribeJob, Given, Picture } from "./types.js";
import { fitSize, ratioOf, snap } from "./util.js";

/** The first time the model is known: the form's empty fields take its defaults. */
export function adoptDefaults(): void {
  const d = state.info?.defaults;
  if (!d) return;
  const f = state.form;
  if (!f.sampler || !samplerNames().includes(f.sampler)) f.sampler = d.sampler;
  if (!f.schedule || !(state.info?.schedules ?? []).includes(f.schedule)) f.schedule = d.schedule;
  // a step count or guidance the loaded card does not allow (the form survives a reload, and cards differ): the card's own
  const sr = stepsRange();
  if (f.steps !== null && (f.steps < sr.min || f.steps > sr.max)) f.steps = null;
  const cr = cfgRange();
  if (!cr) f.cfg = null;
  else if (f.cfg !== null && (f.cfg < cr.min || f.cfg > cr.max)) f.cfg = null;
  if (!takesNegativePrompt()) f.negative = "";
  if (!transparentOn()) f.rgba = false;
  // LoRAs the server no longer offers drop out; one merged at start shows ticked
  const known = new Set((state.info?.loras ?? []).map((l) => l.id));
  for (const id of Object.keys(f.loras)) if (!known.has(id)) delete f.loras[id];
  if (!Object.keys(f.loras).length) {
    for (const l of state.info?.loras ?? []) if (l.loaded !== null) f.loras[l.id] = l.loaded;
  }
}

export function setAspect(a: number, b: number): void {
  const d = state.info?.defaults;
  const area = (d?.width ?? 1024) * (d?.height ?? 1024);
  const h = Math.sqrt((area * b) / a);
  const { grid: g, min } = sizeRules();
  state.form.width = snap((h * a) / b, g, min);
  state.form.height = snap(h, g, min);
  saveForm();
  render();
}

/** The size the form holds as a budget and a ratio: the budget of the preset it matches, else its own area. */
export function sizeNow(): { pixels: number; ratio: number } {
  const f = state.form;
  const s = sizePresets();
  const g = sizeRules().grid;
  const own = f.width / f.height;
  const ratio = (s?.ratios ?? []).map(ratioOf).find((r) => Math.abs(r - own) < 0.02) ?? own;
  const pixels = (s?.pixels ?? []).find((p) => { const [w, h] = fitSize(p, ratio, g); return w === f.width && h === f.height; });
  return { pixels: pixels ?? f.width * f.height, ratio };
}

/** A size from a budget at a ratio (either may be kept from the form's own). */
export function setBudget(pixels: number | null, ratio: number | null): void {
  const now = sizeNow();
  const r = sizeRules();
  const [w, h] = fitSize(pixels ?? now.pixels, ratio ?? now.ratio, r.grid, r.max);
  state.form.width = w;
  state.form.height = h;
  saveForm();
  render();
}

export function randomSeed(): void {
  state.form.seed = Math.floor(Math.random() * 1_000_000);
  saveForm();
  render();
}

/** Use a picture's prompt and seed again. */
export function reuse(p: Picture): void {
  state.form.prompt = p.prompt;
  state.form.seed = p.seed;
  saveForm();
  render();
}

/** A file (or blob) as an edit's picture: read as a data: URL, its size from the decoded image. */
export async function addPicture(blob: Blob, name: string): Promise<void> {
  const max = maxPictures();
  if (state.pictures.length >= max) {
    state.error = `at most ${max} pictures`;
    render();
    return;
  }
  state.pictures.push(await given(blob, name));
  render();
}

/** A blob as a Given: read as a data: URL, its size from the decoded image. */
async function given(blob: Blob, name: string): Promise<Given> {
  const url = await new Promise<string>((ok, fail) => {
    const r = new FileReader();
    r.onload = () => ok(String(r.result));
    r.onerror = () => fail(r.error);
    r.readAsDataURL(blob);
  });
  const size = await new Promise<[number, number]>((ok) => {
    const im = new Image();
    im.onload = () => ok([im.naturalWidth, im.naturalHeight]);
    im.onerror = () => ok([0, 0]);
    im.src = url;
  });
  return { url, name, w: size[0], h: size[1] };
}

/** A picture made here, as an edit's picture. */
export async function editPicture(p: Picture): Promise<void> {
  const b = await (await fetch(p.url)).blob();
  await addPicture(b, p.url.split("/").pop() ?? "picture.png");
  state.panels["create"] = true;
}

export function movePicture(i: number, by: number): void {
  const j = i + by;
  if (j < 0 || j >= state.pictures.length) return;
  const [p] = state.pictures.splice(i, 1);
  if (p) state.pictures.splice(j, 0, p);
  render();
}

export function removePicture(i: number): void {
  state.pictures.splice(i, 1);
  render();
}

export async function refreshHistory(): Promise<void> {
  try {
    state.history = await api.history();
    render();
  } catch {
    /* transient */
  } finally {
    state.historyLoaded = true;
    render();
  }
}

/** The request: only what the loaded card takes, and of that only what differs from the model's defaults. */
export function body(): Record<string, unknown> {
  const f = state.form;
  const d = state.info?.defaults;
  const editing = editsOn() && state.pictures.length > 0;
  const b: Record<string, unknown> = {
    model: state.info?.model, prompt: f.prompt.trim(), n: f.n, response_format: "url",
  };
  if (!editing || !state.sizeFromPictures) b.size = `${f.width}x${f.height}`;
  if (editing) {
    b.images = state.pictures.map((p) => p.url);
    // strength below 1 starts from the first picture, noised that far; with it, the pictures may stop conditioning (a plain img2img)
    if (f.strength < 1) {
      b.strength = f.strength;
      if (!f.reference) b.reference = false;
    }
  }
  if (f.steps && !stepsRange().fixed) b.steps = f.steps;
  if (f.seed !== null) b.seed = f.seed;
  if (takesNegativePrompt() && f.negative.trim()) b.negative_prompt = f.negative.trim();
  if (cfgRange() && f.cfg !== null && f.cfg !== d?.cfg) b.cfg = f.cfg;
  if (f.shift !== null && state.info?.shift !== false) b.shift = f.shift;
  if (f.sampler && f.sampler !== d?.sampler) b.sampler = f.sampler;
  if (f.schedule && f.schedule !== d?.schedule) b.schedule = f.schedule;
  if (f.rgba && transparentOn()) b.background = "transparent";
  const opts = Object.fromEntries(Object.entries(f.options).filter(([k, v]) =>
    v.trim() !== "" && (state.info?.options ?? []).some((o) => o.name === k)));
  if (Object.keys(opts).length) b.options = opts;
  if (lorasOn() && (state.info?.loras ?? []).length) b.loras = Object.entries(f.loras).map(([name, scale]) => ({ name, scale }));
  return b;
}

export async function generate(): Promise<void> {
  if (state.busy || !state.info || state.info.loading || !state.form.prompt.trim()) return;
  saveForm();
  state.busy = true;
  state.started = performance.now();
  state.error = null;
  state.status = "starting";
  render();
  try {
    const b = body();
    const j = await api.generate(b, "images" in b);
    const f = state.form;
    state.results = j.data.filter((d) => d.url).map((d) => ({
      url: d.url as string, prompt: d.revised_prompt, seed: d.seed, steps: j.nextsycl.steps, width: d.width ?? f.width, height: d.height ?? f.height,
      loras: j.nextsycl.loras, seconds: j.nextsycl.seconds, wh: j.nextsycl.wh, created: j.created,
    }));
    const wh = j.nextsycl.wh != null ? ` · ${j.nextsycl.wh.toFixed(2)} Wh` : "";
    state.status = `done in ${j.nextsycl.seconds.toFixed(1)} s${wh}`;
    await refreshHistory();
  } catch (e) {
    state.error = e instanceof Error ? e.message : String(e);
    state.status = "failed";
  }
  state.busy = false;
  state.started = null;
  render();
}

/* -- Describe: a picture to the prompt that would draw it (the front door's image.describe, through internal_api/describe) ----- */

/** The describers the front door offers; a server run alone has no such route, and the panel says so. */
export async function loadDescribers(): Promise<void> {
  try {
    state.describe.list = await api.describers();
  } catch (e) {
    state.describe.list = e instanceof RpcError && e.status === 404 ? "no" : state.describe.list;
    if (state.describe.list !== "no") state.describe.error = errorText(e instanceof RpcError ? e : { message: String(e) });
  }
  render();
}

/** A file, a pasted or dropped image as the picture to describe. */
export async function describePicture(blob: Blob, name: string): Promise<void> {
  const d = state.describe;
  d.picture = await given(blob, name);
  d.result = null;
  d.error = d.picture.w ? null : "that is not a picture the browser can read (PNG, JPEG or WebP)";
  d.used = null;
  state.panels["describe"] = true;
  render();
}

/** A picture made here, described. */
export async function describeMade(p: Picture): Promise<void> {
  await describePicture(await (await fetch(p.url)).blob(), p.url.split("/").pop() ?? "picture.png");
}

/** The request the form makes: only what differs from the server's defaults is sent. */
export function describeBody(): Record<string, unknown> {
  const d = state.describe;
  const f = d.form;
  const target = targetOf(f.target, state.info);
  const b: Record<string, unknown> = { image: d.picture?.url, target, detail: f.detail };
  if (f.describer && f.describer !== "best") b.describer = f.describer;
  if (f.maxWords) b.max_words = f.maxWords;
  if (f.negative && takesNegative(target, state.info)) b.include_negative = true;
  if (f.language.trim()) b.language = f.language.trim();
  if (f.instructions.trim()) b.instructions = f.instructions.trim();
  return b;
}

const ENDED = new Set(["done", "failed", "cancelled"]);

/** Send the picture as a job and follow it (once a second) until it ends; one runs at a time. */
export async function runDescribe(): Promise<void> {
  const d = state.describe;
  if (!d.picture || d.label) return;
  const label = `page-describe-${Date.now()}`;
  d.label = label;
  d.job = null;
  d.result = null;
  d.error = null;
  d.used = null;
  d.started = performance.now();
  saveDescribe();
  render();
  try {
    let job: DescribeJob = await api.describe({ ...describeBody(), label });
    while (d.label === label) {
      d.job = job;
      render();
      if (ENDED.has(job.state)) break;
      await new Promise((ok) => setTimeout(ok, 1000));
      job = await api.describeJob(label);
    }
    if (job.state === "done" && job.result) {
      d.result = job.result;
      d.prompt = job.result.prompt;
      d.negative = job.result.negative_prompt ?? "";
    } else {
      d.error = errorText(job.error ?? { code: job.state });
    }
  } catch (e) {
    d.error = errorText(e instanceof RpcError ? e : { message: String(e) });
  }
  if (d.label === label) d.label = null;
  d.started = null;
  render();
}

/** Stop the job by its label (a bare id is refused by the server: it would stop what is not ours). The loop sees the
 *  job end `cancelled`. */
export async function cancelDescribe(): Promise<void> {
  const label = state.describe.label;
  if (!label) return;
  try {
    await api.describeCancel(label);
  } catch (e) {
    state.describe.error = errorText(e instanceof RpcError ? e : { message: String(e) });
    render();
  }
}

/** The description into the form: the prompt (and the negative where this model reads one), and the size it suggests
 *  where the form's grid takes it. */
export function useDescription(): void {
  const d = state.describe;
  const r = d.result;
  if (!r) return;
  state.form.prompt = d.prompt.trim();
  const said = ["prompt"];
  if (d.negative.trim() && takesNegativePrompt()) {
    state.form.negative = d.negative.trim();
    said.push("negative");
  }
  const size = sizeToApply(r.suggested_size, targetOf(d.form.target, state.info), state.info);
  if (size) {
    [state.form.width, state.form.height] = size;
    said.push(`size ${size[0]}×${size[1]}`);
  }
  saveForm();
  d.used = `in the form: ${said.join(", ")}`;
  render();
}
