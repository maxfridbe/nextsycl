/** ZONOS3-Mini's page: 27 preset voices or a recording to clone (by its speaker embedding: no transcript), its inline markup (pauses,
 *  [start], IPA, steering spans) with helpers for the ones that take a value, the steering of the whole take, the model's own
 *  conditions and sampling, and editing a recording's words. No instructions, no design, no transcript for the clone, no steps (it has
 *  no flow stage: its cfg is speaker guidance). Every option shown is one the engine lists in info.options. */
import { jsx } from "../jsx.js";
import { mss, pretty } from "../../../kit/fmt.js";
import { ChipSelect, GoRow, NumberField, SeedField, SelectField } from "../../../kit/Fields.js";
import { History } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { SoundCard } from "../../../kit/History.js";
import { insertTag, TagText, Labelled } from "../../../kit/TagText.js";
import type { TagSpec } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices, VoicePresets } from "../../../kit/Voices.js";
import type { Info } from "../../../kit/types.js";
import { canEdit, choices, setControl, SPAN_IDS, toggleStart, VOICE_IDS, wrapSteer } from "../request.js";
import { go, lastEdit, page, ready, reuse } from "../state.js";

/** The markup the model reads (model-cards/audio/zonos3-mini.yml annotations: verified there; the pause is said as about half what is asked
 *  at the longest) */
const TAGS: TagSpec[] = [
  { tag: "[pause 0.25]", hint: "a pause after the word (nominally 0.25 s; the model has four buckets)" },
  { tag: "[pause 0.5]", hint: "a pause after the word (nominally 0.5 s)" },
  { tag: "[pause 1]", hint: "a pause after the word (nominally 1 s)" },
  { tag: "[pause 2]", hint: "a pause after the word (nominally 2 s; the model says it as about half a second)" },
];

/** The presets' own words (model-cards/guides/zonos3.md); any voice speaks any language, its own is its most natural */
const VOICE_HINTS: Record<string, string> = {
  savannah: "American, female (the default)", wyatt: "American, male", rupert: "British", imogen: "British", cillian: "Irish, male", jett: "energetic, male",
  morgana: "a witch", sakura: "anime, female", thaddeus: "announcer", willow: "ASMR", gaspard: "French", liesel: "German", wolfgang: "German",
  ananya: "Hindi", arjun: "Hindi", ginevra: "Italian", lorenzo: "Italian", minjun: "Korean", seoyeon: "Korean", haoran: "Mandarin", meilin: "Mandarin",
  leonor: "Portuguese", thiago: "Portuguese", rodrigo: "Spanish", ximena: "Spanish", chaitanya: "Telugu", sravya: "Telugu", none: "no voice (unconditioned)",
};

/** ZONOS3 draws 15 frames a second of speech (ten codebooks each); the ZAC codec decodes them */
const FPS = 15;
const PHASES: PhaseSpec[] = [
  { id: "voice", say: () => "reading the voice" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the backbone, a frame at a time" },
  { id: "decode", say: (at, of) => `decoding part ${at}/${of}` },
  { id: "align", say: () => "finding the words in the recording, then saying the changes" },
];

const set = page.set.bind(page);
const setOpt = (n: string, v: string): void => { page.form.options[n] = v; page.saveForm(); page.render(); };
const has = (info: Info, name: string): boolean => (info.options ?? []).some((o) => o.name === name);

/** One of the engine's options as the field its example value suggests; `title` is the engine's own help */
function Opt(info: Info, name: string, label: string, hint: string, o?: { min?: number; max?: number; step?: number }) {
  const opt = (info.options ?? []).find((x) => x.name === name);
  if (!opt) return null;
  const v = page.form.options[name] ?? "";
  const ch = choices(info.options, name);
  const title = `${hint}${hint ? " - " : ""}${opt.help}`;
  if (ch.length) return <SelectField label={label} value={v} title={title} options={[["", `default`], ...ch.map((c): [string, string] => [c, c])]} onChange={(x) => setOpt(name, x)} />;
  const numeric = Number.isFinite(Number(opt.value));
  return (
    <label attrs={{ title }}>{label}
      <input attrs={{ type: "number", step: o?.step ?? "any", min: o?.min ?? "", max: o?.max ?? "", placeholder: numeric ? opt.value : hint }} props={{ value: v }}
             on={{ change: (e: Event) => setOpt(name, (e.target as HTMLInputElement).value.trim()) }} />
    </label>
  );
}

/** The helpers for the markup that takes a value: [start], [ipa ...], [steer ID=DOSE]...[/steer] */
function MarkupHelpers() {
  const f = page.form;
  const el = (): HTMLTextAreaElement | null => document.getElementById("zn-text") as HTMLTextAreaElement | null;
  const keep = { mousedown: (e: Event) => e.preventDefault() };
  const wrap = (): void => {
    const t = el();
    const r = wrapSteer(f.text, t?.selectionStart ?? f.text.length, t?.selectionEnd ?? f.text.length, f.steerId, f.steerDose);
    set("text", r.text);
    requestAnimationFrame(() => { const x = el(); if (x) { x.focus(); x.setSelectionRange(r.caret, r.caret); } });
  };
  return (
    <div class="helpers">
      <div class="row">
        <button type="button" class="tbtn" attrs={{ title: "speech from the first frame, no lead-in silence: first in the text, once (again: take it out)" }}
                on={{ ...keep, click: () => set("text", toggleStart(f.text)) }}>{/^\s*\[start\]/.test(f.text) ? "[start] on" : "[start]"}</button>
        <input attrs={{ type: "text", placeholder: "təmeɪtoʊ", title: "a word as IPA, in the notation of Zyphra's lexicon (American CMUdict-style for English: no length marks, ɝ / ɚ for r-coloured vowels)" }}
               props={{ value: f.ipa }} on={{ input: (e: Event) => set("ipa", (e.target as HTMLInputElement).value) }} />
        <button type="button" class="tbtn" attrs={{ disabled: !f.ipa.trim(), title: "put [ipa ...] in at the cursor" }}
                on={{ ...keep, click: () => { insertTag("zn-text", f.text, { tag: `[ipa ${f.ipa.trim()}]` }, (v) => set("text", v)); } }}>[ipa …]</button>
      </div>
      <div class="row">
        <select attrs={{ title: "the direction steered over the words" }} on={{ change: (e: Event) => set("steerId", (e.target as HTMLSelectElement).value) }}>
          {SPAN_IDS.map(([id, what]) => <option attrs={{ value: id }} props={{ selected: f.steerId === id }}>{`${id} (${what})`}</option>)}
        </select>
        <input attrs={{ type: "number", min: -6, max: 6, step: 0.5, title: "the dose: about -4 to 4 (0: none)" }} props={{ value: String(f.steerDose) }}
               on={{ change: (e: Event) => { const x = Number((e.target as HTMLInputElement).value); if (Number.isFinite(x)) set("steerDose", x); } }} />
        <button type="button" class="tbtn" attrs={{ title: "wrap the selected words in [steer ID=DOSE]...[/steer]: the direction acts on those words alone, ramped in and out over 0.2 s" }}
                on={{ ...keep, click: wrap }}>[steer] around the selection</button>
      </div>
    </div>
  );
}

function Controls() {
  const f = page.form;
  const info = page.info;
  if (!info || !has(info, "controls")) return null;
  const cur = f.options.controls ?? "";
  return (
    <div>
      <Labelled label="steer the whole take" hint="doses of the model's directions, ID=DOSE, comma between (about -4 to 4; 0 takes one out)">
        <input style={{ width: "100%" }} attrs={{ type: "text", placeholder: "delivery.tempo=2, emotions.happy=4" }} props={{ value: cur }}
               on={{ change: (e: Event) => setOpt("controls", (e.target as HTMLInputElement).value.trim()) }} />
      </Labelled>
      <div class="row">
        <select attrs={{ title: "the direction: the voice's own (identity, pitch, accents, texture, room) move the speaker embedding: use a recording or speaker-mode embedding" }}
                on={{ change: (e: Event) => set("ctlId", (e.target as HTMLSelectElement).value) }}>
          <optgroup attrs={{ label: "delivery and mood (any voice)" }}>
            {SPAN_IDS.map(([id, what]) => <option attrs={{ value: id }} props={{ selected: f.ctlId === id }}>{`${id} (${what})`}</option>)}
          </optgroup>
          <optgroup attrs={{ label: "the voice itself (a recording, or speaker-mode embedding)" }}>
            {VOICE_IDS.map(([id, what]) => <option attrs={{ value: id }} props={{ selected: f.ctlId === id }}>{`${id} (${what})`}</option>)}
          </optgroup>
        </select>
        <input attrs={{ type: "number", min: -6, max: 6, step: 0.5, title: "the dose: about -4 to 4 (0 takes it out)" }} props={{ value: String(f.ctlDose) }}
               on={{ change: (e: Event) => { const x = Number((e.target as HTMLInputElement).value); if (Number.isFinite(x)) set("ctlDose", x); } }} />
        <button type="button" class="tbtn" on={{ click: () => setOpt("controls", setControl(cur, f.ctlId, f.ctlDose)) }}>set</button>
        {cur ? <button type="button" class="tbtn" on={{ click: () => setOpt("controls", "") }}>clear</button> : null}
      </div>
    </div>
  );
}

function Speak(info: Info) {
  const f = page.form;
  const sp = info.speech;
  if (!sp) return null;
  const saved = page.voices.some((v) => v.name === f.saved);
  return (
    <div>
      <Labelled label="text" hint="plain sentences; numbers, money, dates and units are said as words (option normalize off: as written). Other brackets like (laugh) are not tags: they are read aloud">
        <TagText id="zn-text" value={f.text} tags={TAGS} placeholder="Good morning. The bread is still warm,[pause 0.5] and the coffee is ready."
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="The model has no trained laughs or sighs: pace and feeling come from the voice, the steering and the pauses." />
      </Labelled>
      {MarkupHelpers()}
      {sp.clone
        ? <Labelled label="voice from" hint="a preset, or a recording of the voice to clone">
            <ChipSelect value={f.source} onChange={(v) => set("source", v as typeof f.source)} items={[["preset", "a preset voice"], ["clone", "a recording"]]} />
          </Labelled>
        : null}
      {f.source === "preset" || !sp.clone
        ? <Labelled label="voice" hint="27 presets; any voice speaks any language, its own is its most natural (none chosen: savannah)">
            <VoicePresets voices={sp.voices} value={f.voice} hints={VOICE_HINTS} onChange={(v) => set("voice", f.voice === v ? "" : v)} />
          </Labelled>
        : <div>
            {page.voices.length
              ? <Labelled label="a saved voice" hint="or a recording below">
                  <SavedVoices voices={page.voices} value={f.saved} onChange={(v) => set("saved", v)}
                               onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.saved === n) set("saved", ""); })} />
                </Labelled>
              : null}
            {saved
              ? null
              : <Labelled label="the voice to clone" hint="5-30 s of one person speaking clearly; its timbre is taken by the speaker encoder (no transcript is needed or used)">
                  <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                            onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                            onSaveVoice={() => void page.saveVoice({ sample: f.refAudio })} />
                </Labelled>}
          </div>}
      {Controls()}
    </div>
  );
}

function Edit() {
  const f = page.form;
  return (
    <div>
      <Labelled label="the recording" hint="up to 30 s of one speaker, which is kept except for the words that change">
        <RefAudio audio={f.editAudio} name={f.editName} repaint={() => page.render()} onPick={(a, n) => { page.form.editAudio = a; page.form.editName = n; page.render(); }} />
      </Labelled>
      <Labelled label="what it says" hint="its exact transcript">
        <TagText id="zn-orig" value={f.original} placeholder="I would like a small coffee, please." onInput={(v) => set("original", v)} />
      </Labelled>
      <Labelled label="what it should say" hint="the words that differ (at most three places) are said anew in the recording's voice">
        <TagText id="zn-target" value={f.target} placeholder="I would like a large coffee, please." onInput={(v) => set("target", v)} onSubmit={go} />
      </Labelled>
      {lastEdit && lastEdit.length
        ? <div class="hint">{`said anew: ${lastEdit.map((r) => `"${r.old_words}" at ${r.original[0].toFixed(1)}-${r.original[1].toFixed(1)} s`).join(", ")}`}</div>
        : null}
    </div>
  );
}

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const edit = f.mode === "edit";
  return (
    <div class="create">
      {canEdit(info)
        ? <Labelled label="ask for" hint="">
            <ChipSelect value={f.mode} onChange={(v) => set("mode", v as typeof f.mode)}
                        items={[["speak", "speak a text", "the voice says the text"], ["edit", "edit a recording", "change some of the words a recording says, in its own voice"]]} />
          </Labelled>
        : null}
      {edit ? Edit() : Speak(info)}
      <div class="row">
        {sp.languages.length
          ? <SelectField label="language" value={f.language} title="auto: the text decides (the normalizer reads numbers and dates in it)"
                         options={[["", "auto"], ...sp.languages.map((l): [string, string] => [l, pretty(l)])]} onChange={(v) => set("language", v)} />
          : null}
        {edit ? null : <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 600} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />}
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      {edit
        ? <Section page={page} id="advanced" title="Advanced (the sampling)">
            <div class="row">{Opt(info, "temperature", "temperature", "")}{Opt(info, "normalize", "normalize", "")}</div>
          </Section>
        : <div>
            <Section page={page} id="voicing" title="The take (rate, loudness, bandwidth)">
              <div class="row">
                {Opt(info, "speaking-rate", "speaking rate (bytes/s)", "about 14 is ordinary English", { min: 1, step: 1 })}
                {Opt(info, "loudness", "loudness (LUFS)", "-30 to -15", { min: -30, max: -15, step: 1 })}
                {Opt(info, "fmax", "bandwidth (Hz)", "8000 to 20000", { min: 8000, max: 20000, step: 100 })}
                {Opt(info, "silence", "silence (frames)", "0 to 30", { min: 0, max: 30, step: 1 })}
                {Opt(info, "level", "levelling", "")}
                {Opt(info, "speaker-mode", "voice enters as", "")}
              </div>
              <div class="hint">Empty fields are the model's own choice. A preset enters by its codes (reference); steering of the voice itself needs embedding or a recording.</div>
            </Section>
            <Section page={page} id="advanced" title={`Advanced (the sampling${d ? ` · speaker guidance ${f.cfg ?? d.cfg}` : ""})`}>
              <div class="row">
                {d
                  ? <NumberField label="speaker guidance (cfg)" value={f.cfg} min={0} max={d.max_cfg ?? 20} step={0.1} placeholder={String(d.cfg)} nullable={true}
                                 title="1: off; 1.5 holds the voice closer at twice the cost; LACI needs 1" onChange={(v) => set("cfg", v)} />
                  : null}
                {Opt(info, "temperature", "temperature", "")}
                {Opt(info, "top-k", "top-k", "")}
                {Opt(info, "top-p", "top-p", "")}
                {Opt(info, "repetition-penalty", "repetition penalty", "")}
                {Opt(info, "decoder", "decoder", "")}
                {Opt(info, "normalize", "normalize", "")}
                {Opt(info, "laci", "LACI", "")}
                {Opt(info, "short-text", "short text", "")}
              </div>
              <div class="hint">LACI re-says a skipped or repeated stretch (needs cfg 1). short text: a word or two is said with a filler that is cut off.</div>
            </Section>
          </div>}
      <GoRow label={edit ? "Edit" : "Speak"} busyLabel={edit ? "Editing…" : "Speaking…"} icon="&#xf130;" disabled={!ready()} busy={page.busy} running={!!page.progress?.busy}
             onGo={go} onCancel={() => void page.cancel()} />
    </div>
  );
}

export function App() {
  const info = page.info;
  const speaking = page.progress?.busy || page.busy;
  const act = {
    reuse,
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: { voice?: string | null; language?: string | null; cloned?: boolean }) => `${s.cloned ? "cloned voice" : s.voice ?? ""}${s.language ? ` · ${s.language}` : ""}`.replace(/^ · /, ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "zonos3-mini"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", false)} />
      <Panel page={page} id="create" icon="&#xf040;" title={page.form.mode === "edit" ? "Edit" : "Speak"} hint="ZONOS3-Mini · 44.1 kHz, 43 languages">
        <Create />
      </Panel>
      <ProgressBar progress={page.progress} busy={!!speaking} status={page.status} failed={!!page.error} phases={PHASES} />
      {page.result
        ? <Panel page={page} id="result" icon="&#xf001;" title="Result" hint={page.result.prompt.slice(0, 80)}>
            <SoundCard s={page.result} big={true} act={act} />
          </Panel>
        : null}
      <Panel page={page} id="songs" icon="&#xf1da;" title="Speech" hint="made by this model, newest first">
        <History items={page.history} loaded={page.historyLoaded} act={act} />
      </Panel>
    </div>
  );
}
