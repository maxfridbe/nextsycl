/** OmniVoice's page: the text with its 13 non-verbal tags (a clickable palette), 646 languages, a voice built from attributes
 *  (gender, age, pitch, whisper, an English accent or a Chinese dialect) or cloned from a recording and its transcript (the
 *  attributes then steer it), steps and guidance (its diffusion stage), the engine's own options. No built-in voices and no
 *  free-form instructions: the engine refuses anything but the attributes. */
import { jsx } from "../jsx.js";
import { pretty } from "../../../kit/fmt.js";
import { ChipSelect, GoRow, NumberField, OptionFields, SeedField, SelectField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { TagText, Labelled } from "../../../kit/TagText.js";
import type { TagSpec } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices } from "../../../kit/Voices.js";
import { ACCENTS, AGE, DIALECTS, GENDER, PITCH, attributes, usableVoice } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** The non-verbal tags it was trained on (text.rs EVENTS; model-cards/audio/omnivoice.yml annotations: what each is heard as) */
const TAGS: TagSpec[] = [
  { tag: "[laughter]", hint: "a laugh where it stands" },
  { tag: "[sigh]", hint: "a sigh (gets 0.8 s of its own; a very short line with it and no recording can still lose a word)" },
  { tag: "[confirmation-en]", hint: "an English affirming sound (heard as a quiet \"Hmm\")" },
  { tag: "[question-en]", hint: "a questioning interjection (English)" },
  { tag: "[question-ah]", hint: "a questioning \"Ah\"" },
  { tag: "[question-oh]", hint: "a questioning \"Oh\"" },
  { tag: "[question-ei]", hint: "a questioning interjection (Chinese ei)" },
  { tag: "[question-yi]", hint: "a questioning interjection (Chinese yi)" },
  { tag: "[surprise-ah]", hint: "a surprised \"Ah\"" },
  { tag: "[surprise-oh]", hint: "a surprised \"Oh\"" },
  { tag: "[surprise-wa]", hint: "a surprised \"wa\"" },
  { tag: "[surprise-yo]", hint: "a surprised \"Yo\"" },
  { tag: "[dissatisfaction-hnn]", hint: "a dissatisfied hmph" },
];

/** 25 frames a second; the diffusion stage unmasks all the codes in `steps` passes a chunk, then the codec decodes */
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text" },
  { id: "steps", say: (at, of) => `unmasking the codes: pass ${at}/${of}`, note: "guided diffusion over all the frames" },
  { id: "decode", say: (at, of) => `decoding ${at}/${of}` },
];

const set = page.set.bind(page);

function Attributes() {
  const f = page.form;
  const kind = (label: string, items: string[], key: "gender" | "age" | "pitch" | "accent" | "dialect", title: string) => (
    <Labelled label={label} hint={title}>
      <ChipSelect items={items.map((i): [string, string] => [i, i.replace(" pitch", "").replace(" accent", "")])} value={f[key]} none={true} onChange={(v) => {
        // an accent is for English text and a dialect for Chinese: the engine refuses both together
        if (key === "accent" && v) page.form.dialect = "";
        if (key === "dialect" && v) page.form.accent = "";
        set(key, v);
      }} />
    </Labelled>
  );
  return (
    <div>
      {kind("gender", GENDER, "gender", "")}
      {kind("age", AGE, "age", "")}
      {kind("pitch", PITCH, "pitch", "")}
      <Labelled label="style" hint="">
        <ChipSelect items={[["whisper", "whisper"]]} value={f.whisper ? "whisper" : ""} none={true} onChange={(v) => set("whisper", v === "whisper")} />
      </Labelled>
      {kind("English accent", ACCENTS, "accent", "only for English text; not together with a dialect")}
      {kind("Chinese dialect", DIALECTS, "dialect", "only for Chinese text; not together with an accent")}
    </div>
  );
}

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const opts = info.options ?? [];
  const clone = f.source === "clone";
  const saved = page.voices.some((v) => v.name === f.voice && usableVoice(v));
  const attrs = attributes(f);
  return (
    <div class="create">
      <Labelled label="text" hint="what to say, in any of 646 languages; the non-verbal tags go in among the words">
        <TagText id="ov-text" value={f.text} tags={TAGS} placeholder="Well [sigh] that went better than I feared. [laughter] Shall we go again?"
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="Only these 13 tags are trained, spelled as written ([laugh] would be read aloud). An English word can be spelled in CMU phonemes in brackets: [B EY1 S] says &quot;base&quot;." />
      </Labelled>
      <Labelled label="the voice" hint="no built-in voices: build one from attributes, or clone a recording and its transcript">
        <ChipSelect items={[["design", "design from attributes"], ["clone", "clone a recording"]]} value={f.source} onChange={(v) => set("source", v === "clone" ? "clone" : "design")} />
      </Labelled>
      {clone
        ? <div>
            {page.voices.some(usableVoice)
              ? <Labelled label="a saved voice" hint="or a recording below (a saved voice needs its transcript)">
                  <SavedVoices voices={page.voices} value={f.voice} usable={usableVoice} onChange={(v) => set("voice", v)}
                               onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.voice === n) set("voice", ""); })} />
                </Labelled>
              : null}
            {saved
              ? null
              : <div>
                  <Labelled label="the voice to clone" hint="3-10 s of one person speaking clearly, at most 30 s (WAV, MP3, FLAC, Ogg, M4A) - a file or the microphone">
                    <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                              onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                              onSaveVoice={() => void page.saveVoice({ sample: f.refAudio, text: f.refText })} />
                  </Labelled>
                  <Labelled label="what the recording says" hint="required: its transcript">
                    <TagText id="ov-reftext" value={f.refText} placeholder="Good morning. The bread is still warm and the coffee is ready." onInput={(v) => set("refText", v)} onSubmit={go} />
                  </Labelled>
                </div>}
            <div class="hint">Optional: attributes below steer the cloned voice.</div>
          </div>
        : <div class="hint">Optional: pick attributes below - none, and the model's own voice speaks (it varies with the seed).</div>}
      {Attributes()}
      <div class="modeline">{attrs ? <span>instructions sent: <b>{attrs}</b></span> : <span>no attributes chosen</span>}</div>
      <div class="row">
        <SelectField label="language" value={f.language} title="auto: the model's guess from the text; name it when the text is short or mixes languages (646)"
                     options={[["", "auto"], ...sp.languages.map((l): [string, string] => [l, pretty(l)])]} onChange={(v) => set("language", v)} />
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 600} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d?.steps ?? "—"} steps · guidance ${f.cfg ?? d?.cfg ?? "—"})`}>
        <div class="row">
          <NumberField label="steps" value={f.steps} min={1} max={Math.min(128, d?.max_steps ?? 100)} placeholder={String(d?.steps ?? "")} nullable={true}
                       title="the unmasking passes (more: slower, often a little cleaner; 16 is faster; empty: the model's own)" onChange={(v) => set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} min={0} max={Math.min(10, d?.max_cfg ?? 10)} step={0.1} placeholder={String(d?.cfg ?? "")} nullable={true}
                       title="the guidance against the unconditioned pass (0 to 10; empty: the model's own)" onChange={(v) => set("cfg", v)} />
        </div>
        {opts.length ? <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} /> : null}
        <div class="hint">A bidirectional Qwen3-0.6B unmasks the 8 codebooks of every frame together (25 frames a second), the length set up front from the text (speed, duration); the codec turns them into 24 kHz sound.</div>
      </Section>
      <GoRow label="Speak" busyLabel="Speaking…" icon="&#xf130;" disabled={!ready()} busy={page.busy} running={!!page.progress?.busy}
             onGo={go} onCancel={() => void page.cancel()} />
    </div>
  );
}

export function App() {
  const info = page.info;
  const speaking = page.progress?.busy || page.busy;
  const act = {
    reuse,
    saveVoice: undefined,
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: { language?: string | null; cloned?: boolean }) => `${s.cloned ? "cloned voice" : ""}${s.language ? ` · ${s.language}` : ""}`.replace(/^ · /, ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "omnivoice"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", false)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="OmniVoice · design, clone, direction · 646 languages">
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
