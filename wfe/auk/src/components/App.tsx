/** AuK's page: speech in a voice from a recording, a description, or the model's own pick. No built-in voices, no inline tags,
 *  no language field (English and Chinese, read from the text). The length is exact (seconds), the flow stage has steps and guidance. */
import { jsx } from "../jsx.js";
import { ChipSelect, GoRow, NumberField, OptionFields, SeedField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { TagText, Labelled } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices } from "../../../kit/Voices.js";
import type { Song } from "../../../kit/types.js";
import type { Source } from "../request.js";
import { sourceOf, sourcesOf } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** 50 latents a second of speech; the flow stage refines all of them at once, step after step */
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text and the recording" },
  { id: "flow", say: (at, of) => `flow step ${at}/${of}`, note: "the whole utterance at once" },
  { id: "decode", say: () => "decoding the sound" },
];

const SOURCE_LABEL: Record<Source, [string, string]> = {
  clone: ["clone a recording", "3-30 s of one person speaking clearly"],
  design: ["describe a voice", "made up from words"],
  auto: ["the model's pick", "no voice given"],
};

const set = page.set.bind(page);

function Voice(src: Source) {
  const f = page.form;
  if (src === "design") {
    return (
      <Labelled label="the voice" hint="who speaks - age, gender, timbre, pace. The same description with another seed is another speaker of that kind">
        <TagText id="auk-instr" value={f.instructions} tags={[]} placeholder="A calm middle-aged man, deep voice, speaking slowly."
                 onInput={(v) => set("instructions", v)} onSubmit={go} />
      </Labelled>
    );
  }
  if (src === "auto") return <div class="hint">No voice is given: the model picks one that fits the text.</div>;
  const saved = page.voices.some((v) => v.name === f.voice);
  return (
    <div>
      {page.voices.length
        ? <Labelled label="a saved voice" hint="or a recording below">
            <SavedVoices voices={page.voices} value={f.voice} onChange={(v) => set("voice", v)}
                         onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.voice === n) set("voice", ""); })} />
          </Labelled>
        : null}
      {saved
        ? null
        : <div>
            <Labelled label="the voice to clone" hint="3 to 30 s of clean speech works best (longer is cut at 30 s); WAV, MP3, FLAC, Ogg, M4A - a file or the microphone">
              <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                        onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                        onSaveVoice={() => void page.saveVoice({ sample: f.refAudio, text: f.refText })} />
            </Labelled>
            <Labelled label="what the recording says" hint="optional: it only sets the length of what is said (the recording is cloned either way)">
              <TagText id="auk-reftext" value={f.refText} tags={[]} placeholder="Good morning. The bread is still warm and the coffee is ready."
                       onInput={(v) => set("refText", v)} onSubmit={go} />
            </Labelled>
          </div>}
      <div class="hint">A recording and a description do not mix: a cloned voice takes no instructions.</div>
    </div>
  );
}

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const src = sourceOf(sp, f);
  const sources = sourcesOf(sp);
  const opts = info.options ?? [];
  return (
    <div class="create">
      <Labelled label="text" hint="what to say, in English or Chinese; punctuation sets the pauses">
        <TagText id="auk-text" value={f.text} tags={[]} placeholder="Good morning. The bread is still warm, and the coffee is ready."
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="Plain text: AuK reads no inline tags; the voice comes from the recording or the description." />
      </Labelled>
      <Labelled label="the voice from">
        <ChipSelect items={sources.map((s): [string, string, string] => [s, SOURCE_LABEL[s][0], SOURCE_LABEL[s][1]])} value={src}
                    onChange={(v) => set("source", v as Source)} />
      </Labelled>
      {Voice(src)}
      <div class="row">
        <NumberField label="length (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 60} step={0.5} nullable={true} placeholder="guessed"
                     title="the exact length of the speech; empty: guessed from the text (about 14 characters a second) or the recording's transcript. Too short rushes the text, too long adds silence"
                     onChange={(v) => set("seconds", v)} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d?.steps ?? "—"} steps · guidance ${f.cfg ?? d?.cfg ?? "—"})`}>
        <div class="row">
          <NumberField label="steps" value={f.steps} min={1} max={d?.max_steps ?? 100} step={1} nullable={true} placeholder={String(d?.steps ?? "")}
                       title="the flow stage's steps over the whole utterance (more: finer, slower; empty: the model's own)" onChange={(v) => set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} min={0} max={d?.max_cfg ?? 10} step={0.1} nullable={true} placeholder={String(d?.cfg ?? "")}
                       title="higher follows the text and the voice more tightly (empty: the model's own)" onChange={(v) => set("cfg", v)} />
        </div>
        {opts.length ? <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} /> : null}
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
    // a made-up voice (or the model's pick) can be kept by name: any model that clones speaks it
    saveVoice: (s: Song) => void page.saveVoice({ file: s.url, description: s.instructions }),
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: Song) => (s.cloned ? "cloned voice" : s.instructions ? "described voice" : s.voice ?? ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "auk"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="AuK 1.5B · English and Chinese, 24 kHz">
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
