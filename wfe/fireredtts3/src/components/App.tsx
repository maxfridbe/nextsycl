/** FireRedTTS3 Base's page: speech in a voice cloned from a recording AND its transcript (both required), in 24 languages and
 *  21 Chinese dialects at 24 kHz. No instructions, no inline tags, no built-in voices. The text is split into sentences, each its
 *  own generation (the split option). */
import { jsx } from "../jsx.js";
import { mss, pretty } from "../../../kit/fmt.js";
import { GoRow, NumberField, OptionFields, SeedField, SelectField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { TagText, Labelled } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices } from "../../../kit/Voices.js";
import type { Song } from "../../../kit/types.js";
import { usable } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** A patch is 0.16 s of speech (6.25 a second), drawn one at a time; each sentence is its own run of them */
const PPS = 6.25;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text and the recording" },
  { id: "tokens", say: (at, of) => `speaking a sentence: ${mss(at / PPS)} of up to ${mss(of / PPS)}`, note: "a patch at a time; the stop head ends it" },
  { id: "decode", say: (at, of) => `decoding sentence ${Math.min(at + 1, of)}/${of}` },
];

const set = page.set.bind(page);

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const saved = page.voices.some((v) => v.name === f.voice);
  const opts = info.options ?? [];
  return (
    <div class="create">
      <Labelled label="text" hint="what to say; it is split into sentences of about 60-80 tokens; write numbers as words">
        <TagText id="frt3-text" value={f.text} tags={[]} placeholder="Good morning. The bread is still warm, and the coffee is ready."
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="Plain text: FireRedTTS3 reads no inline tags and takes no instructions; the voice and its manner come from the recording." />
      </Labelled>
      {page.voices.length
        ? <Labelled label="a saved voice" hint="needs the words its sample says (dimmed ones have none); or a recording below">
            <SavedVoices voices={page.voices} value={f.voice} usable={usable} onChange={(v) => set("voice", v)}
                         onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.voice === n) set("voice", ""); })} />
          </Labelled>
        : null}
      {saved
        ? null
        : <div>
            <Labelled label="the voice to clone" hint="required: a few seconds of one person speaking clearly (WAV, MP3, FLAC, Ogg, M4A) - a file or the microphone">
              <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                        onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                        onSaveVoice={() => f.refText.trim() ? void page.saveVoice({ sample: f.refAudio, text: f.refText }) : undefined} />
            </Labelled>
            <Labelled label="what the recording says" hint="required: the model continues the recording, so it needs its exact words (also what 'save voice' keeps)">
              <TagText id="frt3-reftext" value={f.refText} tags={[]} placeholder="Good morning. The bread is still warm and the coffee is ready."
                       onInput={(v) => set("refText", v)} onSubmit={go} />
            </Labelled>
          </div>}
      <div class="row">
        {sp.languages.length
          ? <SelectField label="language" value={f.language} title="auto: detected from the text; name a language or one of the Chinese dialects"
                         options={[["", "auto"], ...sp.languages.map((l): [string, string] => [l, pretty(l)])]} onChange={(v) => set("language", v)} />
          : null}
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 64} step={1} title="the most for one sentence's patches"
                     onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d?.steps ?? "—"} steps · guidance ${f.cfg ?? d?.cfg ?? "—"})`}>
        <div class="row">
          <NumberField label="steps" value={f.steps} min={1} max={d?.max_steps ?? 100} step={1} nullable={true} placeholder={String(d?.steps ?? "")}
                       title="the flow head's Euler steps for each patch (more: finer, slower; empty: the model's own)" onChange={(v) => set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} min={0} max={d?.max_cfg ?? 10} step={0.1} nullable={true} placeholder={String(d?.cfg ?? "")}
                       title="the flow head's guidance (empty: the model's own)" onChange={(v) => set("cfg", v)} />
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
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: Song) => `${s.cloned ? "cloned voice" : s.voice ?? ""}${s.language ? ` · ${s.language}` : ""}`.replace(/^ · /, ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "fireredtts3"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="FireRedTTS3 Base · voice cloning, 24 languages and 21 Chinese dialects">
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
