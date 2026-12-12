/** VoxCPM2's page: speech at 48 kHz in a voice described in words, cloned from a recording (its style steerable by words), or
 *  the model's own pick. No built-in voices, no inline tags, no language field (30 languages, read from the script). */
import { jsx } from "../jsx.js";
import { mss } from "../../../kit/fmt.js";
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

/** A patch is 0.16 s of speech (6.25 a second); the engine draws them one at a time, each from the flow stage's steps */
const PPS = 6.25;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text and the recording" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / PPS)} of up to ${mss(of / PPS)}`, note: "a patch at a time; it stops when the stop head says so" },
  { id: "decode", say: () => "decoding the sound (48 kHz)" },
];

const SOURCE_LABEL: Record<Source, [string, string]> = {
  design: ["describe a voice", "made up from words"],
  clone: ["clone a recording", "its voice; words can steer the style"],
  auto: ["the model's pick", "no voice given"],
};

const set = page.set.bind(page);

function Voice(src: Source) {
  const f = page.form;
  if (src === "design") {
    return (
      <Labelled label="the voice" hint="who speaks: 'A young woman, gentle and sweet voice'. Read one to three takes (the seed): designs vary between runs">
        <TagText id="vcp2-instr" value={f.instructions} tags={[]} placeholder="A young woman, gentle and sweet voice."
                 onInput={(v) => set("instructions", v)} onSubmit={go} />
      </Labelled>
    );
  }
  if (src === "auto") return <div class="hint">No voice is given: the model picks one for the text.</div>;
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
        : <Labelled label="the voice to clone" hint="a few seconds of one person speaking clearly (WAV, MP3, FLAC, Ogg, M4A) - a file or the microphone">
            <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                      onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                      onSaveVoice={() => void page.saveVoice({ sample: f.refAudio })} />
          </Labelled>}
      <Labelled label="its style" hint="optional: how it is said - 'slightly faster, cheerful'">
        <TagText id="vcp2-style" value={f.instructions} tags={[]} placeholder="Slightly faster, cheerful."
                 onInput={(v) => set("instructions", v)} onSubmit={go} />
      </Labelled>
      <div class="hint">The recording's timbre is cloned; the transcript of a recording is not used by this model unless it was loaded with its continue option.</div>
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
      <Labelled label="text" hint="what to say, in any of 30 languages (read from the script); punctuation sets the pauses, parentheses become pauses">
        <TagText id="vcp2-text" value={f.text} tags={[]} placeholder="Good morning. The bread is still warm, and the coffee is ready."
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="Plain text: VoxCPM2 reads no inline tags; the voice and its manner go in the description or the recording." />
      </Labelled>
      <Labelled label="the voice from">
        <ChipSelect items={sources.map((s): [string, string, string] => [s, SOURCE_LABEL[s][0], SOURCE_LABEL[s][1]])} value={src}
                    onChange={(v) => set("source", v as Source)} />
      </Labelled>
      {Voice(src)}
      <div class="row">
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 320} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d?.steps ?? "—"} steps · guidance ${f.cfg ?? d?.cfg ?? "—"})`}>
        <div class="row">
          <NumberField label="steps" value={f.steps} min={1} max={d?.max_steps ?? 100} step={1} nullable={true} placeholder={String(d?.steps ?? "")}
                       title="the flow stage's steps for each patch (more: finer, slower; empty: the model's own)" onChange={(v) => set("steps", v)} />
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
      <Top icon="&#xf130;" title={info ? info.model : "voxcpm2"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="VoxCPM2 · 30 languages, 48 kHz">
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
