/** Gepard's page: real-time speech. A text, one of 42 preset voices (grouped by language and accent) or a recording / saved
 *  voice to clone, the length, the seed, the guidance, and under Advanced the engine's own sampling options. The sound is
 *  played as it is made (the engine streams; the kit's Page.generate feeds a Web Audio player). No tags, no instructions, no
 *  language (the model reads the text alone), no steps (it has no flow stage). */
import { jsx } from "../jsx.js";
import { mss, pretty } from "../../../kit/fmt.js";
import { GoRow, NumberField, OptionFields, SeedField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { TagText, Labelled } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices } from "../../../kit/Voices.js";
import { genderOf, grouped, isSaved } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** One codec frame is 1,024 samples at 22.05 kHz: 21.5 a second; the codec decodes a group of sentences after its last frame */
const FPS = 21.5;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text and the voice" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "a whole codec frame a step" },
  { id: "decode", say: (at, of) => `sentence group ${Math.min(at + 1, of)}/${of}` },
];

const set = page.set.bind(page);

function Voices(presets: string[]) {
  const f = page.form;
  const hint = (v: string) => `${pretty(v)}${genderOf(v) ? ` (${genderOf(v)})` : ""}`;
  return (
    <div>
      <Labelled label="voice" hint="a preset - pick one of the text's language: the model reads the text alone, the voice brings the accent; none chosen: Tara (Bay Area)">
        {grouped(presets).map(([g, vs]) => (
          <div class="row">
            <span class="hint">{g}</span>
            <span class="chips">
              {vs.map((v) => (
                <button type="button" class={{ chip: true, on: f.voice === v }} attrs={{ title: hint(v) }}
                        on={{ click: () => { page.form.voice = f.voice === v ? "" : v; page.saveForm(); page.render(); } }}>{pretty(v.replace(/_[mf]$/, ""))}{genderOf(v) ? ` ${genderOf(v) === "male" ? "♂" : "♀"}` : ""}</button>
              ))}
            </span>
          </div>
        ))}
      </Labelled>
      {page.voices.length
        ? <Labelled label="a saved voice" hint="cloned from its recording (no transcript needed)">
            <SavedVoices voices={page.voices} value={f.voice} onChange={(v) => set("voice", v)}
                         onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.voice === n) set("voice", ""); })} />
          </Labelled>
        : null}
      {f.voice
        ? <div class="hint">{isSaved(f, page.voices) ? `Cloned from the saved voice ${f.voice}.` : `Preset voice ${pretty(f.voice)}.`} Click it again to choose another way.</div>
        : <Labelled label="or clone a voice" hint="3-15 s of one person speaking clearly (the first 15 s are used), no transcript needed: a file or the microphone">
            <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                      onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                      onSaveVoice={() => void page.saveVoice({ sample: f.refAudio })} />
          </Labelled>}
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
  return (
    <div class="create">
      <Labelled label="text" hint="English, Spanish, Portuguese or Dutch, read as written: write numbers, dates and symbols as words. A long text is said a group of sentences at a time">
        <TagText id="gp-text" value={f.text} tags={[]} placeholder="Good morning. The bread is still warm, and the coffee is ready."
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="Plain text: Gepard reads no inline tags and no instructions; how it sounds comes from the voice." />
      </Labelled>
      {Voices(sp.voices)}
      <div class="row">
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 600} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title="Advanced (the sampling)">
        <div class="row">
          <NumberField label="guidance (cfg)" value={f.cfg} min={1} max={d?.max_cfg ?? 20} step={0.1} placeholder={String(d?.cfg ?? 1)} nullable={true}
                       title="1: off. 2-3 adds a text-free second pass that sharpens the words (twice the work); empty: the model's own" onChange={(v) => set("cfg", v)} />
        </div>
        {opts.length ? <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} /> : null}
        <div class="hint">Gepard draws a whole codec frame (8 codebooks, 21.5 a second) a step; its stop head ends the utterance. The first sound is played after stream-first frames.</div>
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
    meta: (s: { voice?: string | null; cloned?: boolean }) => (s.cloned ? "cloned voice" : s.voice ?? ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "gepard"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", false)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="Gepard · real-time speech, plays as it is made">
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
