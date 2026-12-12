/** Voxtral 4B TTS's page: nine languages, 20 preset voices (by language), and saved voices once enrolled for it (the front
 *  door fits them on a GPU - the open weights have no audio encoder, so nothing is cloned from a recording). The flow's steps and
 *  guidance under Advanced. No tags, no instructions, no recording, no engine options (its two are the steps field and a file path
 *  the server will not take from a request). */
import { jsx } from "../jsx.js";
import { mss, pretty } from "../../../kit/fmt.js";
import { GoRow, NumberField, SeedField, SelectField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { TagText, Labelled } from "../../../kit/TagText.js";
import type { SavedVoice } from "../../../kit/types.js";
import { enrollJob } from "./Enroll.js";
import { enrolledFor, grouped, languageOf } from "../request.js";
import { enrolls, go, page, ready, reuse } from "../state.js";

/** A frame is 12.5 a second of speech; its flow stage then draws the acoustic codes in a few Euler steps */
const FPS = 12.5;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text and the voice" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the backbone and its flow stage, a frame at a time" },
  { id: "decode", say: (at, of) => `decoding window ${at}/${of}` },
];

const set = page.set.bind(page);

/** A word on a preset: its language and, from the key, the gender */
const hintOf = (v: string): string => `${pretty(languageOf(v))}${v.endsWith("_female") ? ", female" : v.endsWith("_male") ? ", male" : ""}`;
const label = (v: string): string => pretty(v.replace(/^(fr|de|es|it|pt|nl|ar|hi)_/, ""));

function Presets(voices: string[], languages: string[]) {
  const f = page.form;
  return (
    <Labelled label="voice" hint="a preset: pick one of the text's language (a voice of another language speaks it with its own accent); none: the language's, else Neutral Female">
      {grouped(voices, languages).map(([lang, vs]) => (
        <div class="row">
          <span class="hint">{pretty(lang)}</span>
          <span class="chips">
            {vs.map((v) => (
              <button type="button" class={{ chip: true, on: f.voice === v }} attrs={{ title: hintOf(v) }}
                      on={{ click: () => set("voice", f.voice === v ? "" : v) }}>{lang === "english" ? pretty(v) : label(v)}</button>
            ))}
          </span>
        </div>
      ))}
    </Labelled>
  );
}

function Saved(v: SavedVoice, arch: string | undefined) {
  const f = page.form;
  const ok = enrolledFor(v, arch);
  return (
    <span class="vchip">
      {ok
        ? <button type="button" class={{ chip: true, on: f.voice === v.name }} attrs={{ title: v.description ?? v.text ?? "" }}
                  on={{ click: () => set("voice", f.voice === v.name ? "" : v.name) }}>{v.name}</button>
        : <span class="chip off" attrs={{ title: "not enrolled for this model yet" }}>{v.name}</span>}
      {ok ? null : enrollJob(v.name, arch)}
    </span>
  );
}

function SavedVoicesRow(arch: string | undefined) {
  if (!page.voices.length) return null;
  return (
    <Labelled label="a saved voice" hint="experimental: spoken once enrolled for this model - the voice is fitted on a GPU (a minute or two), then it sounds closer to its speaker than any preset">
      <span class="chips">{page.voices.map((v) => Saved(v, arch))}</span>
      {enrolls.state ? null : <div class="hint">open this page through the front door (:8000/open/…) to enroll a voice</div>}
    </Labelled>
  );
}

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  return (
    <div class="create">
      <Labelled label="text" hint="nine languages: the model reads the language from the text. Brackets and parentheses become pauses, symbols are said as words">
        <TagText id="vxt-text" value={f.text} tags={[]} placeholder="Good morning. The bread is still warm, and the coffee is ready."
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="Plain text: Voxtral reads no inline tags, vocal events or instructions; the style comes from the voice (the casual and cheerful ones speak more loosely)." />
      </Labelled>
      {Presets(sp.voices, sp.languages)}
      {SavedVoicesRow(info.arch)}
      <div class="row">
        {f.voice || !sp.languages.length
          ? null
          : <SelectField label="language" value={f.language} title="without a voice, the language picks its preset voice (auto: Neutral Female)"
                         options={[["", "auto"], ...sp.languages.map((l): [string, string] => [l, pretty(l)])]} onChange={(v) => set("language", v)} />}
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 160} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d?.steps ?? 7} steps · guidance ${f.cfg ?? d?.cfg ?? 1.2})`}>
        <div class="row">
          <NumberField label="steps (each frame)" value={f.steps} min={1} max={64} placeholder={String(d?.steps ?? 7)} nullable={true}
                       title="the flow's Euler steps a frame: the model is trained for 7, fewer is faster; empty: the model's own" onChange={(v) => set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} min={0} max={10} step={0.1} placeholder={String(d?.cfg ?? 1.2)} nullable={true}
                       title="the flow's guidance (1: none; upstream 1.2); empty: the model's own" onChange={(v) => set("cfg", v)} />
        </div>
        <div class="hint">A Ministral 3B backbone makes a hidden state per 12.5 Hz frame; a 3-layer flow-matching transformer draws its acoustic codes; the codec's decoder makes the 24 kHz sound.</div>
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
    meta: (s: { voice?: string | null; language?: string | null }) => [s.voice, s.language].filter((x) => !!x).join(" · "),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "voxtral-tts"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="Voxtral 4B TTS · nine languages, 20 voices, 24 kHz (non-commercial)">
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
