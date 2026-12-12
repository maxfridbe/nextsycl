/** Whisper's page: a recording in, its words out. Language (a code, or the first 30 s decide), the task (write it down, or into
 *  English), each word timed, a prompt of names and spellings, the spoken stretches (split at pauses), the engine's own options;
 *  the answer as text, timed lines and timed words, and as .txt / .srt / .vtt / .json. It makes no sound: no voice, seed, steps,
 *  tags or sound history (the server keeps no transcripts, so this session's are kept in the page). */
import { jsx } from "../jsx.js";
import { fmtT, mss } from "../../../kit/fmt.js";
import { ChipSelect, GoRow, NumberField, OptionFields, SelectField } from "../../../kit/Fields.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top } from "../../../kit/Status.js";
import type { PhaseSpec, StatCard } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { Labelled, TagText } from "../../../kit/TagText.js";
import { RefAudio } from "../../../kit/Voices.js";
import type { Info } from "../../../kit/types.js";
import { asFile, clock } from "../format.js";
import type { Kind } from "../format.js";
import { copy, download, go, page, ready, session, shown, usePrompt } from "../state.js";

/** Whisper's progress: windows of 30 s, positions in 10 ms frames of the recording */
const PHASES: PhaseSpec[] = [
  { id: "listen", say: (at, of) => `listening: ${mss(at / 100)} of ${mss(of / 100)}`, note: "the encoder, a 30 s window at a time" },
  { id: "tokens", say: (at, of) => `writing: ${mss(at / 100)} of ${mss(of / 100)}`, note: "the decoder, with its timestamp tokens" },
  { id: "words", say: (at, of) => `timing the words: ${mss(at / 100)} of ${mss(of / 100)}`, note: "alignment heads, dynamic time warping" },
  { id: "done", say: () => "done" },
];

const set = page.set.bind(page);
/** a word the model gave this probability or less is marked */
const LOW = 0.5;

function cards(info: Info | null): StatCard[] {
  const last = session[0]?.t;
  const p = page.progress;
  const engine = p?.busy ? ["Running", `${p.phase ?? ""} ${mss((p.at ?? 0) / 100)}/${mss((p.of ?? 0) / 100)}`] : ["Idle", info?.report?.[0] ?? "ready"];
  return [
    { icon: "&#xf04b;", k: "engine", v: engine[0] ?? "", sub: engine[1] ?? "" },
    { icon: "&#xf0ac;", k: "languages", v: `${info?.recogniser?.languages.length ?? "—"}`, sub: info?.recogniser?.translate ? "and into English" : "" },
    { icon: "&#xf017;", k: "last recording", v: last ? mss(last.duration) : "—",
      sub: last ? `${last.language} · in ${fmtT(last.nextsycl.took)} (${(last.nextsycl.seconds / Math.max(last.nextsycl.took, 1e-6)).toFixed(1)}×)` : "nothing yet" },
    { icon: "&#xf15c;", k: "this session", v: `${session.length}`, sub: "kept in this page only" },
  ];
}

function Create() {
  const info = page.info;
  const r = info?.recogniser;
  if (!info || !r) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const opts = info.options ?? [];
  return (
    <div class="create">
      <Labelled label="the recording" hint="WAV, MP3, FLAC, Ogg or M4A at any rate (mixed to mono, resampled to 16 kHz) - a file or the microphone; long ones go in 30 s windows">
        <RefAudio audio={f.audio} name={f.name} repaint={() => page.render()}
                  onPick={(a, n) => { page.form.audio = a; page.form.name = n; page.render(); }} />
      </Labelled>
      <div class="row">
        <SelectField label="language" value={f.language} title="auto: the first 30 s decide; naming it is faster and steadier, above all for sung or noisy audio"
                     options={[["", "auto"], ...r.languages.map((l): [string, string] => [l, l])]} onChange={(v) => set("language", v)} />
        {r.translate
          ? <label attrs={{ title: "what is spoken, written in English" }}>task
              <ChipSelect items={[["0", "transcribe", "write what is said, in the language it is said in"], ["1", "translate to English", "write English whatever is spoken"]]}
                          value={f.translate ? "1" : "0"} onChange={(v) => set("translate", v === "1")} />
            </label>
          : null}
        {r.words
          ? <label attrs={{ title: "each word with its start, end and the model's probability for it" }}>word times
              <input attrs={{ type: "checkbox" }} props={{ checked: f.words }} on={{ change: (e: Event) => set("words", (e.target as HTMLInputElement).checked) }} />
            </label>
          : null}
        <NumberField label="spoken stretches: pause (s)" value={f.gap} min={0.05} max={60} step={0.1} nullable placeholder="off"
                     title="also list the spoken stretches, split at pauses at least this long (needs word times)" onChange={(v) => set("gap", v)} />
      </div>
      <Labelled label="prompt" hint="optional: text that leads the first window - names, spellings, punctuation style">
        <TagText id="wh-prompt" value={f.prompt} tags={[]} placeholder="Dr. Okonkwo, Zürich, the Kubernetes cluster." onInput={(v) => set("prompt", v)} onSubmit={() => void go()} />
      </Labelled>
      {opts.length
        ? <Section page={page} id="advanced" title="Advanced (how it decodes)">
            <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} />
            <div class="hint">condition: each window is prompted with the text before it (steadier style, but a mistake can carry on). no-speech: how sure the model must be that a window is silent to skip it. fallback: 0 turns off decoding an unsure window again at a higher temperature.</div>
          </Section>
        : null}
      <GoRow label="Transcribe" busyLabel="Transcribing…" icon="&#xf130;" disabled={!ready()} busy={page.busy} running={!!page.progress?.busy}
             onGo={() => void go()} onCancel={() => void page.cancel()} />
    </div>
  );
}

function Result() {
  const d = session[shown.at];
  if (!d) return null;
  const t = d.t;
  const file = (kind: Kind, label: string, title: string) => (
    <button type="button" class="tbtn" attrs={{ title }} on={{ click: () => { const x = asFile(t, kind); download(x.name, x.type, x.text); } }}>{label}</button>
  );
  return (
    <div>
      <div class="meta">
        <span>{`${d.name} · ${t.language} · ${mss(t.duration)} · ${t.segments.length} lines${t.words.length ? ` · ${t.words.length} words` : ""}`}</span>
        <span class="acts">
          <button type="button" class="tbtn" on={{ click: () => copy(t.text.trim()) }}>copy</button>
          {file("txt", ".txt", "the text")}
          {t.segments.length ? file("srt", ".srt", "subtitles, one per line below") : null}
          {t.segments.length ? file("vtt", ".vtt", "WebVTT subtitles") : null}
          {file("json", ".json", "everything: text, lines, words, times")}
          <button type="button" class="tbtn" attrs={{ title: "put the end of this text in the prompt box" }} on={{ click: () => usePrompt(t.text) }}>use as prompt</button>
        </span>
      </div>
      <div class="bigtext">{t.text.trim() || "(no speech found)"}</div>
      {t.segments.length
        ? <Section page={page} id="lines" title={`Timed lines (${t.segments.length})`}>
            <div class="tlines">{t.segments.map((s) => (
              <div class="tline"><span class="at">{`${clock(s.start)} - ${clock(s.end)}`}</span><span>{s.text.trim()}</span></div>
            ))}</div>
          </Section>
        : null}
      {t.words.length
        ? <Section page={page} id="words" title={`Timed words (${t.words.length})`}>
            <div class="hint">a word the model was less than 50% sure of is marked; hover for its time</div>
            <div class="twords">{t.words.map((w) => (
              <span class={{ w: true, low: w.probability != null && w.probability < LOW }}
                    attrs={{ title: `${clock(w.start)} - ${clock(w.end)}${w.probability != null ? ` · p ${w.probability.toFixed(2)}` : ""}` }}>{w.text}</span>
            ))}</div>
          </Section>
        : null}
      {t.spoken && t.spoken.length
        ? <Section page={page} id="spoken" title={`Spoken stretches (${t.spoken.length})`}>
            <div class="tlines">{t.spoken.map((s) => <div class="tline"><span class="at">{`${clock(s.start)} - ${clock(s.end)}`}</span><span class="hint">{`${(s.end - s.start).toFixed(1)} s`}</span></div>)}</div>
          </Section>
        : null}
    </div>
  );
}

export function App() {
  const info = page.info;
  const working = page.progress?.busy || page.busy;
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "whisper"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={cards(info)} />
      <Panel page={page} id="create" icon="&#xf130;" title="Transcribe" hint="Whisper · speech to text">
        <Create />
      </Panel>
      <ProgressBar progress={page.progress} busy={!!working} status={page.status} failed={!!page.error} phases={PHASES} />
      {session.length
        ? <Panel page={page} id="result" icon="&#xf15c;" title="Transcript" hint={session[shown.at]?.name ?? ""}>
            <Result />
          </Panel>
        : null}
      {session.length > 1
        ? <Panel page={page} id="earlier" icon="&#xf1da;" title="This session" hint="kept in this page until it is reloaded - the server stores no transcripts">
            <div class="songs">{session.map((d, i) => (
              <div class={{ song: true, big: i === shown.at }}>
                <div class="desc">{d.name}</div>
                <div class="hint">{d.t.text.trim().slice(0, 160)}</div>
                <div class="meta"><span>{`${d.t.language} · ${mss(d.t.duration)}`}</span>
                  <span class="acts"><button type="button" class="tbtn" on={{ click: () => { shown.at = i; page.render(); } }}>show</button></span></div>
              </div>
            ))}</div>
          </Panel>
        : null}
    </div>
  );
}
