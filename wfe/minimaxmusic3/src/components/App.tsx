/** MiniMax Music 3's page: a song from a description and lyrics - the description, the lyrics with their structure tags a click
 *  away, the length, the seed, and under Advanced the flow stage's steps and guidance. No voices, no reference recording, no
 *  language: the model has none of them. */
import { jsx } from "../jsx.js";
import { mss } from "../../../kit/fmt.js";
import { ChipSelect, GoRow, NumberField, OptionFields, SeedField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { Spinner } from "../../../kit/Spinner.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Labelled, TagText } from "../../../kit/TagText.js";
import { LENGTHS, LYRIC_TAGS } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** The language model draws 25 frames a second of sound; the flow stage then renders them in windows of 8 s, 4 s apart */
const FPS = 25;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the prompt" },
  { id: "tokens", say: (at, of) => `composing: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the language model, a frame at a time" },
  { id: "flow", say: (at, of) => `rendering the sound: step ${at}/${of}` },
  { id: "decode", say: (at, of) => `decoding window ${at}/${of}` },
];

const set = page.set.bind(page);

function Create() {
  const info = page.info;
  const d = info?.defaults;
  if (!info || !d) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const opts = info.options ?? [];
  return (
    <div class="create">
      <Labelled label="description" hint="required: genre, tempo and key, mood, the voice (say who sings), instruments, arrangement">
        <TagText id="mm3-prompt" value={f.prompt} placeholder="Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate. Vocals: soft female lead. Arrangement: fingerpicked guitar, soft piano, brushed drums in the chorus."
                 onInput={(v) => set("prompt", v)} onSubmit={go} />
      </Labelled>
      <Labelled label="lyrics" hint="empty: an instrumental">
        <TagText id="mm3-lyrics" cls="lyrics" value={f.lyrics} tags={LYRIC_TAGS}
                 placeholder={"[verse]\nMorning light filtering through the pine\n[chorus]\nSoftly the world begins to breathe"}
                 help="Tags on lines of their own; text after a tag on its line is dropped. One sung line per line, 6-12 syllables; repeat the chorus where it should come back."
                 onInput={(v) => set("lyrics", v)} onSubmit={go} />
      </Labelled>
      <div class="row">
        <label>length <span class="hint">at most; the song may end sooner</span>
          <ChipSelect items={LENGTHS.filter(([, s]) => s <= d.max_seconds).map(([n, s]): [string, string] => [String(s), n])} value={String(f.seconds)}
                      onChange={(v) => set("seconds", Number(v))} />
        </label>
        <NumberField label="seconds" value={f.seconds} min={1} max={d.max_seconds} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d.steps} steps · guidance ${f.cfg ?? d.cfg})`}>
        <div class="row">
          <NumberField label="steps (each window)" value={f.steps} min={1} max={d.max_steps ?? 100} placeholder={String(d.steps)} nullable={true}
                       title="the flow stage's steps for each window (more: slower, often a little cleaner; empty: the model's own)" onChange={(v) => set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} min={1} max={d.max_cfg ?? 20} step={0.1} placeholder={String(d.cfg)} nullable={true}
                       title="the flow stage's guidance (1: none; empty: the model's own)" onChange={(v) => set("cfg", v)} />
        </div>
        {opts.length ? <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} /> : null}
        <div class="hint">{`The language model draws a frame 25 times a second of sound; the flow stage then makes ${mss(f.seconds)} in windows of 8 s, 4 s apart.`}</div>
      </Section>
      <GoRow label="Generate" busyLabel="Generating…" icon="&#xf0d0;" disabled={!ready()} busy={page.busy} running={!!page.progress?.busy}
             onGo={go} onCancel={() => void page.cancel()} />
    </div>
  );
}

export function App() {
  const info = page.info;
  const running = page.progress?.busy || page.busy;
  const act = {
    reuse,
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: { steps?: number; cfg?: number }) => `${s.steps ? `${s.steps} steps` : ""}${s.cfg ? ` · cfg ${+s.cfg.toFixed(2)}` : ""}`.replace(/^ · /, ""),
    textLabel: "lyrics",
  };
  return (
    <div id="app">
      <Top icon="&#xf001;" title={info ? info.model : "minimax-music3"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "song", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Create" hint="MiniMax Music 3 · songs, up to 6 minutes, 44.1 kHz stereo">
        <Create />
      </Panel>
      <ProgressBar progress={page.progress} busy={!!running} status={page.status} failed={!!page.error} phases={PHASES} />
      {page.result
        ? <Panel page={page} id="result" icon="&#xf001;" title="Result" hint={page.result.prompt.slice(0, 80)}>
            <SoundCard s={page.result} big={true} act={act} />
          </Panel>
        : null}
      <Panel page={page} id="songs" icon="&#xf1da;" title="Songs" hint="made by this model, newest first">
        <History items={page.history} loaded={page.historyLoaded} act={act} />
      </Panel>
    </div>
  );
}
