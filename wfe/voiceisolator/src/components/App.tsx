/** The voice isolator's page: a recording in, its voice and its background out, before and after. The loaded checkpoint's own
 *  settings only (a streaming one: look-ahead; an offline one: chunk and crossfade), the answer's rate, the background file,
 *  the engine's options (chunks, precision, threads). No text, voice, seed or steps: it makes no new sound. */
import { jsx } from "../jsx.js";
import { baseName, fmtT, mss } from "../../../kit/fmt.js";
import { GoRow, OptionFields } from "../../../kit/Fields.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { More } from "../../../kit/More.js";
import { IsolateResult, IsolateSettings } from "../../../kit/Isolate.js";
import { Labelled } from "../../../kit/TagText.js";
import { RefAudio } from "../../../kit/Voices.js";
import type { Song } from "../../../kit/types.js";
import { go, last, page, ready } from "../state.js";
import { streaming } from "../request.js";

/** the phases the two checkpoints report: chunks of the offline render, lanes of the streamed one */
const PHASES: PhaseSpec[] = [
  { id: "isolate", say: (at, of) => `isolating: ${at}/${of}`, note: "the offline render, a pass over its chunks" },
  { id: "stream", say: (at, of) => `streaming: ${at}/${of} lanes`, note: "rendered as a live stream would be" },
];

function Create() {
  const info = page.info;
  const iso = info?.isolator;
  if (!info || !iso) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const opts = info.options ?? [];
  const set = <K extends keyof typeof f>(k: K, v: (typeof f)[K]) => page.set(k, v);
  return (
    <div class="create">
      <Labelled label="the recording" hint="any rate, WAV, MP3, FLAC, Ogg or M4A (stereo is mixed to mono) - a file or the microphone. Speech, singing and laughter are voice; music and noise are the background">
        <RefAudio audio={f.audio} name={f.name} repaint={() => page.render()}
                  onPick={(a, n) => { page.form.audio = a; page.form.name = n; page.render(); }} />
      </Labelled>
      <IsolateSettings iso={iso} values={f}
                       set={{ lookahead: (v) => set("lookahead", v), chunk: (v) => set("chunk", v), overlap: (v) => set("overlap", v), rate: (v) => set("rate", v),
                              background: (v) => set("background", v) }} />
      {opts.length
        ? <Section page={page} id="advanced" title="Advanced (the products)">
            <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} />
            <div class="hint">precision: bf16x2 (the default where its kernels are) keeps the voice within 1e-5 of float32's; fp32 is the reference's numbers; bf16 is faster and within 1e-3. chunks: offline chunks run together in one pass.</div>
          </Section>
        : null}
      <GoRow label="Isolate" busyLabel="Isolating…" icon="&#xf130;" disabled={!ready()} busy={page.busy} running={!!page.progress?.busy}
             onGo={() => void go()} onCancel={() => void page.cancel()} />
    </div>
  );
}

/** One earlier answer: its WAV (the voice, or the background) with the look-ahead it was rendered with */
function Earlier(props: { s: Song & { lookahead_ms?: number | null; role?: string } }) {
  const s = props.s;
  return (
    <div class="song">
      <div class="desc">{s.role ?? s.prompt}</div>
      <audio attrs={{ src: s.url, controls: true, preload: "none" }} />
      <div class="meta">
        <span>{`${mss(s.seconds)}${s.took ? ` · rendered in ${fmtT(s.took)}` : ""}${s.lookahead_ms != null ? ` · look-ahead ${s.lookahead_ms} ms` : ""}`}</span>
        <span class="acts"><a class="tbtn" attrs={{ href: s.url, download: baseName(s.url, "voice.wav") }}>save</a></span>
      </div>
    </div>
  );
}

export function App() {
  const info = page.info;
  const iso = info?.isolator;
  const working = page.progress?.busy || page.busy;
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "voice-isolator"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "isolation", false)} />
      <Panel page={page} id="create" icon="&#xf130;" title="Isolate" hint={`${info?.model ?? "voice isolator"} · ${iso ? (streaming(iso) ? "causal, as a live stream" : "offline, whole chunks") : "connecting…"}`}>
        <Create />
      </Panel>
      <ProgressBar progress={page.progress} busy={!!working} status={page.status} failed={!!page.error} phases={PHASES} />
      {last.answer
        ? <Panel page={page} id="result" icon="&#xf001;" title="Result" hint="before, the voice, the background">
            <IsolateResult source={last.source} answer={last.answer} />
          </Panel>
        : null}
      <Panel page={page} id="songs" icon="&#xf1da;" title="Isolated here" hint="made by this model, newest first">
        {!page.historyLoaded
          ? <Spinner label="Loading what was made…" />
          : page.history.length
            ? <More items={page.history} name="history" each={(s) => <Earlier s={s} />} />
            : <div class="hint">Nothing isolated yet.</div>}
      </Panel>
    </div>
  );
}
