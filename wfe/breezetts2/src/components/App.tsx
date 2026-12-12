/** Breeze TTS 2's page: the text with its vocal events (a clickable palette), a voice designed from a description or cloned from a
 *  recording and its exact transcript (and directed by instructions), the guidance for instructions, the sampling options.
 *  No built-in voices, no language, no steps: the engine has none of them. */
import { jsx } from "../jsx.js";
import { mss } from "../../../kit/fmt.js";
import { ChipSelect, GoRow, NumberField, OptionFields, SeedField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { TagText, Labelled } from "../../../kit/TagText.js";
import type { TagSpec } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices } from "../../../kit/Voices.js";
import { usableVoice } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** The vocal events it reads (the engine's EVENTS; model-cards/audio/breeze-tts-2.yml annotations: what each does, as heard) */
const TAGS: TagSpec[] = [
  { tag: "(laugh)", hint: "a laugh - heard as mostly a pause with at most a faint chuckle" },
  { tag: "(sigh)", hint: "a soft, breathy sigh" },
  { tag: "(cough)", hint: "a short cough" },
  { tag: "(clears throat)", hint: "a throat clear" },
  { tag: "[笑]", hint: "a laugh (Chinese): mostly a pause, a short faint sound" },
  { tag: "[叹气]", hint: "a sigh (Chinese)" },
  { tag: "[咳嗽]", hint: "a cough (Chinese)" },
  { tag: "[清嗓子]", hint: "a throat clear (Chinese)" },
];

/** 12.5 frames a second of speech, then the codec decodes them */
const FPS = 12.5;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the backbone, a frame at a time" },
  { id: "decode", say: () => "decoding the sound" },
];

const set = page.set.bind(page);

function Create() {
  const info = page.info;
  if (!info || !info.speech) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const opts = info.options ?? [];
  const clone = f.source === "clone";
  const saved = page.voices.some((v) => v.name === f.voice && usableVoice(v));
  const ins = f.instructions.trim() !== "";
  return (
    <div class="create">
      <Labelled label="text" hint="what to say, English or Chinese; the vocal events below go in among the words">
        <TagText id="bz2-text" value={f.text} tags={TAGS} placeholder="I can't believe you actually did that. (laugh) Let's go home now."
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="Events are read as written, not said aloud; other brackets and parentheses are pauses. (laugh) and [笑] come out mostly as a pause." />
      </Labelled>
      <Labelled label="the voice" hint="no built-in voices: describe one, or clone a recording">
        <ChipSelect items={[["design", "design from a description"], ["clone", "clone a recording"]]} value={f.source} onChange={(v) => set("source", v === "clone" ? "clone" : "design")} />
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
                  <Labelled label="the voice to clone" hint="a few seconds of one person speaking clearly (WAV, MP3, FLAC, Ogg, M4A) - a file or the microphone">
                    <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                              onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                              onSaveVoice={() => void page.saveVoice({ sample: f.refAudio, text: f.refText })} />
                  </Labelled>
                  <Labelled label="what the recording says" hint="required: its exact transcript">
                    <TagText id="bz2-reftext" value={f.refText} placeholder="Good morning. The bread is still warm and the coffee is ready." onInput={(v) => set("refText", v)} onSubmit={go} />
                  </Labelled>
                </div>}
            <Labelled label="direction" hint="optional: steer the cloned voice - how it should sound">
              <TagText id="bz2-instr" value={f.instructions} placeholder="Speak softly, as if telling a secret." onInput={(v) => set("instructions", v)} onSubmit={go} />
            </Labelled>
          </div>
        : <Labelled label="the voice to make up" hint="optional: age, gender, timbre, pace, mood - empty: the model's own voice (it varies with the seed)">
            <TagText id="bz2-instr" value={f.instructions} placeholder="A calm elderly woman with a soft, slightly raspy voice, speaking slowly and warmly."
                     onInput={(v) => set("instructions", v)} onSubmit={go} />
          </Labelled>}
      <div class="row">
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 120} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (guidance ${f.cfg ?? d?.cfg ?? "—"}${ins ? "" : ", unused without instructions"})`}>
        <div class="row">
          <NumberField label="guidance (cfg)" value={f.cfg} min={1} max={d?.max_cfg ?? 20} step={0.1} placeholder={String(d?.cfg ?? "")} nullable={true}
                       title="how hard the instruction steers the voice (1: none; empty: the model's own). Used only when there are instructions - design or direction" onChange={(v) => set("cfg", v)} />
        </div>
        {opts.length ? <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} /> : null}
        <div class="hint">A T5Gemma2 reads the text, a Qwen3 backbone draws a frame 12.5 times a second of speech and a depth decoder its other codes; the codec turns them into sound.</div>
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
    meta: (s: { cloned?: boolean }) => (s.cloned ? "cloned voice" : ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "breeze-tts-2"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", false)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="Breeze TTS 2 · design, clone, direction · English and Chinese">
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
