/** S2 Pro's page: the text with free-form [tags] (a palette of the common ones; any short description in brackets works) and
 *  <|speaker:N|> turns, the model's own voice or a clone of a recording with its exact transcript, an optional direction, the
 *  sampling options. No voice design, no built-in voices, no language, no steps or guidance: the engine has none of them. */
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

/** The common tags (the engine's EVENTS = the card's list). Any short description in brackets (up to 60 characters) is read as a
 *  direction; heard on a clone (model-cards/audio/s2-pro.yml) the effects are mild, and none is ever read aloud. */
const TAGS: TagSpec[] = [
  { tag: "[pause]", hint: "a pause (not measurably longer when heard)" },
  { tag: "[short pause]", hint: "a short pause" },
  { tag: "[emphasis]", hint: "stress the words that follow" },
  { tag: "[laughing]", hint: "a laugh: a longer pause with a faint laugh or breath" },
  { tag: "[chuckle]", hint: "a chuckle" },
  { tag: "[sigh]", hint: "a sigh: a pause, at most a faint breath" },
  { tag: "[inhale]", hint: "an in-breath" },
  { tag: "[exhale]", hint: "an out-breath" },
  { tag: "[clearing throat]", hint: "a throat clear" },
  { tag: "[tsk]", hint: "a tsk" },
  { tag: "[whisper]", hint: "what follows quieter and lower (voiced, not a true whisper)" },
  { tag: "[low voice]", hint: "a low voice" },
  { tag: "[shouting]", hint: "what follows shouted" },
  { tag: "[screaming]", hint: "what follows screamed" },
  { tag: "[excited]", hint: "an excited delivery" },
  { tag: "[excited tone]", hint: "an excited tone" },
  { tag: "[sad]", hint: "a sad delivery" },
  { tag: "[angry]", hint: "an angry delivery" },
  { tag: "[surprised]", hint: "a surprised delivery" },
  { tag: "[shocked]", hint: "a shocked delivery" },
  { tag: "[delight]", hint: "a delighted delivery" },
  { tag: "[panting]", hint: "out of breath" },
  { tag: "[singing]", hint: "sung" },
  { tag: "[volume up]", hint: "louder from here" },
  { tag: "[volume down]", hint: "quieter from here" },
  { tag: "[low volume]", hint: "a low volume" },
  { tag: "[echo]", hint: "an echo" },
  { tag: "[with strong accent]", hint: "a strong accent" },
  { tag: "[audience laughter]", hint: "an audience laughing" },
  { tag: "[interrupting]", hint: "cutting in on the previous speaker" },
  { tag: "<|speaker:0|>", hint: "the next turn is speaker 0 (with a clone, the recording's voice)", line: true },
  { tag: "<|speaker:1|>", hint: "the next turn is speaker 1 (the model's own voice, not the clone)", line: true },
  { tag: "<|speaker:2|>", hint: "the next turn is speaker 2", line: true },
];

const DRAMA_TAGS: TagSpec[] = [
  { tag: "[laughs]", hint: "a laugh" },
  { tag: "[sighs]", hint: "a sigh" },
  ...Array.from({ length: 16 }, (_, n) => ({
    tag: `<|speaker:${n}|>`, hint: `start a turn for speaker ${n}`, line: true,
  })),
];

/** 21.5 frames a second of speech (44.1 kHz / 2048), then the codec decodes them */
const FPS = 44100 / 2048;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "one acoustic frame at a time" },
  { id: "decode", say: () => "decoding the sound" },
];

const set = page.set.bind(page);

function Create() {
  const info = page.info;
  if (!info || !info.speech) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const drama = info.arch === "drama-3";
  const opts = info.options ?? [];
  const clone = f.source === "clone";
  const saved = page.voices.some((v) => v.name === f.voice && usableVoice(v));
  return (
    <div class="create">
      <Labelled label="text" hint="what to say; tags in square brackets anywhere in it steer how, speaker turns split it between voices">
        <TagText id="s2p-text" value={f.text} tags={drama ? DRAMA_TAGS : TAGS}
                 placeholder={drama ? "<|speaker:0|>Is that our train? <|speaker:1|>[laughs] That is a bicycle." : "Listen carefully. [whisper] The treasure is under the old oak. [laughing] Or so they say."}
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help={drama ? "Use speaker tags numbered 0 to 15. Place [laughs] or [sighs] at the moment of the cue. A single recording supplies speaker 0." : "Any short description in brackets is a direction - [whisper], [excited tone], [speaking slowly] - and is never read aloud; the buttons are the common ones. Heard on a clone the effects are mild. <|speaker:N|> starts a turn by speaker N: one recording is speaker 0, the others get the model's own voices."} />
      </Labelled>
      <Labelled label="the voice" hint="no voice design and no built-in voices: the model's own (it varies with the seed) or a clone of a recording">
        <ChipSelect items={[["own", "the model's own voice"], ["clone", "clone a recording"]]} value={f.source} onChange={(v) => set("source", v === "clone" ? "clone" : "own")} />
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
                  <Labelled label="the voice to clone" hint="10-30 s of one person speaking clearly, at most 30 s (WAV, MP3, FLAC, Ogg, M4A) - a file or the microphone">
                    <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                              onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                              onSaveVoice={() => void page.saveVoice({ sample: f.refAudio, text: f.refText })} />
                  </Labelled>
                  <Labelled label="what the recording says" hint="required: its exact transcript">
                    <TagText id="s2p-reftext" value={f.refText} placeholder="Good morning. The bread is still warm and the coffee is ready." onInput={(v) => set("refText", v)} onSubmit={go} />
                  </Labelled>
                </div>}
          </div>
        : null}
      <Labelled label="direction" hint="optional: how it should be said, for the whole text - it becomes a tag in front of it">
        <TagText id="s2p-instr" value={f.instructions} placeholder="speaking warmly and slowly" onInput={(v) => set("instructions", v)} onSubmit={go} />
      </Labelled>
      <div class="row">
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 120} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      {opts.length
        ? <Section page={page} id="advanced" title="Advanced (the sampling)">
            <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} />
            <div class="hint">{drama ? "Each take shares 2,048 rows between the prompt, any reference and up to 60 seconds of speech." : "A 36-layer slow model draws the first code. A four-layer model draws the other nine."}</div>
          </Section>
        : null}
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
      <Top icon="&#xf130;" title={info ? info.model : "s2-pro"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", false)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint={info?.arch === "drama-3" ? "Drama 3 · Built with Fish Audio" : "S2 Pro · clone, free-form tags, speaker turns"}>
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
