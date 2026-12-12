/** Qwen3-TTS's page: one checkpoint's own controls. The three checkpoints (custom voices, voice design, cloning) share the
 *  engine and differ in what a request takes; the loaded one's info.speech says which, and the page shows that one's
 *  controls only - no tag palette (the model reads no inline tags), no steps or guidance (it has no flow stage). */
import { jsx } from "../jsx.js";
import { mss, pretty } from "../../../kit/fmt.js";
import { GoRow, NumberField, OptionFields, SeedField, SelectField } from "../../../kit/Fields.js";
import { History } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { SoundCard } from "../../../kit/History.js";
import { TagText, Labelled } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices, VoicePresets } from "../../../kit/Voices.js";
import type { Speech } from "../../../kit/types.js";
import { cloneKind, modeOf } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** The nine built-in voices of the custom checkpoint (model-cards/guides/qwen3-tts.md): a word on each */
const VOICE_HINTS: Record<string, string> = {
  vivian: "Chinese, female", serena: "Chinese, female", uncle_fu: "Chinese, older male", dylan: "Beijing dialect", eric: "Sichuan dialect",
  ryan: "English, male", aiden: "English, male", ono_anna: "Japanese, female", sohee: "Korean, female",
};

/** Qwen3-TTS draws 12.5 frames a second of speech; its codec then decodes them (no flow stage) */
const FPS = 12.5;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the talker, a frame at a time" },
  { id: "decode", say: (at, of) => `decoding window ${at}/${of}` },
];

const set = page.set.bind(page);

function Text() {
  const f = page.form;
  return (
    <Labelled label="text" hint="what to say; punctuation sets the pauses (brackets and parentheses become pauses, symbols are said as words)">
      <TagText id="q3t-text" value={f.text} tags={[]} placeholder="Good morning. The bread is still warm, and the coffee is ready."
               onInput={(v) => set("text", v)} onSubmit={go}
               help="Plain text: Qwen3-TTS reads no inline tags; how it is said goes in the instructions or the recording." />
    </Labelled>
  );
}

function Custom(sp: Speech) {
  const f = page.form;
  return (
    <div>
      {Text()}
      <Labelled label="voice" hint="nine built-in voices; each speaks every language, its own is its most natural">
        <VoicePresets voices={sp.voices} value={f.voice} hints={VOICE_HINTS} onChange={(v) => set("voice", v)} />
      </Labelled>
      <Labelled label="how to say it" hint="optional: the mood, the pace, the delivery">
        <TagText id="q3t-instr" value={f.instructions} placeholder="Cheerful and a little hurried, as if late for a train." onInput={(v) => set("instructions", v)} onSubmit={go} />
      </Labelled>
    </div>
  );
}

function Design() {
  const f = page.form;
  return (
    <div>
      {Text()}
      <Labelled label="the voice" hint="required: who speaks - age, gender, timbre, pace, emotion, accent, the setting. The same description with another seed is another speaker of that kind">
        <TagText id="q3t-instr" value={f.instructions} placeholder="A calm elderly woman with a soft, slightly raspy voice, speaking slowly and warmly." onInput={(v) => set("instructions", v)} onSubmit={go} />
      </Labelled>
    </div>
  );
}

function Clone(sp: Speech) {
  const f = page.form;
  const saved = page.voices.some((v) => v.name === f.voice);
  const kind = cloneKind(sp, f, page.voices);
  return (
    <div>
      {Text()}
      {page.voices.length
        ? <Labelled label="a saved voice" hint="or a recording below">
            <SavedVoices voices={page.voices} value={f.voice} onChange={(v) => set("voice", v)}
                         onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.voice === n) set("voice", ""); })} />
          </Labelled>
        : null}
      {saved
        ? null
        : <div>
            <Labelled label="the voice to clone" hint="3-15 s of one person speaking clearly, little noise or music (WAV, MP3, FLAC, Ogg, M4A) - a file or the microphone">
              <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                        onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                        onSaveVoice={() => void page.saveVoice({ sample: f.refAudio, text: f.refText })} />
            </Labelled>
            {sp.clone_takes_text
              ? <Labelled label="what the recording says" hint="optional: with it the model also hears the recording itself and continues it - a closer clone, the delivery too">
                  <TagText id="q3t-reftext" value={f.refText} placeholder="Good morning. The bread is still warm and the coffee is ready." onInput={(v) => set("refText", v)} onSubmit={go} />
                </Labelled>
              : null}
          </div>}
      <div class="modeline">
        {kind === "in-context"
          ? <span><b>in-context clone</b>: the voice and the delivery of the recording are continued</span>
          : <span><b>x-vector clone</b>: the timbre of the recording only{sp.clone_takes_text ? " (add what it says for a closer, in-context clone)" : ""}</span>}
      </div>
      <div class="hint">The Base checkpoint takes no instructions: the voice and its manner come from the recording.</div>
    </div>
  );
}

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const max = info.defaults?.max_seconds ?? 600;
  const mode = modeOf(sp);
  const opts = info.options ?? [];
  return (
    <div class="create">
      {mode === "custom" ? Custom(sp) : mode === "design" ? Design() : mode === "clone" ? Clone(sp) : <div class="hint">This checkpoint reports nothing this page knows.</div>}
      <div class="row">
        {sp.languages.length
          ? <SelectField label="language" value={f.language} title="auto: the model's guess; name it when the text is short or mixes languages"
                         options={[["", "auto"], ...sp.languages.map((l): [string, string] => [l, pretty(l)])]} onChange={(v) => set("language", v)} />
          : null}
        <NumberField label="at most (s)" value={f.seconds} min={1} max={max} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      {opts.length
        ? <Section page={page} id="advanced" title="Advanced (the sampling)">
            <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} />
            <div class="hint">The talker draws a frame 12.5 times a second of speech, its code predictor the other fifteen codes; the codec turns them into sound.</div>
          </Section>
        : null}
      <GoRow label="Speak" busyLabel="Speaking…" icon="&#xf130;" disabled={!ready()} busy={page.busy} running={!!page.progress?.busy}
             onGo={go} onCancel={() => void page.cancel()} />
    </div>
  );
}

const MODE_TITLE = { custom: "built-in voices", design: "voice design", clone: "voice cloning", unknown: "" } as const;

export function App() {
  const info = page.info;
  const mode = modeOf(info?.speech);
  const speaking = page.progress?.busy || page.busy;
  const act = {
    reuse,
    saveVoice: mode === "design" ? (s: { url: string; instructions?: string | null }) => void page.saveVoice({ file: s.url, description: s.instructions }) : undefined,
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: { voice?: string | null; language?: string | null; cloned?: boolean }) => `${s.cloned ? "cloned voice" : s.voice ?? ""}${s.language ? ` · ${s.language}` : ""}`.replace(/^ · /, ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "qwen3-tts"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", false)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint={`Qwen3-TTS · ${MODE_TITLE[mode]}`}>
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
