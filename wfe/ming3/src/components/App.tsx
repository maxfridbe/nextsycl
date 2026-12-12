/** Ming-3.0-tts's page: its five ways to ask for a voice (a built-in one, a description, a recording with its transcript, a
 *  delivery instruction, emotion / speed / pitch / volume / dialect), the inline sounds it reads, the flow head's steps and
 *  guidance. Every control is one the engine reads (audio/ming3/src/lib.rs); no "direction" field (the engine has none). */
import { jsx } from "../jsx.js";
import { mss, pretty } from "../../../kit/fmt.js";
import { ChipSelect, GoRow, NumberField, OptionFields, SeedField, SelectField } from "../../../kit/Fields.js";
import { History } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { SoundCard } from "../../../kit/History.js";
import { TagText, Labelled } from "../../../kit/TagText.js";
import type { TagSpec } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices, VoicePresets } from "../../../kit/Voices.js";
import type { Info } from "../../../kit/types.js";
import { choices, OWN_OPTIONS } from "../request.js";
import type { Mode } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** The inline sounds the checkpoint was trained on (model-cards/audio/ming3-tts.yml annotations: all "unverified": trained per
 *  the model's README, not measured in this port) */
const TAGS: TagSpec[] = [
  { tag: "[Breathing]", hint: "an audible breath (unverified)" },
  { tag: "[Cough]", hint: "a cough (unverified)" },
  { tag: "[Sigh]", hint: "a sigh (unverified)" },
  { tag: "[Laughter]", hint: "laughter (unverified)" },
  { tag: "[Surprise-ah]", hint: 'a surprised "ah" (unverified)' },
  { tag: "[Surprise-oh]", hint: 'a surprised "oh" (unverified)' },
  { tag: "[Dissatisfaction-hnn]", hint: 'a disgruntled "hnn" (unverified)' },
  { tag: "[Uhm]", hint: "a hesitation filler (unverified)" },
  { tag: "[Confirmation-en]", hint: 'an affirming "en" (unverified)' },
  { tag: "[Question-ei]", hint: 'a questioning "ei" (unverified)' },
  { tag: "[Question-ah]", hint: 'a questioning "ah" (unverified)' },
  { tag: "[Question-en]", hint: 'a questioning "en" (unverified)' },
  { tag: "[Question-oh]", hint: 'a questioning "oh" (unverified)' },
  { tag: "[Question-huh]", hint: 'a questioning "huh" (unverified)' },
];

const LANGS: Record<string, string> = { zh: "Chinese", en: "English", ja: "Japanese", ko: "Korean", de: "German", fr: "French", es: "Spanish" };

/** The checkpoint's own control words (Chinese), each with what it means */
const GLOSS: Record<string, string> = {
  "高兴": "happy", "悲伤": "sad", "愤怒": "angry", "恐惧": "fearful", "厌恶": "disgusted", "惊讶": "surprised", "中性": "neutral",
  "慢速": "slow", "中速": "medium", "快速": "fast", "低": "low", "中": "medium", "高": "high",
  cantonese: "Cantonese", "chuanyu dialect": "Sichuanese",
};
const gloss = (v: string): [string, string] => [v, GLOSS[v] ? `${v} (${GLOSS[v]})` : v];

const VOICE_HINTS = (v: string): string =>
  v === "US_Emma" ? "American English, female" : v === "UK_George" ? "British English, male" : v === "UK_Charlotte" ? "British English, female" : "a Chinese voice of the checkpoint";

/** Ming draws 12.5 latent frames a second of speech, a text fragment at a time; the AudioVAE then decodes them */
const FPS = 12.5;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the text and the recording" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the language model and the flow head, a frame at a time" },
  { id: "decode", say: (at, of) => `decoding fragment ${at}/${of}` },
];

const MODES: [Mode, string, string][] = [
  ["voice", "built-in voice", "one of the 36 built-in voices"],
  ["design", "voice design", "a voice made up from a description"],
  ["clone", "voice cloning", "a recording and its exact transcript"],
  ["delivery", "delivery instruction", "how to sound, with no voice chosen"],
  ["controls", "emotion · speed · dialect", "the delivery by the checkpoint's own controls, over a recording's timbre"],
];

const set = page.set.bind(page);

function Text() {
  const f = page.form;
  return (
    <Labelled label="text" hint="what to say; punctuation sets the pauses; a long text is cut at its punctuation and each part spoken on its own">
      <TagText id="mg3-text" value={f.text} tags={TAGS} placeholder="Good morning. [Sigh] The bread is still warm, and the coffee is ready."
               onInput={(v) => set("text", v)} onSubmit={go}
               help="Write the sounds with their brackets and capitals as shown. Numbers are not spelled out for you: write them as words when the reading matters." />
    </Labelled>
  );
}

function Recording(needText: boolean) {
  const f = page.form;
  const saved = page.voices.some((v) => v.name === f.saved);
  return (
    <div>
      {page.voices.length
        ? <Labelled label="a saved voice" hint={needText ? "needs the transcript it was saved with; or a recording below" : "or a recording below"}>
            <SavedVoices voices={page.voices} value={f.saved} usable={(v) => !needText || !!v.text}
                         onChange={(v) => set("saved", v)}
                         onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.saved === n) set("saved", ""); })} />
          </Labelled>
        : null}
      {saved
        ? null
        : <div>
            <Labelled label={needText ? "the voice to clone" : "the voice (optional)"}
                      hint={needText ? "up to about 15 s of one person speaking clearly (the prompt, its transcript, the text and the speech share 512 positions)"
                                     : "its timbre is kept and the delivery below applied; without one the model picks the voice"}>
              <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                        onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                        onSaveVoice={() => void page.saveVoice({ sample: f.refAudio, text: f.refText })} />
            </Labelled>
            {needText
              ? <Labelled label="what the recording says" hint="required, word for word: a recording without its transcript is refused (the model learned the voice from sound and words together)">
                  <TagText id="mg3-reftext" value={f.refText} placeholder="Good morning. The bread is still warm and the coffee is ready." onInput={(v) => set("refText", v)} onSubmit={go} />
                </Labelled>
              : null}
          </div>}
    </div>
  );
}

function Controls(info: Info) {
  const f = page.form;
  const sel = (label: string, name: "emotion" | "speed" | "pitch" | "volume" | "dialect", title: string) => (
    <SelectField label={label} value={f[name]} title={title} options={[["", "choose"], ...choices(info.options, name).map(gloss)]} onChange={(v) => set(name, v)} />
  );
  return (
    <div>
      {Recording(false)}
      <Labelled label="the delivery" hint="one kind at a time: the checkpoint has a task for each">
        <ChipSelect value={f.control} onChange={(v) => set("control", v as typeof f.control)}
                    items={[["emotion", "emotion", "one of seven emotions"], ["basic", "speed · pitch · volume", "all three together"], ["dialect", "dialect", "Cantonese or Sichuanese"]]} />
      </Labelled>
      <div class="row">
        {f.control === "emotion" ? sel("emotion", "emotion", "the emotion (the recording gives the voice)") : null}
        {f.control === "basic" ? sel("speed", "speed", "the speaking speed") : null}
        {f.control === "basic" ? sel("pitch", "pitch", "the pitch") : null}
        {f.control === "basic" ? sel("volume", "volume", "the volume") : null}
        {f.control === "dialect" ? sel("dialect", "dialect", "a dialect (the recording gives the voice; the language line is not used)") : null}
      </div>
    </div>
  );
}

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const dialect = f.mode === "controls" && f.control === "dialect";
  const generic = (info.options ?? []).filter((o) => !OWN_OPTIONS.includes(o.name));
  return (
    <div class="create">
      <Labelled label="ask for" hint="the checkpoint has a task for each; the page sends the one you pick">
        <ChipSelect value={f.mode} onChange={(v) => set("mode", v as Mode)} items={MODES} />
      </Labelled>
      {Text()}
      {f.mode === "voice"
        ? <Labelled label="voice" hint="36 built-in voices; the Chinese ones speak every language it does">
            <VoicePresets voices={sp.voices} value={f.voice} hints={Object.fromEntries(sp.voices.map((v) => [v, VOICE_HINTS(v)]))} onChange={(v) => set("voice", v)} />
          </Labelled>
        : null}
      {f.mode === "design"
        ? <Labelled label="the voice" hint="required: age, gender, timbre, character - in English or Chinese. The same description with another seed is another speaker of that kind">
            <TagText id="mg3-instr" value={f.instructions} placeholder="A calm, warm woman in her thirties." onInput={(v) => set("instructions", v)} onSubmit={go} />
          </Labelled>
        : null}
      {f.mode === "delivery"
        ? <Labelled label="how to sound" hint="required: a delivery instruction, no voice is chosen">
            <TagText id="mg3-instr" value={f.instructions} placeholder="Sound like an encouraging sports coach, energetic and firm." onInput={(v) => set("instructions", v)} onSubmit={go} />
          </Labelled>
        : null}
      {f.mode === "clone" ? Recording(true) : null}
      {f.mode === "controls" ? Controls(info) : null}
      <div class="row">
        {sp.languages.length && !dialect
          ? <SelectField label="language" value={f.language} title="auto: Chinese and English as they are; name another so the text is read in it"
                         options={[["", "auto"], ...sp.languages.map((l): [string, string] => [l, LANGS[l] ?? pretty(l)])]} onChange={(v) => set("language", v)} />
          : null}
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 600} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      {d
        ? <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d.steps} flow steps · guidance ${f.cfg ?? d.cfg})`}>
            <div class="row">
              <NumberField label="steps" value={f.steps} min={1} max={d.max_steps ?? 100} placeholder={String(d.steps)} nullable={true}
                           title="the flow head's Euler steps for each latent frame (more: slower; empty: the model's own)" onChange={(v) => set("steps", v)} />
              <NumberField label="guidance (cfg)" value={f.cfg} min={0} max={d.max_cfg ?? 20} step={0.1} placeholder={String(d.cfg)} nullable={true}
                           title="the flow head's guidance (empty: the model's own)" onChange={(v) => set("cfg", v)} />
            </div>
            {generic.length ? <OptionFields options={generic} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} /> : null}
            <div class="hint">split: the text is cut into fragments of about that many words or characters. trim: the silence the model leaves after each fragment cut to 0.3 s (1, the default; 0 keeps it).</div>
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
    saveVoice: page.form.mode === "design" ? (s: { url: string; instructions?: string | null }) => void page.saveVoice({ file: s.url, description: s.instructions }) : undefined,
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: { voice?: string | null; language?: string | null; cloned?: boolean }) => `${s.cloned ? "cloned voice" : s.voice ?? ""}${s.language ? ` · ${s.language}` : ""}`.replace(/^ · /, ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "ming3-tts"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", false)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="Ming-3.0-tts · 44.1 kHz, seven languages">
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
