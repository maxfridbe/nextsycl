/** Libra-TTS's page: eight built-in voices, 16 languages, twelve speaking styles (the only instructions it takes) read slower or faster,
 *  and its inline vocal tags. No cloning (off on the card, the user's decision), no recording, no saved voices, no free-form instructions,
 *  no steps or guidance (no flow stage). */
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
import { VoicePresets } from "../../../kit/Voices.js";
import { SHOWN_OPTIONS, STYLES } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** The vocal tags the model was trained on (model-cards/audio/libra-tts.yml annotations): every one is marked "unverified" there -
 *  trained per the model's config.json and README, not measured in this port - and so is every tooltip here */
const TAG_NAMES = ["laugh", "chuckle", "giggle", "snicker", "sigh", "gasp", "breath", "heavy breath", "exhales", "phew", "short pause", "long pause", "cough",
                   "throat-clearing", "sneeze", "yawn", "sob", "cry", "whimper", "groan", "tsk", "shout"];
const TAGS: TagSpec[] = TAG_NAMES.map((n) => ({ tag: `<${n}>`, hint: `${n} where the tag stands (unverified: not measured in this port)` }));

/** The eight voices (model-cards/guides/libra-tts.md); every voice speaks every language */
const VOICE_HINTS: Record<string, string> = {
  nina: "female (the default)", sofia: "female", aliya: "female", maya: "female", omar: "male", jon: "male", bob: "male", sam: "male",
};

const LANGS: Record<string, string> = {
  en: "English", zh: "Chinese", ja: "Japanese", ko: "Korean", de: "German", fr: "French", es: "Spanish", it: "Italian", pt: "Portuguese", ru: "Russian",
  ar: "Arabic", hi: "Hindi", pa: "Punjabi", bn: "Bengali", ur: "Urdu", id: "Indonesian",
};

/** Libra draws 12.5 frames a second of speech (a low-rank talker and a residual-code predictor); the 12 Hz codec decodes them */
const FPS = 12.5;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: (at, of) => `reading the text (${at}/${of} utterances)` },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the talker, a frame at a time" },
  { id: "decode", say: (at, of) => `decoding utterance ${at}/${of}` },
];

const set = page.set.bind(page);

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const opts = (info.options ?? []).filter((o) => SHOWN_OPTIONS.includes(o.name) && o.name !== "pace");
  const pace = (info.options ?? []).some((o) => o.name === "pace");
  return (
    <div class="create">
      <Labelled label="text" hint="ordinary written text: numbers, dates, times and currencies are read as written; long text is read in utterances of up to about 20 s">
        <TagText id="lb-text" value={f.text} tags={TAGS} placeholder="Good morning. <breath> The bread is still warm, and the coffee is ready."
                 onInput={(v) => set("text", v)} onSubmit={go}
                 help="The vocal tags are each a word of their own; every one is unverified on this port (trained per the model's README, not measured). Japanese is read as written: give kana where a reading matters." />
      </Labelled>
      <Labelled label="voice" hint="eight voices; every one speaks every language (none chosen: nina)">
        <VoicePresets voices={sp.voices} value={f.voice} hints={VOICE_HINTS} onChange={(v) => set("voice", f.voice === v ? "" : v)} />
      </Labelled>
      <Labelled label="style" hint="optional: one of the twelve the model knows - it refuses any other instruction">
        <ChipSelect items={STYLES.map((s): [string, string] => [s, s])} value={f.style} none={true} onChange={(v) => { set("style", v); if (!v) set("pace", ""); }} />
      </Labelled>
      {pace && f.style
        ? <Labelled label="pace" hint="the style read slower or faster">
            <ChipSelect items={[["slow", "slower"], ["fast", "faster"]]} value={f.pace} none={true} onChange={(v) => set("pace", v)} />
          </Labelled>
        : null}
      <div class="row">
        {sp.languages.length
          ? <SelectField label="language" value={f.language} title="auto: each sentence by its script (Latin script is read as English: name German, French, Spanish, Italian, Portuguese or Indonesian)"
                         options={[["", "auto"], ...sp.languages.map((l): [string, string] => [l, LANGS[l] ?? pretty(l)])]} onChange={(v) => set("language", v)} />
          : null}
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 3600} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      {opts.length
        ? <Section page={page} id="advanced" title="Advanced (the sampling)">
            <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} />
            <div class="hint">greedy: always the likeliest code, a deterministic read. The same seed repeats a read exactly.</div>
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
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: { voice?: string | null; language?: string | null }) => `${s.voice ?? ""}${s.language ? ` · ${s.language}` : ""}`.replace(/^ · /, ""),
    textLabel: "text",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "libra-tts"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", false)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="Libra-TTS · 24 kHz, 16 languages, 8 voices">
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
