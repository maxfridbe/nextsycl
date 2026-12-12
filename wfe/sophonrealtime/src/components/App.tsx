/** Sophon-Realtime's page: a live voice conversation with a 32B brain that hears your speech itself, decides when you have
 *  finished and answers as it writes; cut in to stop it. Its own settings only: the voice (built-in or a saved one, cloned), the
 *  language, a system prompt, the longest pause before it answers anyway, the answer's length, temperature and seed, its options,
 *  and a turn typed as text. The sound tags (laughter, sighs ...) are shown only where the loaded card's talker performs them
 *  (info.speech.events): the -tags card. No text to read aloud here, no sound history: the transcript is the page's. */
import { jsx } from "../jsx.js";
import { NumberField, OptionFields, SeedField, SelectField } from "../../../kit/Fields.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, Stats, Top } from "../../../kit/Status.js";
import type { StatCard } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { StartBar, Transcript } from "../../../kit/Converse.js";
import { Labelled } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices, VoicePresets } from "../../../kit/Voices.js";
import { shownText, speakable, tagsOf, voiceOf } from "../request.js";
import { change, conv, page, ready, say, start } from "../state.js";

const set = page.set.bind(page);

/** a word on each tag the -tags card performs (model-cards/audio/sophon-realtime-32b-flash-tags.yml: what each does, tested) */
const TAG_HINT: Record<string, string> = {
  "[laughter]": "a laugh where it stands",
  "[breath]": "a breath where it stands",
  "[sigh]": "a sigh where it stands",
  "[cough]": "a cough - weak in English",
  "[quick_breath]": "a quick breath; sometimes read aloud",
  "<laughter>...</laughter>": "the words spoken laughing",
  "<strong>...</strong>": "the words stressed - weak in this build",
};

function Tags() {
  const tags = tagsOf(page.info);
  if (!tags.length) return null;
  return (
    <div>
      <div class="lab">sound tags it performs <span class="hint">the brain writes them in its replies (kept in the transcript); tell it in the instructions that it may use them, or it uses fewer</span></div>
      <div class="legend">{tags.map((t) => <span class="tg" attrs={{ title: TAG_HINT[t] ?? "" }}>{t}</span>)}</div>
    </div>
  );
}

function Settings() {
  const info = page.info;
  const rt = info?.realtime;
  if (!info || !rt) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const voice = voiceOf(info, f, page.voices);
  const saved = speakable(info, page.voices);
  const opts = info.options ?? [];
  return (
    <div>
      <Labelled label="voice" hint={rt.clone ? "its own, or a saved voice (cloned: 3-15 s of one speaker, clean). Clone only your own voice or one you have permission to use" : "its own"}>
        <VoicePresets voices={rt.voices} value={voice} onChange={(v) => change("voice", v)} />
        {saved.length
          ? <SavedVoices voices={saved} value={voice} onChange={(v) => change("voice", v)}
                         onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.voice === n) change("voice", ""); })} />
          : null}
        {rt.clone
          ? <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                      onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                      onSaveVoice={() => void page.saveVoice({ sample: f.refAudio })} />
          : null}
      </Labelled>
      <div class="row">
        <SelectField label="language" value={f.language} title="the language it speaks; Chinese and English are its best"
                     options={rt.languages.map((l): [string, string] => [l, l])} onChange={(v) => change("language", v)} />
      </div>
      <fieldset class="settings" style={{ border: "0", padding: "0", margin: "0" }} attrs={{ disabled: conv.talk.on || conv.talk.connecting }}>
        <Labelled label="instructions" hint="optional: the model's own system prompt (Sophon, one or two spoken sentences) when empty; set before starting">
          <textarea class="small" attrs={{ placeholder: "You are a friendly barista; keep answers short, and long ones welcome when asked." }} props={{ value: f.instructions }}
                    on={{ input: (e: Event) => set("instructions", (e.target as HTMLTextAreaElement).value) }} />
        </Labelled>
        <div class="row">
          <NumberField label="longest pause (s)" value={f.pause} min={0.3} max={30} step={0.1} nullable placeholder="2"
                       title="how long you may be silent before it answers anyway (the server holds at least 0.3 s)" onChange={(v) => set("pause", v)} />
          <NumberField label="answer at most (tokens)" value={f.maxTokens} min={1} max={32768} step={64} nullable placeholder="its own"
                       title="the most tokens in one answer (about 2,048 spoken in full by default)" onChange={(v) => set("maxTokens", v)} />
          <NumberField label="temperature" value={f.temperature} min={0} max={2} step={0.05} nullable placeholder="0.7" title="its words' sampling (0 to 2)" onChange={(v) => set("temperature", v)} />
          <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
        </div>
        {opts.length
          ? <Section page={page} id="advanced" title="Advanced (turns and the voice)">
              <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} />
              <div class="hint">turn-checks and turn-thresholds: the pauses (s) at which the brain asks whether you have finished, and the probability that answers at each. clone: a saved voice by its x-vector (quick start) or in context (closer to the recording, a later first word). greedy: the most likely token every time.</div>
            </Section>
          : null}
      </fieldset>
    </div>
  );
}

function Typed() {
  const f = page.form;
  return (
    <div class="row">
      <input attrs={{ placeholder: "or type a turn: it answers it aloud", disabled: !conv.talk.on }} props={{ value: f.say }} style={{ flex: "1 1 280px" }}
             on={{ input: (e: Event) => { page.form.say = (e.target as HTMLInputElement).value; }, keydown: (e: KeyboardEvent) => { if (e.key === "Enter") say(); } }} />
      <button type="button" class="tbtn" attrs={{ disabled: !conv.talk.on }} on={{ click: say }}>send</button>
    </div>
  );
}

function cards(): StatCard[] {
  const rt = page.info?.realtime;
  const t = conv.talk;
  return [
    { icon: "&#xf086;", k: "conversation", v: t.on ? "live" : t.connecting ? "connecting" : "idle", sub: t.on ? t.phase : "" },
    { icon: "&#xf130;", k: "hears / speaks", v: rt ? `${rt.input_rate / 1000} / ${rt.output_rate / 1000} kHz` : "—", sub: rt ? `${rt.voices.length} voices of its own${rt.clone ? " + saved ones" : ""}` : "" },
    { icon: "&#xf017;", k: "last answer", v: t.latency != null ? `${t.latency.toFixed(2)} s` : "—", sub: "first audio after you stopped" },
    { icon: "&#xf27a;", k: "lines", v: `${t.lines.length}`, sub: "in the transcript" },
  ];
}

export function App() {
  const info = page.info;
  return (
    <div id="app">
      <Top icon="&#xf086;" title={info ? info.model : "sophon-realtime"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={cards()} />
      <Panel page={page} id="converse" icon="&#xf086;" title="Conversation" hint="live: talk, it answers; cut in to stop it">
        <div class="create converse">
          <StartBar conv={conv} lockstep={false} onStart={() => { if (ready()) start(); }} />
          {conv.talk.error ? <pre class="err">{conv.talk.error}</pre> : null}
          <Settings />
          <Tags />
          <Transcript conv={conv} name={info?.model ?? "model"} show={(t) => shownText(info ?? null, t)} />
          <Typed />
        </div>
      </Panel>
    </div>
  );
}
