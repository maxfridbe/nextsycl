/** Haru-4B's page: a live, full-duplex voice conversation (it hears and speaks every 133 ms: it overlaps, back-channels and stops
 *  when cut in on). Its own settings only: the voice it speaks with (a saved recording: required), the character card, the
 *  card's language, the words' temperature and seed, and its options (guidance, eop-bias, speak-first, top-k, dry). No text to
 *  read aloud, no instructions, no turn detection, no tools, no sound history: the transcript is the page's. Settings are set
 *  before starting (a change while it runs would start the conversation over). */
import { jsx } from "../jsx.js";
import { NumberField, OptionFields, SeedField, SelectField } from "../../../kit/Fields.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, Stats, Top } from "../../../kit/Status.js";
import type { StatCard } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { StartBar, Transcript } from "../../../kit/Converse.js";
import { Labelled } from "../../../kit/TagText.js";
import { RefAudio, SavedVoices } from "../../../kit/Voices.js";
import { CARD_FIELDS, sessionOptions, voiceOf } from "../request.js";
import { conv, page, ready, start } from "../state.js";

const set = page.set.bind(page);

const CARD_LABEL: Record<(typeof CARD_FIELDS)[number], [string, string]> = {
  persona: ["persona", "Haru is a 29-year-old nurse in Denver, warm, chatty, laughs easily."],
  name: ["its name", "Haru"],
  other_name: ["your name", "Sam"],
  gender: ["gender", ""],
  backchannel: ["back-channels", ""],
  relationship: ["relationship", "Old friends from high school."],
  situation: ["situation", "A phone call to catch up after a long time."],
};

function setCard(k: string, v: string): void {
  page.form.card[k] = v;
  page.saveForm();
  page.render();
}

function Card() {
  const f = page.form;
  const text = (k: (typeof CARD_FIELDS)[number]) => (
    <label class="cardf">
      <span class="lab">{CARD_LABEL[k][0]}</span>
      <input attrs={{ placeholder: CARD_LABEL[k][1] }} props={{ value: f.card[k] ?? "" }} on={{ input: (e: Event) => setCard(k, (e.target as HTMLInputElement).value) }} />
    </label>
  );
  return (
    <div>
      <div class="lab">character card <span class="hint">who it is; empty fields keep its own (Haru, a college senior meeting you)</span></div>
      <textarea class="small" attrs={{ placeholder: `persona: ${CARD_LABEL.persona[1]}` }} props={{ value: f.card.persona ?? "" }}
                on={{ input: (e: Event) => setCard("persona", (e.target as HTMLTextAreaElement).value) }} />
      <div class="row">
        {text("name")}
        {text("other_name")}
        <SelectField label="gender" value={f.card.gender ?? ""} options={[["", "-"], ["female", "female"], ["male", "male"]]} onChange={(v) => setCard("gender", v)} />
        <SelectField label="back-channels" value={f.card.backchannel ?? ""} title="how often it says 'mm-hm' (the guide: no clear difference in tests)"
                     options={[["", "-"], ["low", "sparse"], ["mid", "moderate"], ["high", "frequent"]]} onChange={(v) => setCard("backchannel", v)} />
      </div>
      <div class="row">
        {text("relationship")}
        {text("situation")}
      </div>
    </div>
  );
}

function Settings() {
  const info = page.info;
  const rt = info?.realtime;
  if (!info || !rt) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const chosen = voiceOf(f, page.voices);
  const opts = sessionOptions(info);
  return (
    <fieldset class="settings" style={{ border: "0", padding: "0", margin: "0" }} attrs={{ disabled: conv.talk.on || conv.talk.connecting }}>
      <Labelled label="its voice" hint="required: a saved voice (3 s to 3 minutes of one speaker, clean) is how it sounds. Clone only your own voice or one you have permission to use">
        {page.voices.length
          ? <SavedVoices voices={page.voices} value={chosen} onChange={(v) => set("voice", v)}
                         onDelete={(n) => void page.deleteVoice(n, () => { if (page.form.voice === n) set("voice", ""); })} />
          : <div class="hint">No voice saved yet: record or pick one below and save it.</div>}
        <RefAudio audio={f.refAudio} name={f.refName} repaint={() => page.render()}
                  onPick={(a, n) => { page.form.refAudio = a; page.form.refName = n; page.render(); }}
                  onSaveVoice={() => void page.saveVoice({ sample: f.refAudio })} />
      </Labelled>
      <div class="row">
        <SelectField label="language" value={f.language} title="the card's wording; it answers in the language you speak"
                     options={rt.languages.map((l): [string, string] => [l, l])} onChange={(v) => set("language", v)} />
        <NumberField label="temperature" value={f.temperature} min={0} max={2} step={0.05} nullable placeholder="0.7" title="its words' sampling (0 to 2)" onChange={(v) => set("temperature", v)} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Card />
      {opts.length
        ? <Section page={page} id="advanced" title="Advanced (how it speaks and when)">
            <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} />
            <div class="hint">guidance (1 - 2): the audio head's guidance, higher keeps the voice closer to the recording. eop-bias: above 0 it starts speaking sooner. speak-first: it opens the conversation. top-k and dry: how its words are drawn.</div>
          </Section>
        : null}
    </fieldset>
  );
}

function cards(): StatCard[] {
  const rt = page.info?.realtime;
  const t = conv.talk;
  return [
    { icon: "&#xf086;", k: "conversation", v: t.on ? "live" : t.connecting ? "connecting" : "idle", sub: t.on ? t.phase : "" },
    { icon: "&#xf017;", k: "frame", v: rt ? `${rt.frame_ms} ms` : "—", sub: rt ? `${(1000 / Math.max(rt.frame_ms, 1)).toFixed(1)} frames a second, both ways` : "" },
    { icon: "&#xf130;", k: "voices saved", v: `${page.voices.length}`, sub: page.voices.length ? voiceOf(page.form, page.voices) : "needs one" },
    { icon: "&#xf27a;", k: "lines", v: `${t.lines.length}`, sub: "in the transcript" },
  ];
}

export function App() {
  const info = page.info;
  return (
    <div id="app">
      <Top icon="&#xf086;" title={info ? info.model : "haru"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={cards()} />
      <Panel page={page} id="converse" icon="&#xf086;" title="Conversation" hint="live: talk, it answers; it hears you while it speaks">
        <div class="create converse">
          <StartBar conv={conv} lockstep={true} onStart={start} />
          {!ready() && !conv.talk.on ? <div class="hint">Save a voice first: it speaks in a recording, and stays silent without one.</div> : null}
          {conv.talk.error ? <pre class="err">{conv.talk.error}</pre> : null}
          <Settings />
          <Transcript conv={conv} name={info?.model ?? "haru"} />
        </div>
      </Panel>
    </div>
  );
}
