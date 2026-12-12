/** VibeVoice's page: a script of `Speaker N:` lines (up to four speakers) and a voice for each - a saved voice or a recording,
 *  cloned without a transcript; a speaker without one gets a voice of the model's own. The script box has insert buttons for the
 *  speakers and for "the next speaker's turn". The diffusion head's steps and guidance under Advanced. No built-in voices, no
 *  instructions, no language, no engine options (it has none). */
import { jsx } from "../jsx.js";
import { mss } from "../../../kit/fmt.js";
import { GoRow, NumberField, SeedField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Spinner } from "../../../kit/Spinner.js";
import { Labelled } from "../../../kit/TagText.js";
import { RefAudio } from "../../../kit/Voices.js";
import { insertSpeaker, MOST, nextSpeaker, orphans, speakersIn } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** The σ-VAE's frames are 7.5 a second of speech; the model ends the speech itself */
const FPS = 7.5;
const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the script and the voices" },
  { id: "tokens", say: (at, of) => `speaking: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the language model and the diffusion head, a frame at a time" },
];

const SCRIPT_ID = "vv-script";
const set = page.set.bind(page);

/** Put "Speaker N: " into the script at the caret */
function put(n: number): void {
  const el = document.getElementById(SCRIPT_ID) as HTMLTextAreaElement | null;
  const text = page.form.text;
  const r = insertSpeaker(text, el?.selectionStart ?? text.length, el?.selectionEnd ?? text.length, n);
  set("text", r.text);
  requestAnimationFrame(() => {
    const t = document.getElementById(SCRIPT_ID) as HTMLTextAreaElement | null;
    if (t) {
      t.focus();
      t.setSelectionRange(r.caret, r.caret);
    }
  });
}

function Script(most: number) {
  const f = page.form;
  const used = speakersIn(f.text);
  return (
    <Labelled label="script" hint="one turn a line, Speaker 1: ... Speaker 2: ... (numbered from 1); a line without a speaker continues the turn before it, a text without any is speaker 1's">
      <div class="tagtext">
        <textarea class="lyrics" attrs={{ id: SCRIPT_ID, placeholder: "Speaker 1: Welcome back to the show. Today we talk about gardens.\nSpeaker 2: Thanks for having me. I love tomatoes, so this is a good day.\nSpeaker 1: Then let's start with tomatoes." }}
                  props={{ value: f.text }}
                  on={{ input: (e: Event) => set("text", (e.target as HTMLTextAreaElement).value),
                        keydown: (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) go(); } }} />
        <div class="row">
          <span class="hint">put in at the cursor:</span>
          <span class="chips">
            {Array.from({ length: most }, (_, i) => (
              <button type="button" class="chip tag" attrs={{ title: `speaker ${i + 1}'s turn, at the start of a line` }}
                      on={{ mousedown: (e: Event) => e.preventDefault(), click: () => put(i + 1) }}>{`Speaker ${i + 1}:`}</button>
            ))}
            <button type="button" class="chip tag" attrs={{ title: "the speaker after the last turn (back to speaker 1 after the highest)" }}
                    on={{ mousedown: (e: Event) => e.preventDefault(), click: () => put(nextSpeaker(f.text, most)) }}>next speaker</button>
          </span>
        </div>
        <div class="hint">{used > most
          ? `The script has ${used} speakers; the model speaks ${most} at most.`
          : used ? `${used} speaker${used === 1 ? "" : "s"} in the script. Write naturally punctuated text: the model takes its pauses and intonation from it. English and Chinese are what it was trained on.`
            : "Write naturally punctuated text: the model takes its pauses and intonation from it. English and Chinese are what it was trained on."}</div>
      </div>
    </Labelled>
  );
}

/** A speaker's voice: a saved voice, or a recording (no transcript needed) */
function Speaker(i: number) {
  const f = page.form;
  const saved = page.voices.some((v) => v.name === f.voices[i]);
  const inScript = speakersIn(f.text) > i;
  return (
    <div class="sub">
      <div class="subhead">{`Speaker ${i + 1}`}{inScript ? "" : <span class="hint"> not in the script</span>}</div>
      <div class="subbody">
        <div class="row">
          <label>saved voice
            <select on={{ change: (e: Event) => { f.voices[i] = (e.target as HTMLSelectElement).value; page.saveForm(); page.render(); } }}>
              <option attrs={{ value: "" }} props={{ selected: !f.voices[i] }}>{page.voices.length ? "—" : "none saved yet"}</option>
              {page.voices.map((v) => <option attrs={{ value: v.name }} props={{ selected: f.voices[i] === v.name }}>{v.name}</option>)}
            </select>
          </label>
          {saved ? <audio attrs={{ src: `internal_api/voices/${f.voices[i]}.wav`, controls: true, preload: "none" }} /> : null}
        </div>
        {saved
          ? null
          : <RefAudio audio={f.refs[i] ?? ""} name={f.refNames[i] ?? ""} repaint={() => page.render()}
                      onPick={(a, n) => { f.refs[i] = a; f.refNames[i] = n; page.render(); }}
                      onSaveVoice={() => void page.saveVoice({ sample: f.refs[i] ?? "" })} />}
      </div>
    </div>
  );
}

function Voices(most: number) {
  const f = page.form;
  const lost = orphans(f, page.voices);
  return (
    <Labelled label="voices" hint="one a speaker, in order: a saved voice or a recording of 5-30 s of one person, no music or noise (no transcript needed). A speaker without one gets a voice the model makes up (it varies with the seed)">
      <div>{Array.from({ length: most }, (_, i) => Speaker(i))}</div>
      {lost.length ? <div class="hint">{`Speaker ${lost.join(", ")}'s voice is not used: the voices go in order, and an earlier speaker has none.`}</div> : null}
    </Labelled>
  );
}

function Create() {
  const info = page.info;
  const sp = info?.speech;
  if (!info || !sp) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const d = info.defaults;
  const most = Math.min(sp.speakers ?? MOST, MOST);
  return (
    <div class="create">
      {Script(most)}
      {Voices(most)}
      <div class="row">
        <NumberField label="at most (s)" value={f.seconds} min={1} max={d?.max_seconds ?? 5400} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d?.steps ?? 10} steps · guidance ${f.cfg ?? d?.cfg ?? 1.3})`}>
        <div class="row">
          <NumberField label="steps (each frame)" value={f.steps} min={1} max={d?.max_steps ?? 100} placeholder={String(d?.steps ?? 10)} nullable={true}
                       title="the diffusion head's steps for each frame (more: slower; empty: the model's own)" onChange={(v) => set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} min={0.1} max={d?.max_cfg ?? 20} step={0.1} placeholder={String(d?.cfg ?? 1.3)} nullable={true}
                       title="the diffusion head's guidance: higher holds the voice tighter, too high sounds harsh; empty: the model's own" onChange={(v) => set("cfg", v)} />
        </div>
        <div class="hint">A Qwen2.5-1.5B language model reads the script and the voices; a diffusion head draws each 7.5 Hz frame; the σ-VAE decoder makes the 24 kHz sound. It makes speech, not music, background sounds or overlapping speech.</div>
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
    shown: page.shown,
    toggle: (u: string) => { page.shown[u] = !page.shown[u]; page.render(); },
    meta: (s: { cloned?: boolean }) => (s.cloned ? "cloned voice" : ""),
    textLabel: "script",
  };
  return (
    <div id="app">
      <Top icon="&#xf130;" title={info ? info.model : "vibevoice"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "speech", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Speak" hint="VibeVoice-1.5B · long-form, up to four speakers, 24 kHz">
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
