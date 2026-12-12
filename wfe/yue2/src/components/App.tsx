/** YuE2's page: a song with vocals from a style and lyrics (English and Mandarin) - the style, the lyrics with their section tags a
 *  click away, the most it may run, the seed; under Advanced the score it writes first (cot), a score to sing over (abc), steps and
 *  guidance. With SheetSage2 loaded it also makes a cover from a recording: sung anew, or played (instrumental); the score of a
 *  recording alone (score-only). Every song says the score it was sung over, to sing again with new words. Non-commercial (CC BY-NC 4.0). */
import { jsx } from "../jsx.js";
import { mss } from "../../../kit/fmt.js";
import { ChipSelect, GoRow, NumberField, SelectField, SeedField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { Spinner } from "../../../kit/Spinner.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Labelled, TagText } from "../../../kit/TagText.js";
import { RefAudio } from "../../../kit/Voices.js";
import { LENGTHS, LYRIC_TAGS, SCORE_TOKENS, canCover, covering, hasOption } from "../request.js";
import type { Cot } from "../request.js";
import { go, page, ready, reuse, singAgain } from "../state.js";

/** The phases the engine reports: the recording's transcription (a cover), the prompt, the score and the semantic codes (25 a second), the flow, the VAE */
const FPS = 25;
const PHASES: PhaseSpec[] = [
  { id: "transcribe", say: (at, of) => `reading the recording's score: ${at}/${of}`, note: "SheetSage2" },
  { id: "prompt", say: () => "reading the prompt" },
  { id: "score", say: (at) => `writing the score: ${at} tokens`, note: "melody and chords, as ABC" },
  { id: "tokens", say: (at, of) => `composing: ${mss(at / FPS)} of up to ${mss(of / FPS)}`, note: "the semantic codes, 25 a second" },
  { id: "flow", say: (at, of) => `rendering the sound: step ${at}/${of}` },
  { id: "decode", say: (at, of) => `decoding window ${at}/${of}` },
];

const set = page.set.bind(page);

function Check(props: { label: string; checked: boolean; title: string; onChange: (v: boolean) => void }) {
  return (
    <label attrs={{ title: props.title }}>{props.label}
      <input attrs={{ type: "checkbox" }} props={{ checked: props.checked }} on={{ change: (e: Event) => props.onChange((e.target as HTMLInputElement).checked) }} />
    </label>
  );
}

function Create() {
  const info = page.info;
  const d = info?.defaults;
  if (!info || !d) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const cover = covering(info, f);
  const instrumental = cover && f.instrumental;
  const cots: [string, string, string][] = [
    ["", cover ? "melody (default for a cover)" : "full (default)", cover ? "a melody-only score: upstream's recommendation for covers" : "a chord-annotated score first, then the music"],
    ...(cover ? [] : [["melody", "melody", "a melody-only score"] as [string, string, string]]),
    ...(cover ? [["full", "full", "the recording's chords too: closer to its harmony"] as [string, string, string]] : []),
    ...(cover ? [] : [["off", "off", "no score: the codes from the words alone (guided by 1.01 unless cfg is set)"] as [string, string, string]]),
  ];
  return (
    <div class="create">
      <Labelled label="style" hint="required: genre, mood, tempo feel, the voice (male / female, its character), instruments, the production; say what should not be there (no guitar)">
        <TagText id="yue-prompt" value={f.prompt} placeholder="Indie folk, warm male vocal, acoustic guitar, soft drums, melancholic, heartfelt"
                 onInput={(v) => set("prompt", v)} onSubmit={go} />
      </Labelled>
      {canCover(info)
        ? <Labelled label="a recording to cover" hint="optional: its score is transcribed (SheetSage2) and sung anew in the style above - WAV, MP3, FLAC, Ogg or M4A; the recording itself is never played back into the song">
            <RefAudio audio={f.source} name={f.sourceName} repaint={() => page.render()}
                      onPick={(a, n) => { page.form.source = a; page.form.sourceName = n; page.render(); }} />
          </Labelled>
        : null}
      {instrumental
        ? <div class="hint">An instrumental cover is played, not sung: no lyrics are needed, the style is the arrangement (genre, tempo, the instruments that carry the tune, "no vocals").</div>
        : <Labelled label="lyrics" hint={cover ? "the words it sings: the recording's own, or new ones with lines and syllables close to the original's - tag them like the recording's sections" : "English or Mandarin (in characters, phrases separated by spaces)"}>
            <TagText id="yue-lyrics" cls="lyrics" value={f.lyrics} tags={LYRIC_TAGS}
                     placeholder={"[Intro]\n\n[Verse]\nI walked along the river when the city lights were low\nEvery window held a story that I used to know\n\n[Chorus]\nCarry me home, carry me home"}
                     help="Section tags on lines of their own, a blank line between sections; one sung line a line; repeat a chorus in full where it comes back. Start with an empty [Intro]."
                     onInput={(v) => set("lyrics", v)} onSubmit={go} />
          </Labelled>}
      <div class="row">
        <label>length <span class="hint">at most; the model ends the song when the lyrics are sung</span>
          <ChipSelect items={LENGTHS.filter(([, s]) => s <= d.max_seconds).map(([n, s]): [string, string] => [String(s), n])} value={String(f.seconds)}
                      onChange={(v) => set("seconds", Number(v))} />
        </label>
        <NumberField label="seconds" value={f.seconds} min={1} max={d.max_seconds} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      {cover
        ? <div class="row">
            <Check label="instrumental" checked={f.instrumental} title="a cover played, not sung: the recording's lead stays where an instrument plays it, the voice is all rests; guided by 1.3 unless cfg is set"
                   onChange={(v) => set("instrumental", v)} />
            <Check label="score only" checked={f.scoreOnly} title="only the recording's score (SheetSage2's transcription) comes back, no song is made: read it, edit it, then use it as the score to sing over"
                   onChange={(v) => set("scoreOnly", v)} />
          </div>
        : null}
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d.steps} steps · guidance ${f.cfg ?? d.cfg}${f.cot ? ` · score ${f.cot}` : ""})`}>
        {hasOption(info, "cot")
          ? <div class="row">
              <label>score <span class="hint">what the model writes before the music</span>
                <ChipSelect items={cots} value={f.cot} onChange={(v) => set("cot", v as Cot)} />
              </label>
            </div>
          : null}
        <div class="row">
          <NumberField label="steps (flow)" value={f.steps} min={1} max={d.max_steps ?? 100} placeholder={String(d.steps)} nullable={true}
                       title="the flow's midpoint steps (empty: the model's own, 32)" onChange={(v) => set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} min={0} max={d.max_cfg ?? 20} step={0.1} placeholder={String(d.cfg)} nullable={true}
                       title="the codes' guidance against the instruction alone (1: none; 1.2 reads the style closer; empty: the model's own - 1.01 for cot off, 1.3 for an instrumental cover)"
                       onChange={(v) => set("cfg", v)} />
          {hasOption(info, "score-tokens")
            ? <NumberField label="score tokens" value={f.scoreTokens} min={SCORE_TOKENS[0]} max={SCORE_TOKENS[1]} placeholder="4096" nullable={true}
                           title="the most tokens the score may take (32 to 12288; empty: 4096 up to six minutes, more in proportion past it)" onChange={(v) => set("scoreTokens", v)} />
            : null}
          {cover && !instrumental && hasOption(info, "sing-lead")
            ? <SelectField label="instrumental recording" value={f.singLead} title="a cover of an instrumental recording: its lead line moved to the voice YuE2 sings (default); or the score as transcribed"
                           options={[["", "move the lead to the voice"], ["0", "keep the score as transcribed"]]} onChange={(v) => set("singLead", v as "" | "0")} />
            : null}
        </div>
        {!cover && hasOption(info, "abc") && f.cot !== "off"
          ? <Labelled label="a score to sing over" hint="ABC: a song's own score (below its player, 'sing this score again'), or one edited - chords reharmonized; with the same seed and style, new lyrics keep the melody">
              <TagText id="yue-abc" cls="lyrics" value={f.abc} placeholder={"X:1\nL:1/8\nQ:1/4=96\nM:4/4\nK:C\n% verse ..."} onInput={(v) => set("abc", v)} onSubmit={go} />
            </Labelled>
          : null}
        <div class="hint">{`The model writes a score first, then the semantic codes (25 a second), then the flow makes the 48 kHz sound in ${f.steps ?? d.steps} steps. Non-commercial (CC BY-NC 4.0).`}</div>
      </Section>
      <GoRow label={f.scoreOnly && cover ? "Transcribe the score" : cover ? "Make the cover" : "Generate"} busyLabel="Generating…" icon="&#xf0d0;" disabled={!ready()} busy={page.busy}
             running={!!page.progress?.busy} onGo={go} onCancel={() => void page.cancel()} />
    </div>
  );
}

/** The score a song was sung over: to read, and to sing again with other words */
function Score() {
  const r = page.result;
  if (!r?.score) return null;
  return (
    <div>
      <div class="lab">the score it was sung over<span class="hint">same seed and style with new lyrics keeps the melody; edit the chords to reharmonize</span></div>
      <pre class="lyr">{r.score}</pre>
      <div class="row">
        <button type="button" class="tbtn" attrs={{ title: "put this score in the form's 'score to sing over', with its style, lyrics and seed" }} on={{ click: () => singAgain(r) }}>sing this score again…</button>
      </div>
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
    meta: (s: { steps?: number; cfg?: number }) => `${s.steps ? `${s.steps} steps` : ""}${s.cfg && s.cfg !== 1 ? ` · cfg ${+s.cfg.toFixed(2)}` : ""}`.replace(/^ · /, ""),
    textLabel: "lyrics",
  };
  return (
    <div id="app">
      <Top icon="&#xf001;" title={info ? info.model : "yue2"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "song", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Create" hint="YuE2-3B · songs with vocals, up to 10 minutes, 48 kHz stereo · non-commercial">
        <Create />
      </Panel>
      <ProgressBar progress={page.progress} busy={!!running} status={page.status} failed={!!page.error} phases={PHASES} />
      {page.result
        ? <Panel page={page} id="result" icon="&#xf001;" title="Result" hint={page.result.prompt.slice(0, 80)}>
            <SoundCard s={page.result} big={true} act={act} />
            <Score />
          </Panel>
        : null}
      <Panel page={page} id="songs" icon="&#xf1da;" title="Songs" hint="made by this model, newest first">
        <History items={page.history} loaded={page.historyLoaded} act={act} />
      </Panel>
    </div>
  );
}
