/** ACE-Step 1.5's page: a song from a caption and lyrics (the turbo checkpoint), or the tasks that start from a recording - a cover,
 *  a repaint of a span, new words over it (edit) and, on the base checkpoint, a track made in the recording's context (lego).
 *  Each checkpoint shows what it has: the turbo no guidance (distilled in) but the planner; the base the guidance and the lego
 *  track but no planner. Tempo, key, time signature and language are the engine's own options. */
import { jsx } from "../jsx.js";
import { mss } from "../../../kit/fmt.js";
import { ChipSelect, GoRow, NumberField, OptionFields, SelectField, SeedField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { Spinner } from "../../../kit/Spinner.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Labelled, TagText } from "../../../kit/TagText.js";
import { RefAudio } from "../../../kit/Voices.js";
import { BPM_RANGE, HANDLED, LANGUAGES, LENGTHS, LYRIC_TAGS, REPAINT_MODES, TIME_SIGNATURES, TRACKS, hasOption, isBase, needsRecording, optionsFor, taskOf, tasksOf } from "../request.js";
import type { Task } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

/** The phases the engine reports, in order: the planner LM (plan, then the song's codes), the recording's encode, the prompt, the flow, the VAE */
const PHASES: PhaseSpec[] = [
  { id: "plan", say: (at, of) => `planning: the metas and caption, token ${at}/${of}`, note: "the 5 Hz planner LM" },
  { id: "codes", say: (at, of) => `planning: the song's audio codes, ${at}/${of}`, note: "the 5 Hz planner LM" },
  { id: "encode", say: (at, of) => `reading the recording: window ${at}/${of}` },
  { id: "prompt", say: () => "reading the prompt" },
  { id: "flow", say: (at, of) => `rendering the sound: step ${at}/${of}` },
  { id: "decode", say: (at, of) => `decoding window ${at}/${of}` },
];

const TASKS: Record<Task, [string, string]> = {
  text2music: ["song", "a song from the caption and lyrics"],
  cover: ["cover", "the recording performed anew: its new sound in the caption, its words in the lyrics"],
  repaint: ["repaint", "a span of the recording made again, the rest kept (an end past the recording extends it)"],
  edit: ["edit", "new words sung over the same recording"],
  lego: ["track", "a track (the vocals) made in the recording's context, to mix back over it"],
};

const set = page.set.bind(page);
const opt = (n: string): string => page.form.options[n] ?? "";
const setOpt = (n: string, v: string): void => { page.form.options[n] = v; page.saveForm(); page.render(); };
const num = (n: string): number | null => (opt(n).trim() === "" || !Number.isFinite(Number(opt(n))) ? null : Number(opt(n)));

function OptNumber(props: { name: string; label: string; min?: number; max?: number; step?: number; placeholder: string; title: string }) {
  return <NumberField label={props.label} value={num(props.name)} min={props.min} max={props.max} step={props.step} placeholder={props.placeholder} nullable={true}
                      title={props.title} onChange={(v) => setOpt(props.name, v === null ? "" : String(v))} />;
}

function Create() {
  const info = page.info;
  const d = info?.defaults;
  if (!info || !d) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const task = taskOf(info, f);
  const tasks = tasksOf(info);
  const base = isBase(info);
  const reads = new Set(optionsFor(task, base));
  const has = (n: string) => reads.has(n) && hasOption(info, n);
  const rest = (info.options ?? []).filter((o) => !HANDLED.includes(o.name));
  const recording = needsRecording(task);
  return (
    <div class="create">
      {tasks.length > 1
        ? <div class="row">
            <label>make <span class="hint">{TASKS[task][1]}</span>
              <ChipSelect items={tasks.map((t): [string, string, string] => [t, TASKS[t][0], TASKS[t][1]])} value={task} onChange={(v) => set("task", v as Task)} />
            </label>
          </div>
        : null}
      {recording
        ? <Labelled label="the recording" hint="WAV, MP3, FLAC, Ogg or M4A, up to 10 minutes - a file or the microphone; the song is as long as the recording">
            <RefAudio audio={f.source} name={f.sourceName} repaint={() => page.render()}
                      onPick={(a, n) => { page.form.source = a; page.form.sourceName = n; page.render(); }} />
          </Labelled>
        : null}
      <Labelled label="caption" hint={recording ? "optional: empty keeps the recording's own sound" : "required: comma-separated tags - genre, mood, instruments, the voice, the production"}>
        <TagText id="ace-prompt" value={f.prompt} placeholder="upbeat indie pop, bright electric guitars, punchy drums, warm bass, female lead vocal, summery"
                 onInput={(v) => set("prompt", v)} onSubmit={go} />
      </Labelled>
      <Labelled label={task === "edit" ? "new lyrics" : "lyrics"} hint={task === "lego" ? "the words the track sings" : "empty: an instrumental"}>
        <TagText id="ace-lyrics" cls="lyrics" value={f.lyrics} tags={LYRIC_TAGS}
                 placeholder={"[Verse]\nMorning light filtering through the pine\n[Chorus]\nSoftly the world begins to breathe"}
                 help="Structure tags on lines of their own, a phrase to a line. The words are sung in the time the song has: give a long song enough words, a short one few."
                 onInput={(v) => set("lyrics", v)} onSubmit={go} />
      </Labelled>
      {task === "edit"
        ? <Labelled label="the words it sings now" hint="required: the recording's own lyrics, which the new ones replace">
            <TagText id="ace-srclyrics" cls="lyrics" value={opt("source-lyrics")} tags={LYRIC_TAGS} placeholder={"[Verse]\nthe words as the recording sings them"}
                     onInput={(v) => setOpt("source-lyrics", v)} onSubmit={go} />
          </Labelled>
        : null}
      {!recording
        ? <div class="row">
            <label>length <span class="hint">1 to {mss(d.max_seconds)}</span>
              <ChipSelect items={LENGTHS.filter(([, s]) => s <= d.max_seconds).map(([n, s]): [string, string] => [String(s), n])} value={String(f.seconds)}
                          onChange={(v) => set("seconds", Number(v))} />
            </label>
            <NumberField label="seconds" value={f.seconds} min={1} max={d.max_seconds} step={1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
          </div>
        : null}
      <div class="row">
        {has("bpm") ? <OptNumber name="bpm" label="tempo (bpm)" min={BPM_RANGE[0]} max={BPM_RANGE[1]} placeholder="the model's own" title="beats a minute (empty: the planner picks one, or none is said)" /> : null}
        {has("key")
          ? <label attrs={{ title: "key and scale: C major, A minor, F# major (empty: not said)" }}>key
              <input attrs={{ type: "text", placeholder: "C major" }} props={{ value: opt("key") }} on={{ change: (e: Event) => setOpt("key", (e.target as HTMLInputElement).value) }} />
            </label>
          : null}
        {has("time-signature")
          ? <SelectField label="time signature" value={opt("time-signature")} title="beats a bar (empty: not said)"
                         options={[["", "—"], ...TIME_SIGNATURES.map((t): [string, string] => [t, `${t} beats`])]} onChange={(v) => setOpt("time-signature", v)} />
          : null}
        {has("language")
          ? <SelectField label="lyrics language" value={opt("language")} title="the lyrics' language (empty: none said)"
                         options={[["", "unknown"], ...LANGUAGES.map((l): [string, string] => [l, l])]} onChange={(v) => setOpt("language", v)} />
          : null}
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      {task === "cover"
        ? <div class="row">
            <OptNumber name="cover-strength" label="follow the recording" min={0} max={1} step={0.05} placeholder="0.5" title="the share of the steps that follow the recording's context (0 to 1; the rest on the plain one)" />
            <OptNumber name="cover-noise" label="start from the recording" min={0} max={1} step={0.05} placeholder="0" title="the flow starts that close to the recording (0: from noise)" />
          </div>
        : null}
      {task === "repaint"
        ? <div class="row">
            <OptNumber name="repaint-start" label="from (s)" step={0.5} placeholder="0" title="the span's start, seconds into the recording (before 0: silence put before it)" />
            <OptNumber name="repaint-end" label="to (s)" min={-1} step={0.5} placeholder="the end" title="the span's end, seconds (empty or -1: the recording's end; past it: the song extended to it)" />
            <SelectField label="keep the rest" value={opt("repaint-mode")} title="how the recording is kept around the span"
                         options={[["", "balanced"], ...REPAINT_MODES.filter((m) => m !== "balanced").map((m): [string, string] => [m, m])]} onChange={(v) => setOpt("repaint-mode", v)} />
            <OptNumber name="repaint-strength" label="strength" min={0} max={1} step={0.05} placeholder="0.5" title="balanced mode: 0 keeps the most of the recording, 1 the least" />
            <OptNumber name="cover-strength" label="follow the recording" min={0} max={1} step={0.05} placeholder="0.5" title="the share of the steps on the recording's context" />
          </div>
        : null}
      {task === "lego" && has("track")
        ? <div class="row">
            <label>track <span class="hint">the checkpoint was checked on vocals</span>
              <ChipSelect items={TRACKS.map((t): [string, string] => [t, t])} value={opt("track") || "vocals"} onChange={(v) => setOpt("track", v === "vocals" ? "" : v)} />
            </label>
          </div>
        : null}
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d.steps} steps${base ? ` · guidance ${f.cfg ?? d.cfg}` : ""})`}>
        <div class="row">
          <NumberField label="steps" value={f.steps} min={1} max={base ? d.max_steps ?? 100 : 20} placeholder={String(d.steps)} nullable={true}
                       title={base ? "the flow's steps (empty: the model's own)" : "the flow's steps: the turbo is distilled for 8, up to 20 (empty: the model's own)"} onChange={(v) => set("steps", v)} />
          {base
            ? <NumberField label="guidance (cfg)" value={f.cfg} min={1} max={d.max_cfg ?? 20} step={0.1} placeholder={String(d.cfg)} nullable={true}
                           title="the base checkpoint's guidance (1: none; empty: the model's own)" onChange={(v) => set("cfg", v)} />
            : null}
        </div>
        {task === "edit"
          ? <div class="row">
              <OptNumber name="edit-n-min" label="edit from" min={0} max={0.9} step={0.05} placeholder="0" title="where in the schedule the edit starts (0 to 0.9; later: a lighter touch)" />
              <OptNumber name="edit-n-max" label="edit to" min={0} max={1} step={0.05} placeholder="1" title="where it ends (past it the new words alone finish the flow)" />
              <OptNumber name="edit-n-avg" label="draws averaged" min={1} max={4} step={1} placeholder="1" title="draws averaged each step (1 to 4)" />
            </div>
          : null}
        {has("planner")
          ? <div class="row">
              <SelectField label="planner" value={opt("planner")} title="the 5 Hz planner LM writes the metas, the caption and the audio codes first (default on): faster without, less structured"
                           options={[["", "on (default)"], ["0", "off: faster, less structured"]]} onChange={(v) => setOpt("planner", v)} />
            </div>
          : null}
        {rest.length ? <OptionFields options={rest} values={f.options} onChange={setOpt} /> : null}
        <div class="hint">{base
          ? "The base checkpoint: not distilled, so more steps and real guidance (cfg); it makes a track over a recording."
          : "The turbo checkpoint: distilled for 8 steps. A song from words alone is planned first by the 5 Hz LM, which fills in the tempo, key and caption you leave empty."}</div>
      </Section>
      <GoRow label={recording ? `Make the ${TASKS[task][0]}` : "Generate"} busyLabel="Generating…" icon="&#xf0d0;" disabled={!ready()} busy={page.busy} running={!!page.progress?.busy}
             onGo={go} onCancel={() => void page.cancel()} />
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
    meta: (s: { steps?: number; cfg?: number }) => `${s.steps ? `${s.steps} steps` : ""}${s.cfg && s.cfg > 1 ? ` · cfg ${+s.cfg.toFixed(2)}` : ""}`.replace(/^ · /, ""),
    textLabel: "lyrics",
  };
  return (
    <div id="app">
      <Top icon="&#xf001;" title={info ? info.model : "acestep"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "song", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Create" hint={isBase(info) ? "ACE-Step 1.5 base · a track in a recording's context, 48 kHz stereo" : "ACE-Step 1.5 · songs in 50 languages, 48 kHz stereo"}>
        <Create />
      </Panel>
      <ProgressBar progress={page.progress} busy={!!running} status={page.status} failed={!!page.error} phases={PHASES} />
      {page.result
        ? <Panel page={page} id="result" icon="&#xf001;" title="Result" hint={page.result.prompt.slice(0, 80)}>
            <SoundCard s={page.result} big={true} act={act} />
          </Panel>
        : null}
      <Panel page={page} id="songs" icon="&#xf1da;" title="Songs" hint="made by this model, newest first">
        <History items={page.history} loaded={page.historyLoaded} act={act} />
      </Panel>
    </div>
  );
}
