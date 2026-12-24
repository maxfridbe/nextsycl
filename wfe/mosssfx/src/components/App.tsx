/** MOSS-SoundEffect's page: a sound effect from a description - the description (examples a click away), the length (to a
 *  tenth of a second, up to 30 s), the seed, and under Advanced the flow's steps and guidance and the engine's own options (a
 *  negative prompt, the schedule's shift, the duration suffix, the decode margin). No lyrics, voices, language or recording:
 *  the model has none of them. */
import { jsx } from "../jsx.js";
import { ChipSelect, GoRow, NumberField, OptionFields, SeedField } from "../../../kit/Fields.js";
import { History, SoundCard } from "../../../kit/History.js";
import { Panel, Section } from "../../../kit/Panel.js";
import { Spinner } from "../../../kit/Spinner.js";
import { ErrorBox, ProgressBar, Stats, Top, usualCards } from "../../../kit/Status.js";
import type { PhaseSpec } from "../../../kit/Status.js";
import { Labelled, TagText } from "../../../kit/TagText.js";
import { EXAMPLES, LENGTHS } from "../request.js";
import { go, page, ready, reuse } from "../state.js";

const PHASES: PhaseSpec[] = [
  { id: "prompt", say: () => "reading the description" },
  { id: "flow", say: (at, of) => `shaping the sound: step ${at}/${of}`, note: "the DiT over a 30 s latent, guided against an empty prompt" },
  { id: "decode", say: () => "decoding to 48 kHz" },
];

const set = page.set.bind(page);

function Create() {
  const info = page.info;
  const d = info?.defaults;
  if (!info || !d) return <Spinner label="Connecting to the model…" />;
  const f = page.form;
  const opts = info.options ?? [];
  return (
    <div class="create">
      <Labelled label="description" hint="required: what makes the sound, where, how it moves (English or Chinese)">
        <TagText id="msfx-prompt" value={f.prompt} placeholder="Heavy rain on a tin roof, distant thunder rolling."
                 onInput={(v) => set("prompt", v)} onSubmit={go} />
      </Labelled>
      <label>examples
        <ChipSelect items={EXAMPLES.map((e): [string, string] => [e, e.split(/[,.:]/)[0] ?? e])} value={f.prompt} onChange={(v) => set("prompt", v)} />
      </label>
      <div class="row">
        <label>length
          <ChipSelect items={LENGTHS.filter(([, s]) => s <= d.max_seconds).map(([n, s]): [string, string] => [String(s), n])} value={String(f.seconds)}
                      onChange={(v) => set("seconds", Number(v))} />
        </label>
        <NumberField label="seconds" value={f.seconds} min={0.1} max={d.max_seconds} step={0.1} onChange={(v) => { if (v !== null) set("seconds", v); }} />
        <SeedField value={f.seed} onChange={(v) => set("seed", v)} />
      </div>
      <Section page={page} id="advanced" title={`Advanced (${f.steps ?? d.steps} steps · guidance ${f.cfg ?? d.cfg})`}>
        <div class="row">
          <NumberField label="steps" value={f.steps} min={1} max={d.max_steps ?? 100} placeholder={String(d.steps)} nullable={true}
                       title="the flow-match solver's steps (the model's 100; fewer: faster, coarser; empty: the model's own)" onChange={(v) => set("steps", v)} />
          <NumberField label="guidance (cfg)" value={f.cfg} min={1} max={d.max_cfg ?? 20} step={0.1} placeholder={String(d.cfg)} nullable={true}
                       title="classifier-free guidance against the negative prompt (1: none, half the work; empty: the model's own 4)" onChange={(v) => set("cfg", v)} />
        </div>
        {opts.length ? <OptionFields options={opts} values={f.options} onChange={(n, v) => { page.form.options[n] = v; page.saveForm(); page.render(); }} /> : null}
        <div class="hint">The model always shapes a 30 s latent and keeps the length asked; the prompt carries the length as it did in training.</div>
      </Section>
      <GoRow label="Generate" busyLabel="Generating…" icon="&#xf0d0;" disabled={!ready()} busy={page.busy} running={!!page.progress?.busy}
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
    meta: (s: { steps?: number; cfg?: number }) => `${s.steps ? `${s.steps} steps` : ""}${s.cfg ? ` · cfg ${+s.cfg.toFixed(2)}` : ""}`.replace(/^ · /, ""),
    textLabel: "description",
  };
  return (
    <div id="app">
      <Top icon="&#xf0a1;" title={info ? info.model : "moss-soundeffect-v2"} gpu={page.gpu} busy={!!page.progress?.busy} />
      <ErrorBox error={page.error} busy={page.busy} />
      <Stats cards={usualCards(info, page.progress, page.history, "sound", true)} />
      <Panel page={page} id="create" icon="&#xf040;" title="Create" hint="MOSS-SoundEffect v2.0 · sound effects, up to 30 s, 48 kHz">
        <Create />
      </Panel>
      <ProgressBar progress={page.progress} busy={!!running} status={page.status} failed={!!page.error} phases={PHASES} />
      {page.result
        ? <Panel page={page} id="result" icon="&#xf0a1;" title="Result" hint={page.result.prompt.slice(0, 80)}>
            <SoundCard s={page.result} big={true} act={act} />
          </Panel>
        : null}
      <Panel page={page} id="sounds" icon="&#xf1da;" title="Sounds" hint="made by this model, newest first">
        <History items={page.history} loaded={page.historyLoaded} act={act} />
      </Panel>
    </div>
  );
}
