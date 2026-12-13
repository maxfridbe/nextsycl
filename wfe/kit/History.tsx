/** What THIS model made, newest first: each with its player, its settings, a download and "use again". The server lists
 *  only its own model's sound, so the list needs no filter. `SoundCard` is also the last result, big. */
import { jsx } from "./jsx.js";
import { baseName, fmtT, mss } from "./fmt.js";
import { Spinner } from "./Spinner.js";
import { More } from "./More.js";
import type { Song } from "./types.js";

export interface HistoryActions {
  /** "use again": put this one's text, settings and seed back in the form */
  reuse: (s: Song) => void;
  /** keep this one as a saved voice (speech models that clone); omit for none */
  saveVoice?: (s: Song) => void;
  /** which entries have their text open, by url (the page's `shown`) and the toggle */
  shown: Record<string, boolean>;
  toggle: (url: string) => void;
  /** more words for the meta line, from the model's own settings (the voice, the language ...) */
  meta?: (s: Song) => string;
  /** what the text is called ("lyrics", "text") */
  textLabel?: string;
}

function defaultMeta(s: Song): string {
  const rt = s.took ? ` · made in ${fmtT(s.took)} (${(s.seconds / s.took).toFixed(2)}×)` : "";
  return `${mss(s.seconds)} · seed ${s.seed}${rt}${s.wh != null ? ` · ${s.wh.toFixed(2)} Wh` : ""}`;
}

export function SoundCard(props: { s: Song; big: boolean; act: HistoryActions }) {
  const { s, act } = props;
  const shown = props.big || !!act.shown[s.url];
  return (
    <div class={{ song: true, big: props.big }}>
      <div class="desc" attrs={{ title: s.prompt }}>{s.prompt}</div>
      {s.instructions ? <div class="hint" attrs={{ title: s.instructions }}>{s.instructions}</div> : null}
      <audio attrs={{ src: s.url, controls: true, preload: props.big ? "auto" : "none" }} />
      <div class="meta">
        <span>{`${act.meta ? `${act.meta(s)} · ` : ""}${defaultMeta(s)}`}</span>
        <span class="acts">
          {s.lyrics && !props.big
            ? <button type="button" class="tbtn" on={{ click: () => act.toggle(s.url) }}>{shown ? `hide ${act.textLabel ?? "lyrics"}` : act.textLabel ?? "lyrics"}</button>
            : null}
          <button type="button" class="tbtn" attrs={{ title: "put this one's text, settings and seed back in the form" }} on={{ click: () => act.reuse(s) }}>use again</button>
          {act.saveVoice
            ? <button type="button" class="tbtn" attrs={{ title: "keep this voice by name: any model that clones speaks it" }} on={{ click: () => act.saveVoice?.(s) }}>save voice…</button>
            : null}
          <a class="tbtn" attrs={{ href: s.url, download: baseName(s.url, "sound.wav") }}>save</a>
        </span>
      </div>
      {s.lyrics && shown ? <pre class="lyr">{s.lyrics}</pre> : null}
    </div>
  );
}

export function History(props: { items: Song[]; loaded: boolean; act: HistoryActions; empty?: string }) {
  if (!props.loaded) return <Spinner label="Loading what was made…" />;
  if (!props.items.length) return <div class="hint">{props.empty ?? "Nothing made yet. Ctrl+Enter in a text box generates."}</div>;
  return <More items={props.items} name="history" each={(s: Song) => <SoundCard s={s} big={false} act={props.act} />} />;
}
