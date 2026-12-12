/** Choosing a voice: the model's built-in presets (VoicePresets), the saved voices (SavedVoices), and a reference
 *  recording to clone from - a file picked or the microphone (RefAudio). Controlled and model-agnostic. */
import { jsx } from "./jsx.js";
import { pretty } from "./fmt.js";
import { MicRecorder } from "./wav.js";
import type { SavedVoice } from "./types.js";

/** The built-in voices as chips; `hints`: a word on each (its tooltip) */
export function VoicePresets(props: { voices: string[]; value: string; hints?: Record<string, string>; onChange: (v: string) => void }) {
  return (
    <span class="chips">
      {props.voices.map((v) => (
        <button type="button" class={{ chip: true, on: props.value === v }} attrs={{ title: props.hints?.[v] ?? "" }}
                on={{ click: () => props.onChange(v) }}>{pretty(v)}</button>
      ))}
    </span>
  );
}

/** The saved voices as chips (click: use it, again: clear), each with a delete; the chosen one's sample plays below.
 *  `usable`: whether this model can speak that voice (a chip that cannot is shown dimmed). */
export function SavedVoices(props: { voices: SavedVoice[]; value: string; usable?: (v: SavedVoice) => boolean; onChange: (v: string) => void;
                                     onDelete: (name: string) => void }) {
  if (!props.voices.length) return null;
  return (
    <div>
      <span class="chips">
        {props.voices.map((v) => {
          const ok = props.usable ? props.usable(v) : true;
          return (
            <span class="vchip">
              {ok
                ? <button type="button" class={{ chip: true, on: props.value === v.name }} attrs={{ title: v.description ?? v.text ?? "" }}
                          on={{ click: () => props.onChange(props.value === v.name ? "" : v.name) }}>{v.name}{v.kind === "design" ? " ✦" : ""}</button>
                : <span class="chip off" attrs={{ title: "this model cannot speak this voice" }}>{v.name}</span>}
              <button type="button" class="tbtn x" attrs={{ title: `delete ${v.name}` }} on={{ click: () => props.onDelete(v.name) }}>×</button>
            </span>
          );
        })}
      </span>
      {props.voices.some((v) => v.name === props.value)
        ? <div class="row"><audio attrs={{ src: `internal_api/voices/${props.value}.wav`, controls: true, preload: "none" }} /></div>
        : null}
    </div>
  );
}

/** The microphone's recorder (one on the page) */
const mic = new MicRecorder();
let micError = "";
let micTimer: ReturnType<typeof setInterval> | null = null;

/** A recording to clone from: a file picked or the microphone. `audio` is a data: URL ("" none), `name` its label. */
export function RefAudio(props: { audio: string; name: string; onPick: (audio: string, name: string) => void; onSaveVoice?: () => void; repaint: () => void }) {
  const pickFile = (file: File | null) => {
    if (!file) return props.onPick("", "");
    const r = new FileReader();
    r.onload = () => props.onPick(String(r.result ?? ""), file.name);
    r.readAsDataURL(file);
  };
  const record = async () => {
    micError = "";
    try {
      if (mic.recording) {
        if (micTimer) clearInterval(micTimer);
        micTimer = null;
        const r = await mic.stop();
        props.onPick(r.url, `recording (${r.seconds.toFixed(1)} s)`);
      } else {
        await mic.start();
        micTimer = setInterval(props.repaint, 500);
      }
    } catch (e) {
      micError = `the microphone: ${e instanceof Error ? e.message : String(e)}`;
    }
    props.repaint();
  };
  return (
    <div>
      <div class="row">
        <input attrs={{ type: "file", accept: "audio/*,.wav,.mp3,.flac,.ogg,.m4a" }}
               on={{ change: (e: Event) => pickFile((e.target as HTMLInputElement).files?.[0] ?? null) }} />
        <button type="button" class={{ tbtn: true, rec: mic.recording }} attrs={{ title: "record from the microphone (a WAV is made in the page)" }} on={{ click: () => void record() }}>
          <span class="i" props={{ innerHTML: mic.recording ? "&#xf04d;" : "&#xf130;" }} />{mic.recording ? `stop (${mic.seconds().toFixed(0)} s)` : "record"}
        </button>
        {props.audio ? <audio attrs={{ src: props.audio, controls: true, preload: "auto" }} /> : null}
        {props.audio ? <span class="hint">{props.name}</span> : null}
        {props.audio && props.onSaveVoice ? <button type="button" class="tbtn" on={{ click: props.onSaveVoice }}>save as voice…</button> : null}
      </div>
      {micError ? <div class="err">{micError}</div> : null}
    </div>
  );
}
