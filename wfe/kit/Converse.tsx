/** The parts of a live conversation page every full-duplex model has (lifted from wfe/audio's Converse panel): the start /
 *  stop bar with the microphone's level and what is happening, and the running transcript. The settings (voice, language,
 *  card, options) are the model's own page's. */
import { jsx } from "./jsx.js";
import type { Conversation } from "./converse.js";

/** Start / stop, what is happening (listening, you are speaking, thinking, speaking), the microphone's level, the latency */
export function StartBar(props: { conv: Conversation; lockstep: boolean; onStart: () => void; idle?: string }) {
  const { conv, lockstep } = props;
  const talk = conv.talk;
  const level = Math.round(talk.level * 100);
  return (
    <div class="row">
      {talk.on || talk.connecting
        ? <button type="button" class="go stop" on={{ click: () => conv.stop() }}>{talk.connecting ? "connecting…" : "Stop"}</button>
        : <button type="button" class="go" on={{ click: props.onStart }}>Start talking</button>}
      <span class="hint">{talk.on ? talk.phase : props.idle ?? (lockstep
        ? "full duplex: it listens while it speaks, a frame every 133 ms - wired headphones keep it from hearing itself"
        : "the microphone streams to the model; it answers when you have finished, and stops when you cut in")}</span>
      {talk.on
        ? <span class="meter" attrs={{ title: "your microphone" }}><span class="bar" style={{ width: `${level}%` }} /></span>
        : null}
      {talk.latency != null && !lockstep ? <span class="hint">{`first audio ${talk.latency.toFixed(2)} s after you stopped`}</span> : null}
    </div>
  );
}

/** The running transcript: your turns (the model hears your speech itself and writes none of it down, so they show as
 *  heard), its answers as they are written. `show`: what to do with an answer's text before it is shown (strip sound tags) */
export function Transcript(props: { conv: Conversation; name: string; show?: (text: string) => string }) {
  const { conv } = props;
  const lines = conv.talk.lines;
  return (
    <div>
      <div class="row">
        <div class="lab">transcript</div>
        {lines.length ? <button type="button" class="tbtn" on={{ click: () => conv.clear() }}>clear</button> : null}
      </div>
      <div class="transcript">
        {lines.length === 0 ? <div class="hint">nothing said yet</div> : null}
        {lines.map((l) => (
          <div class={{ turn: true, [l.role]: true, live: l.status === "live", cut: l.status === "cut" }}>
            <span class="who">{l.role === "user" ? "you" : l.role === "assistant" ? props.name : l.role}</span>
            <span class="said">
              {l.role === "user" && !l.text ? (l.status === "live" ? "speaking…" : "(heard)") : (props.show && l.role === "assistant" ? props.show(l.text) : l.text) || (l.status === "live" ? "…" : "")}
              {l.status === "cut" ? <span class="hint"> (cut short)</span> : null}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
