/** A before / after slider: the "before" covers the left of the divider, the "after" shows to its right. A clip pair plays
 *  together (both from the start). `checker` puts a checkerboard behind the after (a cutout with transparency). */
import { jsx } from "../jsx.js";
import { render } from "../state.js";

let pos = 50;

export interface CompareProps {
  id: string;
  kind: "image" | "video";
  before: string;
  after: string;
  /** the sides' aspect (both share it) */
  w: number;
  h: number;
  /** a class for the stage behind the after (checker, bg-white ...): a cutout with transparency */
  bg?: string;
  beforeLabel?: string;
  afterLabel?: string;
}

function media(p: CompareProps, side: "b" | "a", src: string, style: Record<string, string>) {
  return p.kind === "video"
    ? <video class={side === "b" ? "m before" : "m after"} style={style}
             attrs={{ id: `${p.id}-${side}`, src, muted: true, loop: true, playsinline: true, preload: "auto" }} />
    : <img class={side === "b" ? "m before" : "m after"} style={style} attrs={{ src, alt: side === "b" ? "before" : "after", draggable: "false" }} />;
}

/** Both clips from the start, or paused together */
function playBoth(p: CompareProps, play: boolean): void {
  for (const s of ["b", "a"]) {
    const v = document.getElementById(`${p.id}-${s}`) as HTMLVideoElement | null;
    if (!v) continue;
    if (play) {
      v.currentTime = 0;
      void v.play();
    } else {
      v.pause();
    }
  }
}

export function Compare(props: CompareProps) {
  const ratio = props.w > 0 && props.h > 0 ? `${props.w} / ${props.h}` : "4 / 3";
  return (
    <div class="cmp">
      <div class={{ stage2: true, [props.bg ?? "none"]: true }} style={{ aspectRatio: ratio }}>
        {media(props, "a", props.after, {})}
        {media(props, "b", props.before, { clipPath: `inset(0 ${100 - pos}% 0 0)` })}
        <div class="divider" style={{ left: `${pos}%` }} />
        <span class="tag l">{props.beforeLabel ?? "before"}</span>
        <span class="tag r">{props.afterLabel ?? "after"}</span>
      </div>
      <div class="slide">
        <input type="range" class="cmprange" attrs={{ min: 0, max: 100, step: 0.5, "aria-label": "before and after" }} props={{ value: pos }}
               on={{ input: (e: Event) => { pos = Number((e.target as HTMLInputElement).value); render(); } }} />
        {props.kind === "video"
          ? <span class="acts">
              <button type="button" class="tbtn" on={{ click: () => playBoth(props, true) }}>play both</button>
              <button type="button" class="tbtn" on={{ click: () => playBoth(props, false) }}>pause</button>
            </span>
          : null}
      </div>
    </div>
  );
}
