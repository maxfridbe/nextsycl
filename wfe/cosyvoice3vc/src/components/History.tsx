/** What this model converted, newest first: each with its player, length, time and a download. */
import { jsx } from "../jsx.js";
import { state } from "../state.js";
import { fmtT } from "../util.js";
import { Spinner } from "./Spinner.js";
import { More } from "../../../kit/More.js";
import type { VNode } from "../../../vendor/snabbdom/vnode.js";

export function History() {
  if (!state.historyLoaded) return <Spinner label="Loading what was made…" />;
  if (!state.history.length) return <div class="hint">Nothing converted yet.</div>;
  return (
    <More items={state.history} name="history" each={(s): VNode => (
        <div class="song">
          <audio attrs={{ src: s.url, controls: true, preload: "none" }} />
          <div class="meta">
            <span>{`${fmtT(s.seconds)}${s.voice ? ` · voice ${s.voice}` : ""}${s.seed !== undefined ? ` · seed ${s.seed}` : ""}${s.took ? ` · took ${fmtT(s.took)}` : ""}`}</span>
            <span class="acts"><a class="tbtn" attrs={{ href: s.url, download: s.url.split("/").pop() ?? "converted.wav" }}>save</a></span>
          </div>
        </div>
    )} />
  );
}
