/** The answers the server has kept since it started (this model's only), newest first: click one to show it. */
import { jsx } from "../jsx.js";
import { show } from "../actions.js";
import { state } from "../state.js";
import { fmtT } from "../util.js";
import { Spinner } from "./Spinner.js";

export function History() {
  if (!state.historyLoaded) return <Spinner label="Loading the answers…" />;
  if (!state.history.length) return <div class="hint">Nothing asked yet.</div>;
  return (
    <div class="hist">
      {state.history.map((r) => (
        <div class="hitem" on={{ click: () => show(r) }}>
          <span class="t">{`${r.prompt ?? ""} - ${r.text.replace(/\s+/g, " ").slice(0, 140)}`}</span>
          <span class="m">{`${r.tokens} tok · ${fmtT(r.seconds)}${r.created ? ` · ${new Date(r.created * 1000).toLocaleTimeString()}` : ""}`}</span>
        </div>
      ))}
    </div>
  );
}
