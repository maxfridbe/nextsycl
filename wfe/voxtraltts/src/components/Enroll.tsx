/** A saved voice's enrolment for this model, through the front door: its job's progress, a tick when done, or the button that
 *  starts one; nothing when the page is not opened through the door. */
import { jsx } from "../jsx.js";
import { jobOf, modelOf, open, saying } from "../enroll.js";
import { enrolls, enrollVoice } from "../state.js";

export function enrollJob(name: string, arch: string | undefined) {
  const m = modelOf(enrolls.state, arch);
  if (!m) return null;
  const who = m.title?.split(" ")[0] ?? m.id;
  const j = jobOf(enrolls.state, name);
  if (j && open(j)) return <span class="hint" attrs={{ title: j.waiting_for ?? "" }}>{`enrolling for ${who}: ${saying(j)}`}</span>;
  const failed = j?.state === "failed";
  return (
    <button type="button" class="tbtn" attrs={{ title: failed ? `the last try failed: ${j?.error?.message ?? ""}` : `fit ${name} for ${m.id} (experimental; a minute or two on a GPU)` }}
            on={{ click: () => void enrollVoice(name) }}>{failed ? `enroll for ${who} (failed - again)` : `enroll for ${who}`}</button>
  );
}
