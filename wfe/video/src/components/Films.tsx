/** Joined films - the deliverables. Click loads one in the player without playing it. */
import { jsx } from "../jsx.js";
import { render, state } from "../state.js";
import { fmtMS } from "../util.js";
import { Spinner } from "./Spinner.js";
import { Panel } from "./Panel.js";

export function Films() {
  const films = state.films;
  return (
    <Panel
      id="films"
      icon="&#xf008;"
      title="Films"
      hint={`${films.length} joined · click to load at full resolution`}
    >
      <div style={{ display: !state.slowLoaded ? "" : "none" }}><Spinner label="Loading the films…" /></div>
      <div class="box" style={{ display: state.slowLoaded ? "" : "none" }}>
        <table class="grid">
          <thead>
            <tr><th>film</th><th class="num">length</th><th class="num">MB</th><th /></tr>
          </thead>
          <tbody>
            {state.joins.filter((j) => j.state === "running" || (j.state === "failed" && !films.some((f) => f.file === j.file))).map((j) => (
              <tr>
                <td class="lab">{j.file}</td>
                <td class="hint" attrs={{ colspan: 3, title: j.message }}>
                  {j.state === "running" ? `joining ${j.clips} clips of ${j.project}…` : `join failed: ${j.message}`}
                </td>
              </tr>
            ))}
            {films.length === 0 && !state.joins.some((j) => j.state === "running")
              ? <tr><td attrs={{ colspan: 4 }} class="hint">no joined films yet</td></tr>
              : films.map((f) => (
                <tr
                  class={{ click: true, sel: state.video?.file === f.file }}
                  on={{ click: () => { state.video = { file: f.file, poster: null, playing: false }; render(); } }}
                >
                  <td class="lab">{f.file}</td>
                  <td class="num">{f.seconds ? fmtMS(f.seconds) : ""}</td>
                  <td class="num">{f.mb}</td>
                  <td>
                    <a
                      attrs={{ href: `internal_api/out/${encodeURIComponent(f.file)}`, download: true, title: "download" }}
                      on={{ click: (e: Event) => e.stopPropagation() }}
                    >
                      <span class="i dim" props={{ innerHTML: "&#xf019;" }} />
                    </a>
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
