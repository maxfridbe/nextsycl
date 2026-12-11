/** Page shell: the title and the GPU pill, then the panels in the order they are used - the picture in, progress, the cutout
 *  (over a checkerboard, its mask, before / after, download), this model's own history. The background removers' page. */
import { jsx } from "../jsx.js";
import { state } from "../state.js";
import { Create } from "./Create.js";
import { GpuPill } from "./Gpu.js";
import { Panel } from "./Panel.js";
import { Progress } from "./Progress.js";
import { Gallery, Result, Zoom } from "./Results.js";
import { Spinner } from "./Spinner.js";

export function App() {
  const info = state.info;
  const title = info ? `${info.model}` : "nextsycl cutout";
  return (
    <div id="app">
      <div class="top">
        <h1><span class="i" props={{ innerHTML: "&#xf03e;" }} /> {title}</h1>
        <GpuPill />
      </div>
      {!info ? <Spinner label="Connecting to the model…" /> : info.loading ? <Spinner label="Loading the model…" /> : null}
      {state.error && !state.busy ? <pre class="err">{state.error}</pre> : null}
      <Panel id="create" icon="&#xf0c4;" title="Remove the background" hint="a picture in, the object out with its mask">
        <Create />
      </Panel>
      <Progress what="picture" />
      {state.result
        ? <Panel id="result" icon="&#xf03e;" title="Cutout" hint={`${state.result.width}×${state.result.height}`}>
            <Result />
          </Panel>
        : null}
      <Panel id="gallery" icon="&#xf1da;" title="Cut out here" hint={`${state.history.length} made by ${info?.model ?? "this model"}, newest first`}>
        <Gallery />
      </Panel>
      <Zoom />
    </div>
  );
}
