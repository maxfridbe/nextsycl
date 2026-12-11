/** Page shell: the title and the GPU pill, then the panels in the order they are used - the picture in and the card's settings,
 *  progress, the before / after result, this model's own history. The upscalers' page: only what an upscaler takes. */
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
  const title = info ? `${info.model}` : "nextsycl upscale";
  return (
    <div id="app">
      <div class="top">
        <h1><span class="i" props={{ innerHTML: "&#xf03e;" }} /> {title}</h1>
        <GpuPill />
      </div>
      {!info ? <Spinner label="Connecting to the model…" /> : info.loading ? <Spinner label="Loading the model…" /> : null}
      {state.error && !state.busy ? <pre class="err">{state.error}</pre> : null}
      <Panel id="create" icon="&#xf002;" title="Upscale" hint={info?.clips ? "a picture or a clip, one stream through the model" : "a picture or a clip, frame by frame"}>
        <Create />
      </Panel>
      <Progress what={state.form.mode === "clip" ? "clip" : "picture"} />
      {state.result
        ? <Panel id="result" icon="&#xf03e;" title="Before / after" hint={`${state.result.width}×${state.result.height}`}>
            <Result />
          </Panel>
        : null}
      <Panel id="gallery" icon="&#xf1da;" title="Upscaled here" hint={`${state.history.length} made by ${info?.model ?? "this model"}, newest first`}>
        <Gallery />
      </Panel>
      <Zoom />
    </div>
  );
}
