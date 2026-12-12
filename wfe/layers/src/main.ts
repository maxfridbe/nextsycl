/** Boot: build the patch function, poll the server, keep the tree in sync (H3's scheme). */
import { init } from "../../vendor/snabbdom/init.js";
import { attributesModule } from "../../vendor/snabbdom/modules/attributes.js";
import { classModule } from "../../vendor/snabbdom/modules/class.js";
import { datasetModule } from "../../vendor/snabbdom/modules/dataset.js";
import { eventListenersModule } from "../../vendor/snabbdom/modules/eventlisteners.js";
import { propsModule } from "../../vendor/snabbdom/modules/props.js";
import { styleModule } from "../../vendor/snabbdom/modules/style.js";
import type { VNode } from "../../vendor/snabbdom/vnode.js";
import { closeViewer, loadHistory, setPicture, viewerStep } from "./actions.js";
import { api } from "./api.js";
import { App } from "./components/App.js";
import { onRender, render, restorePreferences, state } from "./state.js";

const patch = init([attributesModule, propsModule, classModule, styleModule, datasetModule, eventListenersModule]);

let tree: VNode | Element = document.getElementById("app") as Element;
let scheduled = false;

function paint(): void {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    tree = patch(tree, App() as VNode);
  });
}

onRender(paint);

let historyAsked = false;

async function pollInfo(): Promise<void> {
  try {
    state.info = await api.info();
  } catch (e) {
    state.error = `the server does not answer (${String(e)})`;
  }
  render();
  // asked once the model is up (an engine still loading has not read its folder yet), and again when the page is shown
  // after being away (the browser may keep the old page, with what it had then)
  if (state.info && !state.info.loading && !historyAsked) {
    historyAsked = true;
    void loadHistory();
  }
  setTimeout(() => void pollInfo(), state.info && !state.info.loading ? 30000 : 1500);
}

/** The run going: its denoising step, twice a second while one runs */
async function pollProgress(): Promise<void> {
  try {
    state.progress = await api.progress();
  } catch {
    /* transient */
  }
  render();
  setTimeout(() => void pollProgress(), state.busy || state.progress?.busy ? 500 : 1000);
}

async function pollGpu(): Promise<void> {
  try {
    state.gpu = await api.gpu();
  } catch {
    /* transient */
  }
  render();
  setTimeout(() => void pollGpu(), 3000);
}

window.addEventListener("pageshow", (e) => {
  if (e.persisted) void loadHistory();
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && historyAsked) void loadHistory();
});

/** A picture pasted anywhere on the page is the one to decompose */
document.addEventListener("paste", (e) => {
  const files = Array.from(e.clipboardData?.files ?? ([] as File[]));
  if (files.length) void setPicture(files);
});

/** The viewer's keys: arrows step through the layers, Esc closes */
document.addEventListener("keydown", (e) => {
  if (!state.viewer) return;
  if (e.key === "ArrowRight") viewerStep(1);
  else if (e.key === "ArrowLeft") viewerStep(-1);
  else if (e.key === "Escape") closeViewer();
  else return;
  e.preventDefault();
});

restorePreferences();
paint();
void pollInfo();
void pollProgress();
void pollGpu();
