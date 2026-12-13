/** The viewer: a canvas the WebGL viewer draws into, made once and kept across repaints (snabbdom's hooks), the shown result
 *  loaded when it changes; its toggles over it. A page offers the toggles its model's results can use: `wire` and `flat`
 *  for a mesh, `bones` for a rigged one, `play` for an animated one (the toggles show only when the result shown has them). */
import { jsx } from "./jsx.js";
import { kilo } from "./fmt.js";
import { Viewer } from "./viewer.js";
import type { VNode } from "../vendor/snabbdom/vnode.js";
import type { Info, Made, ViewState } from "./types.js";

/** What Stage reads and changes of its page */
export interface StageHost {
  shown: Made | null;
  stats: string;
  view: ViewState;
  info: Info | null;
  toggleView(k: keyof ViewState): void;
  render(): void;
}

let viewer: Viewer | null = null;

/** What the viewer says of a result once loaded */
export function describe(l: { gaussians: number; triangles: number; vertices: number; textured: boolean; joints: number; frames: number; fps: number }): string {
  return l.gaussians ? `${kilo(l.gaussians)} Gaussian splats` :
    `${kilo(l.triangles)} triangles · ${kilo(l.vertices)} vertices${l.textured ? " · textured" : ""}` +
    `${l.joints ? ` · ${l.joints} bones` : ""}${l.frames ? ` · ${l.frames} frames at ${Math.round(l.fps)} fps` : ""}`;
}

function sync(page: StageHost): void {
  if (!viewer) return;
  Object.assign(viewer, page.view);
  const url = page.shown?.url ?? "";
  if (url && viewer.url !== url) {
    page.stats = "loading…";
    viewer.load(url, page.shown?.camera).then((l) => {
      page.stats = describe(l);
      page.render();
    }).catch((e: unknown) => {
      if (String(e).includes("superseded")) return;
      page.stats = `cannot show it: ${String(e instanceof Error ? e.message : e)}`;
      page.render();
    });
  }
  viewer.draw();
}

/** A result that is splats (a PLY) rather than a mesh */
export const isPly = (url: string): boolean => url.split("?")[0]!.toLowerCase().endsWith(".ply");

export function Stage(props: { page: StageHost; empty: string }) {
  const page = props.page;
  const m = page.shown;
  const tog = (k: keyof ViewState, label: string, icon: string) => (
    <button type="button" class={{ tbtn: true, on: page.view[k] }} attrs={{ title: label }} on={{ click: () => page.toggleView(k) }}>
      <span class="i" props={{ innerHTML: icon }} />{label}
    </button>
  );
  return (
    <div class="stage3d">
      <canvas key="gl" hook={{
        insert: (v: VNode) => {
          try {
            viewer = new Viewer(v.elm as HTMLCanvasElement);
          } catch (e) {
            page.stats = String(e);
          }
          sync(page);
        },
        postpatch: () => sync(page),
        destroy: () => { viewer?.dispose(); viewer = null; },
      }} />
      <div class="tools">
        {m && !isPly(m.url) ? tog("wire", "wire", "&#xf0e8;") : null}
        {m && !isPly(m.url) ? tog("flat", "flat", "&#xf1b2;") : null}
        {m?.rigged ? tog("skeleton", "bones", "&#xf0c1;") : null}
        {m?.animated ? tog("playing", "play", "&#xf04b;") : null}
        {m ? <a class="tbtn" attrs={{ href: m.url, download: m.url.split("/").pop() ?? "mesh.glb" }}><span class="i" props={{ innerHTML: "&#xf019;" }} />{isPly(m.url) ? "PLY" : "GLB"}</a> : null}
      </div>
      <div class="ov">{m ? `${page.stats} · drag to turn, wheel to zoom, right-drag to pan, double-click to reset` : props.empty}</div>
    </div>
  );
}
