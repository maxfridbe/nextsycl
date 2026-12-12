/** Boot a page: the patch function, the polling, the first reads (H3's scheme). A page's main.ts is
 *    boot(page, App);
 *  where App() is its view. */
import { init } from "../vendor/snabbdom/init.js";
import { attributesModule } from "../vendor/snabbdom/modules/attributes.js";
import { classModule } from "../vendor/snabbdom/modules/class.js";
import { datasetModule } from "../vendor/snabbdom/modules/dataset.js";
import { eventListenersModule } from "../vendor/snabbdom/modules/eventlisteners.js";
import { propsModule } from "../vendor/snabbdom/modules/props.js";
import { styleModule } from "../vendor/snabbdom/modules/style.js";
import type { VNode } from "../vendor/snabbdom/vnode.js";
import type { Page } from "./page.js";

const patch = init([attributesModule, propsModule, classModule, styleModule, datasetModule, eventListenersModule]);

export function boot<F extends object>(page: Page<F>, view: () => VNode, voices = true): void {
  let tree: VNode | Element = document.getElementById("app") as Element;
  let scheduled = false;
  const paint = (): void => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      tree = patch(tree, view());
    });
  };
  page.onRender(paint);
  page.restore();
  paint();
  void page.pollInfo();
  void page.pollProgress();
  void page.pollGpu();
  void page.refreshHistory();
  if (voices) void page.refreshVoices();
}
