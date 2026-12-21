/** The page's state and its redraw hook (H3's scheme: one state object, render() schedules a patch). */

/** The page's model: the /open/<id>/ it is served under (the door's prefix), else Cosmos3-Nano's card */
export const MODEL = (() => {
  const m = /\/open\/([^/]+)\//.exec(location.pathname);
  return m?.[1] ?? "cosmos3-nano-int8";
})();

export const SIZES = ["832x480", "480x832", "640x640", "1280x720", "720x1280", "512x512"];

export const state = {
  prompt:
    "A red fox trots across a snowy meadow at sunrise, its breath steaming in the cold air. Snow crunches under its paws and a crow calls from the pines. The camera tracks it from the side.",
  negative: "",
  size: "832x480",
  seconds: 5,
  steps: 35,
  seed: 7,
  /** the clip this page started or follows: its label */
  clip: null as string | null,
  status: null as Record<string, any> | null,
  history: [] as Record<string, any>[],
  busy: false,
  error: null as string | null,
  said: [] as string[],
};

let hook: () => void = () => {};
export function onRender(f: () => void): void {
  hook = f;
}
export function render(): void {
  hook();
}

/** A line in the page's own log (what it asked and what came back) */
export function say(line: string): void {
  state.said.push(`${new Date().toLocaleTimeString()}  ${line}`);
  if (state.said.length > 60) state.said.shift();
  render();
}
