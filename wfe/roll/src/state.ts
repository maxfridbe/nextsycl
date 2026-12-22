/** The page's state and its redraw hook (H3's scheme: one state object, render() schedules a patch). */

export interface Ev {
  prompt: string;
  seconds: number;
}

export const MODELS = ["movieroll-distilled-t2v-q8", "movieroll-distilled-i2v-q8"];

/** the model this page was opened for (/open/<model>/roll), else the first */
function modelOfPath(): string {
  const m = location.pathname.match(/\/open\/([^/]+)\//)?.[1];
  const id = m ? decodeURIComponent(m) : "";
  return MODELS.includes(id) ? id : (MODELS[0] as string);
}

const TAIL = " The camera tracks the red fox, continuously keeping the red fox centered. Cinematic photography realistic style.";
/** A two-minute sample film: eight events of 15 s, one red fox from dawn to night */
const SAMPLE: Ev[] = [
  "A red fox with a thick orange coat trots steadily through deep snow in a quiet pine forest at dawn, soft blue light between the trees.",
  "The red fox with a thick orange coat stops at the edge of a frozen stream, sniffs the ice, then steps carefully across it as pale morning light reaches the snow.",
  "The red fox with a thick orange coat freezes, ears turned forward, then leaps high and dives head first into the snow, hunting a mouse beneath it.",
  "The red fox with a thick orange coat climbs a rocky snowy ridge above the forest; behind it a wide valley opens under a rising golden sun.",
  "Snow begins to fall in large slow flakes as the red fox with a thick orange coat walks along the ridge, its tail low, its coat dusted white.",
  "The red fox with a thick orange coat curls up beside a fallen log to rest while snow keeps falling and the afternoon light grows dim and grey.",
  "Under an orange and pink sunset sky the red fox with a thick orange coat trots down a long snowy slope toward distant village lights.",
  "At night in bright moonlight the red fox with a thick orange coat walks quietly past a wooden cabin whose window glows warm yellow, its breath visible in the cold.",
].map((prompt) => ({ prompt: prompt + TAIL, seconds: 15 }));

export const state = {
  model: modelOfPath(),
  label: `roll-${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "")}`,
  seed: 7,
  live: false,
  maxIdle: 300,
  firstFrame: "",
  events: SAMPLE,
  add: { prompt: "", seconds: 5 } as Ev,
  /** the film this page started or follows: its label */
  film: null as string | null,
  status: null as Record<string, any> | null,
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
