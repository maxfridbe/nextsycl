/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { AudioStyletransferReq } from "./gen/routes.js";
import type { ConvertAnswer, Gpu, Info, Made, Progress, SavedVoice } from "./types.js";
import { here } from "./util.js";

const r = routes();

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress() as unknown as Promise<Progress>,
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,
  history: async (): Promise<Made[]> => ((await r.history()) as { data: Made[] }).data.map((s) => ({ ...s, url: here(s.url) })),
  voices: async (): Promise<SavedVoice[]> => ((await r.voices()) as { data: SavedVoice[] }).data,
  cancel: async (): Promise<void> => { await r.cancel({}); },
  /** The converted recording: its link (made relative to this page); an error carries the server's message. */
  async convert(body: Record<string, unknown>): Promise<ConvertAnswer> {
    const j = (await r.styletransfer(body as unknown as AudioStyletransferReq)) as ConvertAnswer;
    return { ...j, data: (j.data ?? []).map((d) => ({ ...d, url: here(d.url) })) };
  },
};
