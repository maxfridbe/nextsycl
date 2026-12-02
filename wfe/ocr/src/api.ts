/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { ImageOcrReq } from "./gen/routes.js";
import type { Gpu, Info, Progress, Reading } from "./types.js";

const r = routes();

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress(),
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,
  history: async (): Promise<Reading[]> => ((await r.history()) as { data: Reading[] }).data.filter((x) => x.kind === "ocr"),

  /** A reading: the pages as data URLs; an error carries the server's message. */
  ocr: async (body: Record<string, unknown>): Promise<Reading> => (await r.ocr(body as unknown as ImageOcrReq)) as unknown as Reading,
};
