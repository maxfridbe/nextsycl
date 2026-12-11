/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { ImageVectorizeReq, Vectorized } from "./gen/routes.js";
import type { Gpu, Info, Progress } from "./types.js";

/** What a drawing answers (the route's type) */
export type SvgAnswer = Vectorized;

const r = routes();

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress(),
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,

  /** A drawing: the picture as a data URL; an error carries the server's message. */
  svg: (body: Record<string, unknown>): Promise<SvgAnswer> => r.vectorize(body as unknown as ImageVectorizeReq),

  /** Stop the drawing running (the image server's cancel: the page's own stop) */
  async cancel(): Promise<void> {
    await r.cancel({});
  },
};
