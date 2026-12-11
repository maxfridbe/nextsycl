/** The only module that talks to the server: the image server's typed client (src/gen/routes.ts). The layers call and its
 *  answer's shape (docs/api/image-layers.md: data[] = the model's read-back of the picture first, then the layers bottom
 *  first, each an RGBA PNG) are normalised here, so a change of the route is an edit of this file only. */
import { routes } from "./gen/routes.js";
import type { Gpu, Info, Progress } from "./types.js";

const r = routes();

/** What the page asks (the field names of docs/api/image-layers.md) */
export interface LayersBody {
  image: string;
  prompt?: string;
  negative_prompt?: string;
  layers: number;
  steps: number;
  cfg: number;
  resolution: number;
  seed: number;
  cfg_normalize: boolean;
  use_en_prompt: boolean;
}

/** One answered picture: the server's link (relative, as the pages' other files), or the PNG inline */
export interface RawLayer {
  index?: number;
  id?: string;
  url?: string;
  b64_json?: string;
  width: number;
  height: number;
}

/** What the page reads of the answer */
export interface RawLayers {
  data: RawLayer[];
  caption?: string;
  captioned?: boolean;
  layers?: number;
  width?: number;
  height?: number;
  seed?: number;
  steps?: number;
  nextsycl?: { seconds?: number; wh?: number | null };
}

/** The route the image server serves for a model that decomposes (generated into gen/routes.ts from its #[route]) */
type LayersRoute = (req: LayersBody & { response_format: string }) => Promise<RawLayers>;

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress(),
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,

  /** A picture taken apart. The links come back as files of this server (response_format url), so the PNGs are not
   *  carried twice; an error carries the server's message. */
  layers: (body: LayersBody): Promise<RawLayers> => ((r as unknown as { layers: LayersRoute }).layers)({ ...body, response_format: "url" }),

  /** Stop the run (the image server's cancel: the page's own stop) */
  async cancel(): Promise<void> {
    await r.cancel({});
  },
};

/** A link the answer gives as this page reaches it: relative, so the front door's /open/<id>/ prefix stays */
export function fileUrl(u: string): string {
  if (u.startsWith("data:") || u.startsWith("blob:")) return u;
  if (/^https?:\/\//.test(u)) return u;
  return u.replace(/^\/+/, "");
}

/** The bytes of an inline PNG */
export function b64Bytes(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}
