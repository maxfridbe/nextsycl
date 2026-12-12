/** The only module that talks to the server: the image server's typed client (src/gen/routes.ts). The layers call and its
 *  answer's shape (docs/api/image-layers.md: data[] = the layers, bottom
 *  first, each an RGBA PNG) are normalised here, so a change of the route is an edit of this file only. */
import { routes } from "./gen/routes.js";
import type { ImageLayersReq, Layers } from "./gen/routes.js";
import type { HistoryEntry } from "./history.js";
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
export type RawLayer = Layers["data"][number];

/** What the page reads of the answer (the route's type: docs/api/image-layers.md) */
export type RawLayers = Layers;

export const api = {
  info: (): Promise<Info> => r.info() as unknown as Promise<Info>,
  progress: (): Promise<Progress> => r.progress(),
  history: (): Promise<{ data?: HistoryEntry[] }> => r.history() as Promise<{ data?: HistoryEntry[] }>,
  gpu: (): Promise<Gpu> => r.gpu() as unknown as Promise<Gpu>,

  /** A picture taken apart. The links come back as files of this server (response_format url), so the PNGs are not
   *  carried twice; an error carries the server's message. */
  async layers(body: LayersBody): Promise<RawLayers> {
    const call = (req: ImageLayersReq): Promise<Layers> => r.layers(req);
    try {
      return await call({ ...body, response_format: "url" });
    } catch (e) {
      // a server that keeps no files (no output directory) says so: the PNGs inline instead
      if (/keeps no files/.test(String(e instanceof Error ? e.message : e))) return call({ ...body, response_format: "b64_json" });
      throw e;
    }
  },

  /** Stop the run (the image server's cancel: the page's own stop) */
  async cancel(): Promise<void> {
    await r.cancel({});
  },
};

/** A link the answer gives, made relative to the page (served under the front door's /open/<id>/): data: and blob: as they
 *  are; the door's public /v1/<kind>/files/<f> as this server serves it to its page, internal_api/files/<f> (the image
 *  page's `here`); anything else by its path without the leading "/" */
export function fileUrl(u: string): string {
  if (/^(data|blob):/.test(u)) return u;
  const p = /^https?:\/\//.test(u) ? new URL(u).pathname : u;
  const f = /^\/?v1\/[^/]+\/files\/(.+)$/.exec(p);
  return f ? `internal_api/files/${f[1]}` : p.replace(/^\//, "");
}

/** The bytes of an inline PNG */
export function b64Bytes(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}
