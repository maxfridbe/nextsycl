/** Formatting, and reading a file the user gives. */

export const fmtT = (x: number | null | undefined): string => {
  if (x === null || x === undefined) return "—";
  if (x >= 3600) return `${(x / 3600).toFixed(1)} h`;
  if (x >= 60) return `${Math.floor(x / 60)}m ${String(Math.round(x % 60)).padStart(2, "0")}s`;
  return x < 10 ? `${x.toFixed(1)}s` : `${Math.round(x)}s`;
};

export const clamp = (x: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, x));

/** A picture or clip the user gave: its bytes as a data: URL, its size and kind */
export interface Source {
  url: string;
  name: string;
  w: number;
  h: number;
  kind: "image" | "video";
}

const readUrl = (blob: Blob): Promise<string> =>
  new Promise<string>((ok, fail) => {
    const r = new FileReader();
    r.onload = () => ok(String(r.result));
    r.onerror = () => fail(r.error);
    r.readAsDataURL(blob);
  });

/** A file (or blob) as a source: read as a data: URL, its size from the decoded picture or the clip's metadata */
export async function readSource(blob: Blob, name: string): Promise<Source> {
  const url = await readUrl(blob);
  const video = blob.type.startsWith("video/") || /\.(mp4|webm|mov|mkv|avi|m4v)$/i.test(name);
  const size = await new Promise<[number, number]>((ok) => {
    if (video) {
      const v = document.createElement("video");
      v.onloadedmetadata = () => ok([v.videoWidth, v.videoHeight]);
      v.onerror = () => ok([0, 0]);
      v.preload = "metadata";
      v.src = url;
    } else {
      const im = new Image();
      im.onload = () => ok([im.naturalWidth, im.naturalHeight]);
      im.onerror = () => ok([0, 0]);
      im.src = url;
    }
  });
  return { url, name, w: size[0], h: size[1], kind: video ? "video" : "image" };
}

/** A name to save a result under: the source's name without its extension, a suffix, an extension */
export const saveName = (source: string | undefined, suffix: string, ext: string): string =>
  `${(source ?? "picture").replace(/\.[^.]+$/, "") || "picture"}-${suffix}.${ext}`;
