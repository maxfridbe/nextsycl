/** Browser glue for layers: a picture (data URL, blob URL or any URL the page may fetch) to bytes, a Raster, a data URL. */
import type { Raster } from "./composite.js";

export async function fetchBlob(src: string): Promise<Blob> {
  const r = await fetch(src);
  if (!r.ok) throw new Error(`${src.slice(0, 80)}: HTTP ${r.status}`);
  return r.blob();
}

/** A blob's pixels as RGBA, straight alpha (a canvas premultiplies internally: an almost transparent pixel keeps only what
 *  8 bits of premultiplied colour hold, which is as exact as the browser can decode the PNG) */
export async function decodeRaster(blob: Blob): Promise<Raster> {
  const bmp = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const cv = document.createElement("canvas");
  cv.width = bmp.width;
  cv.height = bmp.height;
  const cx = cv.getContext("2d", { willReadFrequently: true });
  if (!cx) throw new Error("no 2d canvas");
  cx.drawImage(bmp, 0, 0);
  const d = cx.getImageData(0, 0, bmp.width, bmp.height);
  bmp.close();
  return { width: d.width, height: d.height, data: d.data };
}

export function blobToDataUrl(b: Blob): Promise<string> {
  return new Promise((ok, no) => {
    const r = new FileReader();
    r.onload = () => ok(String(r.result));
    r.onerror = () => no(r.error);
    r.readAsDataURL(b);
  });
}

/** A Raster as a PNG file */
export function rasterToPng(r: Raster): Promise<Blob> {
  const cv = document.createElement("canvas");
  cv.width = r.width;
  cv.height = r.height;
  const cx = cv.getContext("2d");
  if (!cx) return Promise.reject(new Error("no 2d canvas"));
  cx.putImageData(new ImageData(new Uint8ClampedArray(r.data), r.width, r.height), 0, 0);
  return new Promise((ok, no) => cv.toBlob((b) => (b ? ok(b) : no(new Error("could not encode the PNG"))), "image/png"));
}

/** Saves bytes as a file (the same way the other pages do) */
export function saveBlob(blob: Blob, name: string): void {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
