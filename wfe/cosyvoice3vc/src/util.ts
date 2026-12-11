/** Formatting, and a server link made relative to this page (it is also served under /open/<id>/). */

export const fmtT = (x: number | null | undefined): string => {
  if (x === null || x === undefined) return "—";
  if (x >= 60) return `${Math.floor(x / 60)}m ${String(Math.round(x % 60)).padStart(2, "0")}s`;
  return x < 10 ? `${x.toFixed(1)}s` : `${Math.round(x)}s`;
};

export function here(u: string): string {
  if (/^(data|blob):/.test(u)) return u;
  const p = /^https?:\/\//.test(u) ? new URL(u).pathname : u;
  const f = /^\/?v1\/[^/]+\/files\/(.+)$/.exec(p);
  if (f) return `internal_api/files/${f[1]}`;
  const v = /^\/?v1\/audio\/voices\/(.+)$/.exec(p);
  if (v) return `internal_api/voices/${v[1]}`;
  return u;
}
