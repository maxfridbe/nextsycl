/** What every 3D page asks of the server, beside its own generated client (kit3d/routes.ts, whose `routes()` has these
 *  methods): the typed client is passed in, the kit never imports a page. */

/** The methods of the generated client the kit calls (method syntax: the client's own parameter types fit) */
export interface Routes3d {
  info(): Promise<unknown>;
  progress(): Promise<unknown>;
  gpu(): Promise<unknown>;
  history(): Promise<unknown>;
  cancel(req: Record<string, never>): Promise<unknown>;
  generate(req: never): Promise<unknown>;
  rig(req: never): Promise<unknown>;
}

/** A link the server gave, made relative to the page (which may be served under the front door's /open/<id>/): a data: or
 *  blob: URL as it is; a file link (the door's public /v1/model3d/files/<f>) as this server serves it to its page,
 *  internal_api/files/<f>; anything else by its path, without the leading "/" */
export function here(u: string): string {
  if (/^(data|blob):/.test(u)) return u;
  const p = /^https?:\/\//.test(u) ? new URL(u).pathname : u;
  const f = /^\/?v1\/[^/]+\/files\/(.+)$/.exec(p);
  if (f) return `internal_api/files/${f[1]}`;
  return p.replace(/^\//, "");
}
