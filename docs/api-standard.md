# The API standard: every HTTP route, classified

The user's rule (docs/host-services.md "The API"; settled 2026-12-01):

- **Public**: `POST /rpc/<kind>.<method>` - dotted names, POST only, fixed routes, every variable in the JSON body (no
  path variables, no query strings), answers `{"ok": true, "result": ...}` / `{"ok": false, "error": {code, message,
  retryable, status, method, field}}`, every /rpc answer HTTP 200 (errors too), `Authorization: Bearer <token>`.
- **No exception under /rpc**: the binary methods are named and POSTed like the rest. `/rpc/blob.upload` takes a file's raw
  bytes as the body and `/rpc/blob.download` answers raw bytes (headers `X-Blob-Id`, `X-Blob-Size`, `X-Blob-Offset`), each
  with its variables in headers or the JSON body (no path variable, no Range), and errors in the usual envelope; `blob.stat`
  and `blob.delete` are plain JSON methods (docs/api/blob.md). No verb other than POST is served under /rpc.
- **Established standards** are the only other public routes: the real OpenAI paths we serve and `GET /openapi.yml`.
- `/health` and `/cert.pem` stay as they are, everywhere (the user's word).
- Pages - what a browser navigates to (`/`, `/index.html`, `/roll`, `/open/<id>/...`) - and their static files
  (`/ui/*`, `/static/*`) are not API routes.
- **Everything else is internal and lives under `/internal_api/`**: called only by hardac1's own processes (the
  front door, the switcher, the studio, the daemon, the CLI) and by the pages for their own back ends. It is not
  /rpc: GET / POST, path ids and query strings are allowed there.

`cli/nextsycl/tests/architecture.rs` `every_route_follows_the_api_standard` reads every route the servers register
(the `#[route]` tables and what is still dispatched by hand) and fails on anything else; the deprecated file links
below are allow-listed by name.

## Every server's routes are typed handlers, and their documents are generated

Each server declares its routes as handlers with rpcgen's `#[route(get | post = "/path", ...)]` (vendor/rpcgen, the
platform's, as nextcuda vendors it): the handler's doc comment is the route's summary, its request (path and query
parameters, or a JSON body) and its answer are `Rpc` types, and the server dispatches by the table (`routes![...]`)
the same handlers make. From that one table `nextsycl gen-api` writes the server's OpenAPI document and its page's
typed TypeScript client, and a test (glue/serve home::api_files_tests) fails when a committed one no longer matches
the handlers, or the document and the client disagree:

| server | table | document | the pages' client |
|---|---|---|---|
| image (`nextsycl image serve`) | glue/serve/src/image/routes.rs | docs/api/image.openapi.yml | wfe/image, wfe/ocr, wfe/svg and the models' own pages (wfe/olmocr, paddleocr, unlimitedocr, starvector, unlimitedsvg, qwen3vl, ...): src/gen/routes.ts |
| audio (`nextsycl audio serve`) | glue/serve/src/audio/routes.rs | docs/api/audio.openapi.yml | wfe/audio/src/gen/routes.ts |
| 3D (`nextsycl model3d serve`) | glue/serve/src/model3d/routes.rs | docs/api/model3d.openapi.yml | wfe/model3d/src/gen/routes.ts, wfe/kit3d/routes.ts |
| chat server (`nextsycl llm serve`) | glue/serve/src/serve/routes.rs | docs/api/llm.openapi.yml | - |
| video studio (`nextsycl video serve`) | glue/serve/src/video/studio/routes.rs | docs/api/video.openapi.yml | wfe/video/src/gen/routes.ts |
| video daemon (its socket) | glue/serve/src/video/daemon/routes.rs | docs/api/video-engine.openapi.yml | - |
| front door: its page's API, `/health`, `/cert.pem`, `/openapi.yml` | glue/serve/src/home/routes.rs | docs/api/home.openapi.yml | wfe/home/src/gen/routes.ts |
| front door: the OpenAI routes and the file links (behind the token) | glue/serve/src/home/api/openai.rs | docs/api/v1.openapi.yml | - |

A model's page asks the door, not its server, for what only the cards know: `GET /open/<id>/internal_api/trained`
(its card's `trained_resolution`, for the size pickers, and its `controls`, the request rules a page shows as limits), answered by the door beside `internal_api/describe` and
`internal_api/voices/enroll`. A model's run statistics are `POST /rpc/system.stats` (CONTRIBUTING rule 9), typed.

The front door's /rpc methods are `#[rpc]` handlers the same way (home/methods.rs: wfe/home/src/gen/nextsycl.ts),
and the live `GET /openapi.yml` lists them and the OpenAI routes of the kinds enabled from those tables (the file
links marked deprecated). Change a route's handler or type, run `cargo run -p nextsycl -- gen-api`, commit what it
writes.

A body the front door relays as the caller sent it is taken as `page::Given<T>`: described as T in the document and
the client, read by the handler as the JSON it came as, so typing a route refused nothing it took before. Answers a
route types are held to their types as they are sent (`Checked<T>`: a debug build answers a mismatch as an error, a
release build logs where it differs); the ones not typed yet are `Untyped` (`any` in the client). Left outside the
tables, dispatched by hand beside them: OPTIONS, the pages and their static files, `/open/<id>/...`, the studio's
`POST /internal_api/studio/<method>` family (an envelope of methods, not routes) and `/internal_api/engine/...`
(passed on to the daemon whole), and the audio server's 404 for `/internal_api/voices/enroll` (the front door's job).

## OpenAI's paths, checked against OpenAI's API reference

| path | served by | why it keeps /v1 |
|---|---|---|
| `GET /v1/models` | front door; chat server (`llm serve`, :8085); switcher (:8001) | OpenAI's |
| `POST /v1/chat/completions` | front door (a vectorizer's chat forwarded to its image server's `/internal_api/v1/chat/completions`); chat server; switcher | OpenAI's |
| `POST /v1/images/generations`, `POST /v1/images/edits` | front door; switcher (passed to the image server's `/internal_api/v1/images/...`) | OpenAI's |
| `POST /v1/audio/speech`, `POST /v1/audio/transcriptions` | front door | OpenAI's |
| `GET /v1/realtime[?model=]` (WebSocket) | front door | OpenAI Realtime's (its `?model=` query is OpenAI's own) |

`POST /v1/completions` is OpenAI's too, but nothing here serves it: not allow-listed.

Outside OpenAI clients that call a server other than the front door directly: Open WebUI calls the **switcher**
(:8001, its connection); the **chat server** is the standalone OpenAI server `nextsycl llm start` documents
(README.md, B70_Startup_guide.md: `curl 127.0.0.1:8085/v1/chat/completions`), and the switcher and the studio's chat
modes call it as any OpenAI server. Those keep `/v1/models` and `/v1/chat/completions`. The image, audio and 3D
servers are reached only through the front door and the switcher: their OpenAI-shaped routes moved to
`/internal_api/v1/...`.

## Summary of the change (distinct method + path pairs)

| server | public kept | moved under /internal_api/ | removed | deprecated alias |
|---|---|---|---|---|
| front door :8000/:8443 | `/rpc/*`, 7 OpenAI, `/openapi.yml`, `/health`, `/cert.pem`, pages, `/open/` | 6 (`state`, `config`, `spec`, `action`, `chat/held`, `video/blocked`) | 5 (`/openapi.yaml`, `/openapi.json`, `/v1/model3d/generate`, `/v1/model3d/rig`, `/api/runs/{id}`) | 6 file links |
| image server | `/health`, pages | 15 | 3 aliases (`/models`, `/images/generations`, `/images/edits`) | - |
| audio server | `/health`, pages | 16 | 4 aliases (`/models`, `/realtime`, `/audio/edit`, `/audio/transcriptions`, `/audio/speech` - one pair each) | - |
| 3D server | `/health`, pages | 9 | 1 alias (`/models`) | - |
| chat server | `/health`, `/v1/models`, `/v1/chat/completions` | 8 | 2 aliases (`/models`, `/chat/completions`) | - |
| switcher :8001 | `/v1/models`, `/v1/chat/completions`, `/v1/images/generations|edits` | 2 (`idle`, `keep`) | its `*/models` match, `/images/*` and `/v1/images/files/*` passthrough, any other path passed on | - |
| video studio | `/cert.pem`, pages | 27 (its methods, `/api/*`, `/engine/*`, `out/`, `thumb/`) | - | - |
| video daemon (socket) | - | 10 (`/engine/*`) | - | - |

## Front door (`nextsycl serve`; glue/serve/src/home/{mod,api}.rs)

| method | path | class | callers | note |
|---|---|---|---|---|
| POST | `/rpc/<kind>.<method>` | public | platform, the site page, OWUI filter, tests/api | the standard |
| GET, POST | the 7 OpenAI routes above | public | OWUI, platform, tests/api | images, speech, transcriptions and realtime forwarded to the kind's server at `/internal_api/v1/...` |
| GET | `/openapi.yml` | public | anyone | `/openapi.yaml` and `/openapi.json` removed |
| GET | `/health`, `/cert.pem` | public | probes, browsers | kept as they are |
| GET | `/`, `/index.html`, `/ui/*`, `/static/*` | page | browsers | |
| any | `/open/<id>/<sub>` | page | browsers | a model's page through the door; its calls go to `/open/<id>/internal_api/...` |
| GET | `/internal_api/state`, `/internal_api/config`, `/internal_api/spec` | internal | the site page; CLI drives.rs, audio.rs | were `/api/*` |
| POST | `/internal_api/action` | internal | the site page; CLI host.rs, drives.rs | was `/api/action` |
| GET | `/internal_api/chat/held`, `/internal_api/video/blocked` | internal | the video daemon, the studio | same box only, no token (as before); were `/chat/held`, `/video/blocked` |
| any | `/open/<id>/internal_api/voices/enroll`, `/open/<id>/internal_api/describe[/status?label=|/cancel]` | internal | the audio and image pages | answered by the door itself (enroll.rs, describe_page.rs); were `api/...` |
| GET | `/v1/images/files/{name}`, `/v1/audio/files/{name}`, `/v1/video/files/{name}`, `/v1/video/thumbs/{name}`, `/v1/model3d/files/{name}`, `/v1/audio/voices/{name}` | **deprecated** | platform | see below |
| - | `/v1/model3d/generate`, `/v1/model3d/rig` | removed | nothing outside | duplicates of `model3d.generate` / `model3d.rig` |
| - | `/api/runs/{id}` | removed | nothing | |

## Engine servers (bound 127.0.0.1; the door's relay and forward, `/open/<id>/`, the CLI)

Every route but `/health` and the page's moved. The answers still link files by the door's public (deprecated)
`/v1/<kind>/files/<name>`; each server serves its files to its page at `/internal_api/files/<name>` (the pages'
`here()` maps one to the other).

| server | before | now |
|---|---|---|
| image | `GET /api/gpu`, `/api/info`, `/api/progress`, `/api/history`; `POST /api/cancel` | `/internal_api/gpu` ... `/internal_api/cancel` |
| image | `GET /v1/models`, `/models` | `GET /internal_api/v1/models` |
| image | `GET /v1/images/files/{name}` | `GET /internal_api/files/{name}` |
| image | `POST /v1/images/generations`, `/images/generations`, `/v1/images/edits`, `/images/edits` | `POST /internal_api/v1/images/generations`, `/internal_api/v1/images/edits` |
| image | `POST /v1/images/vectorize`, `/v1/images/remove-background`, `/v1/images/upscale` | `POST /internal_api/images/vectorize`, `.../remove-background`, `.../upscale` |
| image | `POST /v1/videos/upscale`, `/v1/videos/depth` | `POST /internal_api/videos/upscale`, `/internal_api/videos/depth` |
| image | `POST /v1/ocr` | `POST /internal_api/ocr` (the Unlimited-SVG port made the same move) |
| image | `POST /v1/svg` (Unlimited-SVG, removed by its port) | `POST /internal_api/svg`; public: `image.svg` on /rpc |
| image | `POST /v1/chat/completions` (Unlimited-SVG's chat, `chat_svg`) | `POST /internal_api/v1/chat/completions`: the front door's public `/v1/chat/completions` naming a vectorizer (unlimited-svg) is forwarded there |
| audio | `GET /api/gpu`, `/api/info`, `/api/progress`, `/api/history`, `/api/voices`; `POST /api/cancel`, `/api/voices/add`, `/api/voices/remove` | `/internal_api/...` the same names |
| audio | `GET /v1/models`, `/models`; WS `/v1/realtime`, `/realtime` | `GET /internal_api/v1/models`; WS `/internal_api/v1/realtime` |
| audio | `GET /v1/audio/files/{name}`, `/v1/audio/voices/{name}` | `GET /internal_api/files/{name}`, `/internal_api/voices/{name}` |
| audio | `POST /v1/audio/edit`, `/audio/edit` | `POST /internal_api/audio/edit` |
| audio | `POST /v1/audio/speech`, `/audio/speech`, `/v1/audio/transcriptions`, `/audio/transcriptions` | `POST /internal_api/v1/audio/speech`, `/internal_api/v1/audio/transcriptions` |
| 3D | `GET /api/gpu`, `/api/info`, `/api/progress`, `/api/history`; `POST /api/cancel` | `/internal_api/...` |
| 3D | `GET /v1/models`, `/models`; `GET /v1/model3d/files/{name}` | `GET /internal_api/v1/models`; `GET /internal_api/files/{name}` |
| 3D | `POST /v1/model3d/generate`, `/v1/model3d/rig` | `POST /internal_api/model3d/generate`, `/internal_api/model3d/rig` |

## Chat server (`nextsycl llm serve`, :8085 TCP + Unix socket; glue/serve/src/serve.rs)

| before | now |
|---|---|
| `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` | kept (public: see the OpenAI table) |
| `GET /models`, `POST /chat/completions` | removed (aliases) |
| `GET /status` | `GET /internal_api/status` (the switcher's busy check) |
| `GET /server/status`, `/server/requests`, `/server/requests/{id}`, `/server/cache`; `POST /server/cache/clear`, `/server/shutdown` (socket only) | `/internal_api/server/...` (still socket only) |
| `POST /api/chat` (line-delimited answers) | `POST /internal_api/chat` |

## Switcher (`nextsycl switch`, :8001; glue/serve/src/switch.rs)

Answers `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/images/generations|edits` (to the image server's
`/internal_api/v1/images/...`) and 404 to anything else (before: any path ending `/models`, every `/images/*` and
`/v1/images/*` path including the file links, and any other request passed to the chat server). `GET /idle` and
`GET /keep` moved to `/internal_api/idle` and `/internal_api/keep` (the front door reads them). Its studio URL
default is `http://127.0.0.1:8090/internal_api/studio/llm.mode`.

## Video studio (:8090 / :8091, 127.0.0.1; glue/serve/src/video/studio/mod.rs; pages wfe/video, wfe/roll)

| before | now |
|---|---|
| `POST /rpc/<method>` (status, generate, admission, llm.mode, queue.*, jobs.*, files.stat ...) | `POST /internal_api/studio/<method>` (the envelope with HTTP statuses, as before) |
| `/engine/*` (passed to the daemon) | `/internal_api/engine/*` |
| `POST /api/upload?name=` | `POST /internal_api/upload?name=` |
| `POST /api/queue/pause`, `/api/queue/clear`, `/api/join`, `/api/scene/import`, `/api/gen` | `/internal_api/...` the same names |
| `GET /api/gpu`, `summary`, `engines`, `canvases`, `plan`, `status`, `list`, `templates`, `films`, `join`, `timeline?project=`, `scene?project=`, `clip?label=`, `job/{name}`, `types.ts` | `GET /internal_api/...` the same names |
| `GET /out/{file}` (mp4 with Range; stills; live HLS), `GET /thumb/{name}` | `GET /internal_api/out/{file}`, `/internal_api/thumb/{name}` (the answers' links say so; old records' `/out/` links are still read) |
| `GET /`, `/index.html`, `/roll`, `/ui/*`, `/static/*`, `/cert.pem` | kept (pages) |

## Video daemon (Unix socket; glue/serve/src/video/daemon.rs)

`/engine/status`, `/engine/gpus`, `/engine/jobs`, `/engine/jobs/{id}`, `/engine/jobs/{id}/cancel`,
`/engine/jobs/{id}/remove`, `/engine/keep`, `/engine/unload`, `/engine/shutdown` -> the same under
`/internal_api/engine/`. The studio, the door (through the studio) and the CLI (video client, plan, service) changed
with it. The daemon and the studio come from the same binary, so they move together on a deploy.

## The public file replacement: `system.files.get`

`POST /rpc/system.files.get` `{"kind": "image" | "audio" | "video" | "model3d" | "voice", "name": "<file>",
"offset"?: bytes (default 0), "length"?: bytes (default and at most 16 MiB)}` - `name` is the last part of the link
an answer gave (what `system.files.stat` takes; an upload's `up_...` too). The answer is the envelope:

```json
{"ok": true, "result": {"kind": "video", "name": "h3_20261011_220723.mp4", "size": 48214377,
  "sha256": "9f2c...e1 (offset 0 only; null after, and for a clip's stills and live parts)",
  "content_type": "video/mp4", "offset": 0, "length": 16777216, "data_base64": "AAAAIGZ0eXBpc29t...", "done": false}}
```

`done` is true when `offset + length` reaches `size`. A file over one chunk is read by asking again from
`offset + length`. Errors are the usual envelope (`not_found` 404 when the file is gone - a retry of the request that
made it may bring it back; `invalid_params` 400 for a bad kind, a name that is not a plain file name, or an offset past
the end; `conflict` 409 for a clip while no video model is enabled).

The loop (Python, as tests/api/kaiju_lighthouse.py `Api.get` does it):

```python
def fetch(api, kind, name, dst):
    offset, h = 0, hashlib.sha256()
    with open(dst, "wb") as f:
        while True:
            r = api.rpc("system.files.get", {"kind": kind, "name": name, "offset": offset})
            b = base64.b64decode(r["data_base64"])
            f.write(b); h.update(b)
            if offset == 0:
                want = r["sha256"]            # the whole file's, given with the first chunk
            offset += r["length"]
            if r["done"]:
                break
    assert want is None or h.hexdigest() == want
```

## Deprecated aliases (allow-listed by name in the architecture test's `DEPRECATED_ROUTES`)

| alias | what the platform sends instead | example |
|---|---|---|
| `GET /v1/images/files/{name}` | `system.files.get {kind: "image", name}` | `{"kind": "image", "name": "1795461609-qwen-image-42-0.png"}` |
| `GET /v1/audio/files/{name}` | `system.files.get {kind: "audio", name}` | `{"kind": "audio", "name": "1795461609-omnivoice-665511.wav"}` |
| `GET /v1/video/files/{name}` (Range) | `system.files.get {kind: "video", name, offset}` in a loop | `{"kind": "video", "name": "h3_20261011_220723.mp4", "offset": 16777216}`; also `<clip>.preview.png`, `<clip>.last.png`, a live film's `.live.m3u8` / `.m4s` |
| `GET /v1/video/thumbs/{name}` | `system.files.get {kind: "video", name: "<clip>.webp"}` | `{"kind": "video", "name": "h3_20261011_220723.webp"}` |
| `GET /v1/model3d/files/{name}` | `system.files.get {kind: "model3d", name}` | `{"kind": "model3d", "name": "1792132541-trellis2-42.glb"}` |
| `GET /v1/audio/voices/{name}` | `system.files.get {kind: "voice", name}` | `{"kind": "voice", "name": "narrator.wav"}` |

The answers keep linking these URLs meanwhile (the platform takes the name from the link's last part); the
OpenAPI document marks the six routes `deprecated: true`.

**R1, the removal step**: once the brainiac-nvidia platform reads files only through `system.files.get` (its owner
confirms, and the front door's log shows no request on these six paths for 14 days): delete the six routes from
home/api/openai.rs's table (the live document and docs/api/v1.openapi.yml follow), the six names from `DEPRECATED_ROUTES`, and make the answers
carry `{kind, name}` instead of the URLs (the servers' `{base}/v1/<kind>/files/` links, home/api.rs and control.rs's
`http://nextsycl/v1/...`, the pages' `here()`).

## Borderline cases, decided

- `/health` (door, engine servers, chat server) and `/cert.pem` (door, studio): kept as they are (the user).
- `/open/<id>/<sub>`: a page route (what a browser navigates to); the API calls inside a proxied page go to
  `/open/<id>/internal_api/...`. It checks no token, as before.
- The studio's media (`/internal_api/out/`, `/internal_api/thumb/`): GET by path, as `<video>` seeking (HTTP Range)
  and HLS (RFC 8216) need; internal like the rest.
- The CLI uses the site's back end (`/internal_api/action`, `/internal_api/state`): same-box callers of an internal
  route.
