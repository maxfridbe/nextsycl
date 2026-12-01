# The API standard: every HTTP route, classified

The user's rule (docs/host-services.md "The API", amended 2026-12-01):

- **Public**: `POST /rpc/<kind>.<method>` only - dotted names, POST, fixed routes, every variable in the JSON body (no
  path variables, no query strings), answers `{"ok": true, "result": ...}` / `{"ok": false, "error": {code, message,
  retryable, status, method, field}}`, every /rpc answer HTTP 200 (errors too), `Authorization: Bearer <token>`.
- **Established standards** are the only public exceptions: the real OpenAI paths we serve and the OpenAPI document
  `GET /openapi.yml`.
- **Internal** routes (called only by hardac1's own processes: the front door, the studio, the daemon, the switcher,
  the CLI) live under **`/internal_api/`**. They are not /rpc and may use GET, POST ... as fits.
- `/api/*` is reserved for the :8000 site's own page. Web pages and their static assets are not API routes.

Checked against OpenAI's API reference: `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/images/generations`,
`POST /v1/images/edits`, `POST /v1/audio/speech`, `POST /v1/audio/transcriptions` and the Realtime WebSocket
`wss://.../v1/realtime?model=...` (the `?model=` query is OpenAI's own) are OpenAI's. `POST /v1/completions` is
OpenAI's too, but **nothing here serves it**. OpenAI has no `/v1/images/files/...`, `/v1/audio/files/...`,
`/v1/audio/voices/...`, `/v1/audio/edit`, `/v1/ocr`, `/v1/images/vectorize|remove-background|upscale`,
`/v1/videos/upscale|depth`, `/v1/video/...` or `/v1/model3d/...`.

Classes: **C** conforming /rpc · **S** established standard · **P** page or page asset · **R** the site's reserved
`/api/*` · **I** internal, moves under `/internal_api/` · **X** public violation, removed · **D** public violation kept
as a deprecated alias until the platform switches · **B** borderline (recommendation below).

## Summary (distinct method + path pairs; an alias such as `/images/generations` beside `/v1/images/generations` is its own row)

| server | C | S | P | R | I | X | D | B |
|---|---|---|---|---|---|---|---|---|
| front door :8000/:8443 | 1 family (~120 methods) | 8 | 4 | 5 | 2 | 4 | 6 | 3 |
| image server | | | 5 | | 18 (6 OpenAI-shaped) | | | 1 |
| audio server | | | 5 | | 20 (8 OpenAI-shaped) | | | 1 |
| 3D server | | | 5 | | 10 (2 OpenAI-shaped) | | | 1 |
| chat server (llm serve) | | | 1 | | 12 (4 OpenAI-shaped) | | | 1 |
| switcher :8001 | | 2 | | | 2 | 1 family | | 1 |
| video studio | | | 6 | | 22 (incl. its unprefixed `/rpc/*`) | | | 3 |
| video daemon (socket) | | | | | 10 | | | |
| **total** | 1 | 10 | 26 | 5 | **96** | 5 | 6 | 10 |

## Front door (`nextsycl serve`; glue/serve/src/home/{mod,api}.rs) - public

| method | path | callers | class | replacement / note |
|---|---|---|---|---|
| POST | `/rpc/<kind>.<method>` | platform, the site page, OWUI filter, tests/api | C | - |
| GET | `/v1/models` | OWUI, platform | S | - |
| POST | `/v1/chat/completions` | OWUI, platform, tests/api | S | - |
| POST | `/v1/images/generations`, `/v1/images/edits` | platform, tests/api | S | - |
| POST | `/v1/audio/speech`, `/v1/audio/transcriptions` | platform | S | - |
| GET (WS) | `/v1/realtime[?model=]` | audio page, clients | S | OpenAI Realtime's own query |
| GET | `/openapi.yml` | anyone | S | - |
| GET | `/openapi.yaml` | nothing found | X | remove (the same document as /openapi.yml) |
| GET | `/openapi.json` | front_door.rs tests only | X | remove; tests read `/api/spec` (the page's copy) |
| POST | `/v1/model3d/generate`, `/v1/model3d/rig` | nothing outside (the 3D page reaches its own server through `/open/`) | X | remove: duplicates of `model3d.generate` / `model3d.rig` |
| GET | `/v1/images/files/{name}` | platform (`data[].url` of image.*) | D | `system.files.get {kind: "image", name}` |
| GET | `/v1/audio/files/{name}` | platform (`data[].url` of audio.*) | D | `system.files.get {kind: "audio", name}` |
| GET | `/v1/video/files/{name}` (+Range) | platform, tests/api/*.py | D | `system.files.get {kind: "video", name, offset?, length?}` |
| GET | `/v1/video/thumbs/{name}` | platform (video.timeline `thumb`) | D | `system.files.get {kind: "video", name: "<clip>.webp"}` |
| GET | `/v1/model3d/files/{name}` | platform (`data[].url` of model3d.*) | D | `system.files.get {kind: "model3d", name}` |
| GET | `/v1/audio/voices/{name}` | platform (audio.voices.list `sample`) | D | `system.files.get {kind: "voice", name}` |
| GET | `/`, `/index.html`, `/ui/*`, `/static/*` | browsers | P | - |
| GET/POST | `/api/state`, `/api/config`, `/api/spec`, `/api/action` | the site page; **also the CLI** (host.rs, drives.rs, audio.rs) | R | see B7 |
| GET | `/api/runs/{id}` | nothing found | R | a path variable even in the reserved space: remove |
| GET | `/chat/held` | video daemon (daemon.rs); same box only, no token | I | `GET /internal_api/chat/held` |
| GET | `/video/blocked` | video daemon, studio; same box only, no token | I | `GET /internal_api/video/blocked` |
| GET | `/health` | CLI drives.rs, front_door.rs test | B1 | |
| GET | `/cert.pem` | browsers | B2 | |
| any | `/open/<id>/<sub>` | browsers on other machines: a model's page and its calls, proxied to its server | B3 | |

Under `/open/<id>/` the door answers two page calls itself: `api/voices/enroll` (enroll.rs, the audio page) and
`api/describe`, `api/describe/status?label=`, `api/describe/cancel` (describe_page.rs, the image page's Describe
panel). The status call carries a query string; if the page calls stay as they are, it becomes
`POST api/describe/status {label}`.

## Engine servers (bound 127.0.0.1; the door's relay and forward, `/open/<id>/`, the CLI) - internal

Image server (`nextsycl image serve`, :8086 / :8096; glue/serve/src/image.rs; pages wfe/image, wfe/ocr):

| method | path | callers | class | replacement |
|---|---|---|---|---|
| OPTIONS / GET | `*` (CORS), `/`, `/index.html`, `/ui/*`, `/static/*` | browsers | P | - |
| GET | `/api/gpu`, `/api/info`, `/api/progress`, `/api/history` | its page; door api.rs, life.rs, jobs.rs; CLI served.rs, modelbench.rs | I | `/internal_api/gpu` ... |
| POST | `/api/cancel` | its page; door jobs.rs | I | `/internal_api/cancel` |
| GET | `/health` | CLI served.rs | B1 | |
| GET | `/v1/models`, `/models` | switcher (lists the image model) | I (OpenAI-shaped) | Q2 |
| GET | `/v1/images/files/{name}` | its page (img src), switcher passthrough | I | `/internal_api/files/{name}` |
| POST | `/v1/images/generations`, `/images/generations`, `/v1/images/edits`, `/images/edits` | door (the public route forwarded; image.generate/edit relayed), its page, switcher, CLI modelbench | I (OpenAI-shaped) | Q2 |
| POST | `/v1/images/vectorize`, `/v1/images/remove-background`, `/v1/images/upscale` | door relay | I | `/internal_api/images/vectorize` ... |
| POST | `/v1/videos/upscale`, `/v1/videos/depth` | door relay (api.rs, control.rs) | I | `/internal_api/videos/upscale`, `.../depth` |
| POST | `/v1/ocr` | door relay, describe.rs, the ocr page | I | `/internal_api/ocr` (the Unlimited-SVG port renames it too: a merge) |

Audio server (`nextsycl audio serve`, :8087 / :8097; glue/serve/src/audio.rs; page wfe/audio):

| method | path | callers | class | replacement |
|---|---|---|---|---|
| OPTIONS / GET | CORS and page routes | browsers | P | - |
| GET | `/api/gpu`, `/api/info`, `/api/progress`, `/api/history`, `/api/voices` | its page, door, CLI | I | `/internal_api/...` |
| POST | `/api/cancel`, `/api/voices/add`, `/api/voices/remove` | its page, door | I | `/internal_api/...` |
| GET | `/health` | CLI | B1 | |
| GET | `/v1/models`, `/models` | probes | I (OpenAI-shaped) | Q2 |
| GET (WS) | `/v1/realtime`, `/realtime` | door splice, its page | I (OpenAI-shaped) | Q2 |
| GET | `/v1/audio/files/{name}` | its page (audio src) | I | `/internal_api/files/{name}` |
| GET | `/v1/audio/voices/{name}` | its page | I | `/internal_api/voices/{name}` |
| POST | `/v1/audio/edit`, `/audio/edit` | door relay | I | `/internal_api/audio/edit` |
| POST | `/v1/audio/transcriptions`, `/audio/transcriptions`, `/v1/audio/speech`, `/audio/speech` | door forward and relay, its page, CLI modelbench | I (OpenAI-shaped) | Q2 |

3D server (`nextsycl model3d serve`; glue/serve/src/model3d.rs; page wfe/model3d):

| method | path | callers | class | replacement |
|---|---|---|---|---|
| OPTIONS / GET | CORS and page routes | browsers | P | - |
| GET/POST | `/api/gpu`, `/api/info`, `/api/progress`, `/api/history`, `/api/cancel` | its page, door | I | `/internal_api/...` |
| GET | `/health` | CLI | B1 | |
| GET | `/v1/models`, `/models` | probes | I (OpenAI-shaped) | Q2 |
| GET | `/v1/model3d/files/{name}` | its page (the viewer's fetch) | I | `/internal_api/files/{name}` |
| POST | `/v1/model3d/generate`, `/v1/model3d/rig` | door relay (model3d.*), its page | I | `/internal_api/model3d/generate`, `.../rig` |

## Chat server (`nextsycl llm serve`, :8085 TCP + Unix socket nextsycl.sock; glue/serve/src/serve.rs) - internal

| method | path | callers | class | replacement |
|---|---|---|---|---|
| OPTIONS | `*` | browsers | P | - |
| GET | `/health` | the studio's chat modes (registry.rs writes `"health": "/health"`), CLI | B1 | |
| GET | `/status` | switcher (busy) | I | `/internal_api/status` |
| GET | `/server/status`, `/server/requests`, `/server/requests/{id}`, `/server/cache` (socket only) | door life.rs, api.rs; CLI client.rs, bench.rs | I | `/internal_api/server/...` |
| POST | `/server/cache/clear`, `/server/shutdown` (socket only) | CLI client.rs, bench.rs, service.rs | I | `/internal_api/server/...` |
| GET | `/v1/models`, `/models` | switcher, door life.rs, CLI | I (OpenAI-shaped) | Q2 |
| POST | `/v1/chat/completions`, `/chat/completions` | switcher, door (forward, llm.chat relay), CLI, bench | I (OpenAI-shaped) | Q2 |
| POST | `/api/chat` (our line-delimited answers, not Ollama's) | tests/api/test-describe.py (its judge) | I | `/internal_api/chat` |

## Switcher (`nextsycl switch`, :8001: Open WebUI's endpoint; glue/serve/src/switch.rs)

| method | path | callers | class | replacement |
|---|---|---|---|---|
| GET | any path ending `/models` | OWUI (`/v1/models`) | S | match `/v1/models` only |
| POST | `/v1/chat/completions` (any other POST is passed on too) | OWUI | S | refuse other paths |
| any | `/v1/images/*`, `/images/*` passed to the image server (`/v1/images/files/{name}` included) | OWUI | X family | B5 |
| GET | `/idle` | door life.rs | I | `/internal_api/idle` |
| GET | `/keep` | door life.rs, operators | I | `/internal_api/keep` |

## Video studio (:8090 HTTP, :8091 HTTPS, 127.0.0.1; glue/serve/src/video/studio/mod.rs; pages wfe/video, wfe/roll) - internal

| method | path | callers | class | replacement |
|---|---|---|---|---|
| POST | `/rpc/<method>` (unprefixed: status, generate, admission, llm.mode ...; errors with HTTP statuses) | door studio_rpc, life.rs, backplane.rs, maint.rs; roll and video pages | I | `/internal_api/rpc/<method>` (Q4) |
| any | `/engine/*` (passed to the daemon) | door life.rs, backplane.rs | I | `/internal_api/engine/...` |
| POST | `/api/upload?name=` (raw bytes) | door studio_upload | I | `/internal_api/upload?name=` |
| POST | `/api/queue/pause`, `/api/queue/clear`, `/api/join`, `/api/scene/import`, `/api/gen` | video page | I | `/internal_api/...` |
| GET | `/api/gpu`, `/api/summary`, `/api/engines`, `/api/canvases`, `/api/plan`, `/api/status`, `/api/list`, `/api/templates`, `/api/films`, `/api/join` | video page | I | `/internal_api/...` |
| GET | `/api/timeline?project=`, `/api/scene?project=`, `/api/clip?label=`, `/api/job/{name}` | video page | I | `/internal_api/...` |
| GET | `/api/types.ts`, `/`, `/index.html`, `/roll`, `/ui/*`, `/static/*` | browsers, developers | P | - |
| GET | `/out/{file}` (mp4 with Range; `.preview.png`, `.last.png`; HLS `.live.m3u8` / `.m4s`) | the pages' players; door's `/v1/video/files` | B4 | |
| GET | `/thumb/{name}` | video page; door's `/v1/video/thumbs` | B4 | |
| GET | `/cert.pem` | browsers | B2 | |

## Video daemon (Unix socket; glue/serve/src/video/daemon.rs) - internal

`GET /engine/status`, `GET /engine/gpus`, `GET /engine/jobs`, `GET /engine/jobs/{id}`, `POST /engine/jobs`,
`POST /engine/jobs/{id}/cancel`, `POST /engine/jobs/{id}/remove`, `POST /engine/keep`, `POST /engine/unload`,
`POST /engine/shutdown`. Callers: the studio (runner.rs, library.rs, mod.rs), the door through the studio (life.rs,
backplane.rs), the CLI (video/client.rs, plan.rs, service.rs). Class I: `/internal_api/engine/...` (Q3).

## Callers that change with the routes

Door: api.rs relay paths (`/v1/ocr`, `/v1/images/*`, `/v1/videos/*`, `/v1/audio/*`, `/v1/model3d/*`,
`/api/info|progress|history`, `/server/requests`, the studio's `/rpc/<m>`, `/api/upload?name=`), control.rs
(`/v1/videos/depth`), jobs.rs (`/api/progress`, `/api/cancel`, the file-URL parsing), life.rs (`/engine/*`, `/idle`,
`/keep`, `/server/requests`, `/api/info|progress`, `/v1/models`), backplane.rs (`/engine/keep`, the studio's
`/rpc/*`), maint.rs (the studio's `/rpc/queue.*`); describe.rs (`/v1/ocr`); the CLI's served.rs, modelbench.rs,
drives.rs, client.rs, bench.rs, service.rs, video/{client,plan,service}.rs; the pages wfe/{image,audio,model3d,ocr,
video,roll}/src/api.ts and wfe/audio/src/converse.ts; the tests glue/serve/tests/{front_door,backplane}.rs,
cli/nextsycl/tests/two_clips.rs, tests/api/*.py.

## The public file replacement: `system.files.get`

`POST /rpc/system.files.get {"kind": "image" | "audio" | "video" | "model3d" | "voice", "name": "<file>",
"offset"?: bytes, "length"?: bytes}` - the names `system.files.stat` takes (the last part of an answer's URL; an
upload's `up_...` too).

How the bytes travel: **the answer's body is the file itself**, HTTP 200, `Content-Type` the file's type,
`Content-Length`, and `X-Nextsycl-Size` / `X-Nextsycl-Sha256` (the whole file's); `offset` / `length` read a part
(a clip of hundreds of MB resumes as it did with Range). A failure is the usual envelope (`Content-Type:
application/json`, HTTP 200, `{"ok": false, "error": {...}}`), so a client branches on the content type:
`application/json` is always the envelope (a 3D settings `.json` is answered as `application/octet-stream` here).
Why not base64 in the envelope: it inflates the bytes by a third and has a client hold a whole clip as text; the
platform already downloads raw bytes from the link routes, so only its request changes. `"encoding": "base64"`
answers the envelope instead (`result: {name, kind, content_type, size, sha256, offset, data}`), for a transport that
carries only JSON.

## Deprecated aliases (allow-listed by name in the architecture test)

| alias | replacement | removal |
|---|---|---|
| `GET /v1/images/files/{name}` | `system.files.get {kind: "image", name}` | R1 |
| `GET /v1/audio/files/{name}` | `system.files.get {kind: "audio", name}` | R1 |
| `GET /v1/video/files/{name}` | `system.files.get {kind: "video", name, offset, length}` | R1 |
| `GET /v1/video/thumbs/{name}` | `system.files.get {kind: "video", name: "<clip>.webp"}` | R1 |
| `GET /v1/model3d/files/{name}` | `system.files.get {kind: "model3d", name}` | R1 |
| `GET /v1/audio/voices/{name}` | `system.files.get {kind: "voice", name}` | R1 |

R1: once the brainiac-nvidia platform downloads only through `system.files.get` (its owner confirms, and the door's
log shows no hit on these paths for 14 days): delete the six routes from home/api.rs and their openapi entries, and
their names from the architecture test's deprecated list.

## Borderline cases

- **B1 `/health`** (door, image, audio, 3D, chat server): a liveness probe, no standard behind it. Recommend: the
  door's goes (the CLI probes `POST /rpc/system.ping`: even an unauthorised envelope proves the door is up); the
  engine servers' and the chat server's become `GET /internal_api/health` (the studio's chat modes keep probing; an
  old `/health` in a nextsycl-managed mode is read as the new path).
- **B2 `/cert.pem`** (door, studio): the self-signed certificate a browser downloads once to trust the HTTPS port: a
  page asset. Recommend: keep, class P.
- **B3 `/open/<id>/<sub>`**: the door's proxy serving a model's page (and the page's calls) to another machine; the id
  is the page's address. Recommend: keep as a page route; the calls it forwards land on the server's
  `/internal_api/...`. It checks no token, as now - say if that should change.
- **B4 the studio's `/out/{file}` and `/thumb/{name}`**: media for `<video>` / `<img>`: an mp4 with HTTP Range for
  seeking, and HLS (RFC 8216, a playlist and segments fetched by GET path) for the live film; a POST cannot feed a
  `<video>` element. Recommend: internal, moved to `/internal_api/out/` and `/internal_api/thumb/`.
- **B5 the switcher's image passthrough**: Open WebUI uses `/v1/images/generations` (and edits); the
  `/v1/images/files/{name}` links in its answers are the image server's. Recommend: pass on only the two OpenAI
  routes, and answer Open WebUI's pictures as `b64_json` so no file link is needed.
- **B6 the page calls under `/open/<id>/`** (`api/voices/enroll`, `api/describe*`, and every engine page's own
  `api/*`, `v1/...`): page-to-own-server calls. With Q1 = internal they become `internal_api/...` relative paths.
- **B7 the CLI on the site's `/api/action`, `/api/state`**: the reserved namespace used by a non-page client.
  Recommend: `/internal_api/action` and `/internal_api/state` on the door for same-box callers (no token, as
  `/chat/held`), the page keeping `/api/*`.

## Open questions (to the user, 2026-12-01)

- Q1: the engine servers' debug pages' `api/*` - internal (`/internal_api/`) even though another machine reaches
  them through `/open/<id>/`?
- Q2: the engine servers' and chat server's OpenAI-shaped routes (`/v1/images/generations`, `/v1/audio/speech`,
  `/v1/chat/completions`, `/v1/realtime`, `/v1/models` on 127.0.0.1): keep `/v1` (a standard, the door forwards the
  public request unchanged), or `/internal_api/v1/...`?
- Q3: the daemon's Unix-socket `/engine/*` -> `/internal_api/engine/*`?
- Q4: the studio's own `/rpc/<method>` (unprefixed names, HTTP error statuses): `/internal_api/rpc/<method>`, or make it
  real /rpc (`/rpc/video.<method>`, HTTP 200 envelopes)?
