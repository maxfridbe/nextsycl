# Host services

[← nextsycl](../README.md)

Three small services sit beside the model servers, all in the program (no Python on the serving path):

```sh
nextsycl serve [--port 8000] [--https-port 8443] [--host 0.0.0.0] [--serve-host 0.0.0.0] [--idle-minutes 10]
nextsycl switch [--port 8001] [--upstream 127.0.0.1:8085] [--studio http://127.0.0.1:8090/internal_api/studio/llm.mode] [--alias OLD=NEW]...
                [--images 127.0.0.1:8086]
nextsycl gpustat [--out /run/gpustat.json] [--interval 3] [--pci ADDR] [--once]     # as root
```

- **`serve`** (:8000, HTTPS :8443, `docs/host/nextsycl-serve.service.example`): the front door.
  - **HTTPS** (`--https-port`, `NS_SERVE_HTTPS_PORT`; 8443 by default, 0: off): the same routes as :8000 on TLS - the pages,
    /rpc and /v1, streamed answers, the /v1/realtime WebSocket, /open/... - for a browser on another machine, which
    gives the microphone only to an https page (or localhost). Plain HTTP stays as it was, no redirect. The
    certificate is self-signed (rcgen; TLS by rustls with the ring provider), kept in `tls/cert.pem` + `tls/key.pem`
    (0600) beside serve.json (`/var/lib/nextsycl/tls/` with the example unit), and reused: it is made again only when
    missing, unreadable, within 30 days of its end (it lasts 10 years) or no longer naming this host - localhost,
    127.0.0.1, ::1, the hostname and its FQDN, the tailnet name (`tailscale status`), every interface address (IPv6
    link-local aside). `GET /cert.pem` on either port hands it out (application/x-pem-file): trust it once in the
    browser or the system (a new one means trusting again; the log says when one is made). Answers that link files
    say https over HTTPS. HTTPS that cannot start (the port taken) is said in the log and left out; :8000 serves
    regardless. This-box-only routes (`/internal_api/chat/held`, `/internal_api/video/blocked`) judge an HTTPS client by its TCP address as
    on :8000 (`glue/serve/src/tls.rs`: the session is decrypted onto an anonymous socket pair, the connection keeps
    the accepted socket's peer address; no header counts). The chat page's redirect (`/open/<chat model>`) still
    names Open WebUI's own http port: it is a server of its own.
  - **The page**: every GPU's memory by process, and below it, hatched, what the enabled models are vouched for (as
    seen while they ran, else an estimate from their files; chat models and video engines count once a card - one
    runs at a time - and an overbooked card is flagged: whichever loads first holds it). Every registered model by
    kind: enable it on its GPU(s), pin it, disable it, its page. There is no start or load: requests load a model and
    idle or a need for room unloads it (`system.load` and a plain `system.unload` remain for tools). The page's only
    stop is the × on a card's line for a served copy: a force unload of an idle model (`system.unload {model,
    force_when_idle: true, gpu}`), refused while the model answers a request, runs a job or loads (409 `busy`,
    retryable - nothing is stopped mid-work); idle, that card's copy goes at once, over its pin (unpinned: the answer
    says `unpinned`) and its hold (`hold_ended`). A process of the same file that is not a served copy - a bench or
    run under the GPU lock - has a line of its own and no ×.
  - **The scheduler is a crate:** the decisions below - placement, room, pins and holds, concurrency profiles, ETAs, the waits - are
    `crates/scheduler` (`backplane-scheduler`, nextcuda's, copied with its patches listed in its CHANGELOG.md), driven over `Sched` in `home/life.rs`. A
    model card's `concurrency` and `coexistence` (model-cards/README.md; absent: one copy, shared; bad values refused at load, naming the file) are on each
    model row, and `system.busy.engines` has one `{id, kind, copies_now, max_copies, recommended_copies, at_once, mode, status}` per enabled model, every count this backplane's (a model card's per-card figures times the cards it is enabled on, at most the kind's servers; a chat model one copy, `at_once` its requests decoded together). An exclusive
    model is alone on its card and nothing starts beside it, a picture, sound or 3D load under way included (chat too asks, but a chat model's own load shows
    only when its memory does); the video daemon's own worker is not gated by it. `nextsycl models bench <id> [--copies 1,2] [--beside <id>...] [--requests N] [--gpu N] [--write]` measures a block, under
    NS_GPU_LOCK, with the box in maintenance; only `--write` edits the card.
  - **The backplane** (the same on every box): every enabled model of every kind loads on demand, stopping only idle
    holders neither pinned nor held; nothing running is ever stopped for room. A load needs its `vram_gib` + 1.5 GiB
    free on a card, and its `ram_gib` + 4 GiB of host memory where it says one. Any `video.*` call brings a stopped
    daemon up (120 s at most). A clip that names no card keeps off a card a pin or hold has taken while another can run
    it (the daemon asks the door's `GET /internal_api/video/blocked`), and one already waiting for such a card's memory moves.
    - `system.pin` / `system.unpin {model}`: loaded now in the background (`{model, pinned: true, loading: true}`), never
      stopped for room or idleness, `pinned` in the registry, loaded again after a restart (not during maintenance or a
      GPU run). A load that fails leaves the pin set: a run on the page, tried again every 5 minutes. A video pin keeps the
      daemon and its workers once loaded; weights load with the first clip. Unpin clears the flag only. `system.unload`
      remains a tool's say, also on a pinned model (the pin brings it back); with `force_when_idle: true` it is
      refused while the model works (409 `busy`, retryable) and, idle, unpins it and ends its hold first, so it stays
      unloaded (`gpu`: that card's copy only); disabling unpins.
    - `rsvp_s` on a method that runs a model: held that long after the request ends (answered, failed or cancelled),
      clamped to `NS_MAX_RSVP_S` (86400; unset or 0: that), never shortened by a later one. 0 releases: the model goes as
      soon as it is idle, unless an earlier hold stands. The result says `rsvp_granted_s`. A clip's hold starts when it
      leaves the studio's queue. X-Keep-Up-S and `keep_up_s` are kept beside it in `holds.json` (read by the switcher;
      `/internal_api/chat/held` and the switcher's `/internal_api/keep` answer as before): they stop other kinds taking a chat model, while another
      chat model may still take a kept one, as Open WebUI's picker always could. A pinned or `rsvp_s`-held chat model gives
      way to nothing (503 `no_room`).
    - ETA: the last 100 requests per shape and per model in `history/*.jsonl` beside serve.json, clips read in from the
      studio's records so a clip's wait is known hot or cold. `eta = {wait_s, run_s, total_s, samples, basis:
      shape|model|none, spread: [low, high], shape}`: `wait_s` 0 for a loaded model with a free server, else the work ahead
      plus the model's spin-up from history, null when a part has none. `POST /rpc/system.eta {method, params, model,
      max_willing_to_wait_s}` is read-only and adds `would_accept`. Queued and running jobs carry `eta` and
      `eta_remaining_s`; `video.status` keeps its number `eta` and adds `eta_remaining_s` and `eta_estimate`.
    - **Clips**: the studio makes one clip per usable card at once. `video.generate` (with `queue` absent or true) starts at
      once on a free card, else it is queued (`queued: true`) and starts on whichever card frees first; a clip of a paused project or batch waits with them; only `queue: false`
      answers `busy`. A client sends no `queue`, a `reentrant_id`, and follows `video.status {reentrant_id}`.
      A usable card is served by the daemon, runs and waits for nothing, and no pin or hold has it (`GET /internal_api/video/blocked`).
      The studio reads that route itself every 3 s (`NS_VIDEO_DOOR`). Host memory: a further clip must leave 8 GiB of the door's
      host figure (`host_free_mb` beside `blocked`, the warm cache not counted; no door: MemAvailable) with a worker counted as 15 GiB, those still loading too; the first
      clip has no such check. `video/studio/slots.rs` decides, since a queued clip starts without passing the door.
      **A clip that needs another's output runs after it, even with a card free**: one naming an anchor (`prev`, `first`, `chain`
      with no `from`) waits for its own project's or label series' running clips, what is queued behind it in that series stays
      behind it; one naming a running clip's files waits for that clip. Unrelated clips and other series pass it. `prev` is the
      newest clip *of its project*; with nothing of its own, the newest made anywhere, and it waits for every running clip. A
      predecessor that failed for good or was cancelled drops its queued dependents (`failure.code` `dependency_failed`, by
      `video.status`) and refuses new ones (error `dependency_failed`) until it is made again: never an older clip in its place.
      Anchors are files beside the clips and a worker keeps only weights, so a chain may move to whichever card is free.
      `system.busy.video`: `slots` is
      clips possible at once now, `accepts` that one more can start, `clips` each being made; the other fields describe the
      first. `video.status`: top-level fields the first running clip, `running_clips` / `ended_clips` every clip, `slots_free`;
      `label`, `name` or `reentrant_id` ask for one clip's own. `video.cancel` names one (with two running and none named:
      `ambiguous`). Each clip's energy is its own card's (gpustat's per-card `energy_j`; older gpustat: the first card only).
    - **Re-entry before the limit**: a `video.generate` naming a clip by `reentrant_id` (running, queued or made), or the same
      prompt and seed with no other `reentrant_id` under the label of a clip *running or queued now*, is that clip (`reentered: true`) and is not
      weighed against `max_willing_to_wait_s` (`system.eta` says `would_accept`, `reentered`). A finished or failed clip's label does
      not count: a new clip may reuse it, and is new.
    - `max_willing_to_wait_s`: the limit on the time to start, replacing the default waits. A known wait over it answers
      `{"ok": false, "error": {"code": "wait_too_long", "retryable": true, "status": 503, "eta": {...},
      "max_willing_to_wait_s": N}}` at once, nothing queued or stopped. An unknown wait goes ahead and is withdrawn at
      the limit (the same error with `waited_s`), a queued job too when its updated ETA will miss it. A loaded model with a
      free server always starts.
    - `no_room` is retryable and names each card and holder, then `; pinned: X (unpin to free the room)` and `; held by
      rsvp_s: X (until its hold ends: X N s)`; a chat swap says `the chat server holds one model at a time and pinned: X
      (unpin to free the room)` or `held by rsvp_s: X (N s more)`. /rpc answers HTTP 200 with the outcome in the body; /v1
      uses the HTTP status.
  - **Model pages** through the door: an image, audio or 3D model's own page is `/open/<id>/` (the model starts if it
    is not up; every request under it, the page's API calls too, is passed to its server as `/<rest>`). Those servers
    check no token, so run the door with `--serve-host 127.0.0.1` (the example unit does): they listen on this
    machine only and another machine reaches them here. The video studio and the chat page are sent to by redirect.
  - **Enabled** models load on their first request - an API call, their page, Open WebUI through the switcher - and
    unload after `NS_IDLE_MINUTES` (10) without one (the image and music servers exit, `--idle-exit`; the switcher
    sets the chat mode to none; the video daemon's workers let their card go), staying enabled. A page left open does not wake its model: its polling of a server that is not up is answered 503 `asleep` (opening the page, its work or its live conversation load it). A load waits for its
    card to have the model's memory free plus 1.5 GiB (past the card the xe driver spills into host memory); idle
    work holding it is stopped for it at once (picture and sound servers without a request, the video worker while
    the studio has nothing to make, a chat model answering nothing that no `X-Keep-Up-S` keeps - never a render or a
    request), and it answers
    503 `no_room` when the room does not come free (a job waits up to 30 minutes first, saying what for; a chat
    load, like the others, 90 s). A model whose card says `ram_gib` also waits for host memory by the same rule:
    MemAvailable, less the warm cache of a running model that says `ram_cache_gib` (the kernel counts that cache as
    available, and the model will fill it again), must leave `ram_gib` plus 4 GiB. Idle holders go for it, kept or
    working ones stay; a model without `ram_gib` skips the check. A video job waiting on any card, shared or not,
    gets the room rule too: idle chat on that card goes (however it was started), a kept or answering one stays and
    `video.status` says `waiting_for` until the 30-minute limit fails the job with `no_room`. On the shared GPU the
    daemon first asks the door (`GET /internal_api/chat/held`, no token, this machine only; serve starts it with `--door`): a held
    chat model is not told to stop and its mode is not saved, so nothing reloads after the job, which waits as above; a
    door that does not answer counts as held. One not held is stopped and restored as ever, and a daemon started
    by hand has no door and does the same. The lock file is taken either way; chat does not read it. **Disabled**: unloaded, gone
    from Open WebUI's list and from the API.
    The registry's `enabled` and `gpus` are the state (`nextsycl models enable|disable` agree); the enabled video
    models are the video daemon's engines (serve starts, restarts and stops it).
  - **The API**, behind `Authorization: Bearer <token>` (`NS_API_TOKEN`, else one made and kept in `serve.json`
    beside the registry; the page's API tab shows it): `POST /rpc/<kind>.<method>` - H3's rules: POST only, fixed
    routes, every variable in the JSON body, no path variables or query strings, `{"ok": true, "result": ...}` /
    `{"ok": false, "error": {"code", "message", "retryable", "status", "method", "field"}}` - **the body says
    everything**: branch on `error.code`, retry when `retryable`, `field` names the request key at fault, `status` is
    the code's number by convention. **Every /rpc answer is HTTP 200, errors too** (401, an unknown method, a body
    too large to read), so another transport can carry the same envelope; only the OpenAI routes and the files use
    HTTP statuses. An unreadable request (not POST, a query string, not a JSON object, over 256 MiB) is
    wrapped the same way (`invalid_request`, `request_too_large`); the studio's codes are kept for video (`busy`,
    `not_running` ...) and a failed job's `error` is the same object. `no_room` (503: the model's cards are held by
    other models now) is retryable; `conflict` (409: disabled, none enabled) is not - for `system` (state, busy, version, files.stat, files.delete, models, enable, disable, load, unload),
    `llm` (chat, models), `image` (generate, edit, status, jobs, cancel, queue.*, upload, canvases.list, info, progress,
    history), `audio` (generate, speak, status, jobs, cancel, queue.*, upload, voices.*, info, progress, history), `video` (the studio's: generate, status, wait, cancel {label}, queue.* - move and remove by label,
    generate's priority - jobs.*, timeline, upload ...), each kind with
    `describePromptGuideMD {model}`; and the OpenAI-compatible `/v1/models`, `/v1/chat/completions`,
    `/v1/images/generations|edits`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/realtime`. A file an answer links is read with `system.files.get {kind, name, offset}` (base64 in the envelope, 16 MiB a chunk); the link routes (`/v1/<kind>/files/<name>`, `/v1/video/thumbs/<clip>.webp`, `/v1/audio/voices/<name>`) are deprecated aliases until the platform switches (docs/api-standard.md). Every other route of the box is internal, under `/internal_api/` (docs/api-standard.md lists them all). `GET /openapi.yml` describes the
    kinds that have an enabled model (enabling one adds its methods): every body key with its limits and names (the
    video engines as the daemon lists them), each answer's shape (glue/serve/src/home/spec.rs), each method's errors,
    and the video label convention ("Series NN/MM: text"); the API tab lists them with a curl each. The document
    needs no token and carries none (the page's copy fills it in).
    Pictures, songs and speech run as **jobs** (glue/serve/src/home/jobs.rs, kept in jobs.json beside serve.json):
    a label, `<kind>.status {label}`, `<kind>.cancel {label}` (the servers stop that request only, between steps),
    `wait: false` to answer at once; the call can drop and the job goes on, and a restart runs unfinished ones again.
    `reentrant_id` on every generate (video's too) makes a submit idempotent (a done image, audio or 3D job whose file
    was deleted, or written again since, is made again). A kind makes as many jobs at once as
    it has servers; the rest wait in a queue as video's (`priority`, `held`, `project`, `batch`, `queue: false`;
    `<kind>.queue.list|move|pause|resume`), and `stage` / `waiting_for` say what a job waits for. `system.busy` says where work runs
    (slots: two image and audio servers, the video daemon's cards; `video.slots`: clips possible at once now) and each card's share; `system.version` lists the
    features by name; `system.files.stat|delete` give a file's bytes and SHA-256 or remove it (a clip with every
    file of it). video.generate also takes `frames` (exactly 17k + 5), a `chain` object (context_frames, sound,
    still, color_reanchor) and answers frames, seconds and the keys it `ignored` (negative_prompt: H3 runs at cfg 1).
    **API changes, 2026-10-15** (each also in `system.version`'s features):
    - Job requests are **checked when submitted** (glue/serve/src/home/precheck.rs): steps a few-step model does not
      run, size, sampler, cfg without a negative prompt, pictures that do not decode or pass 40 MP, a speech voice or
      language the model does not have (read from its config, loaded or not), a `continue_from` that is not here - a
      400 at once even with `wait: false`, not a failed job later.
    - `image.info` answers `steps` (`locked`, `allowed`: turbo runs only 6) and the limits (8 pictures, 40 MP each,
      256 MiB a request) without the model loaded.
    - `image.edit` `strength` (0.05-1): the denoise starts from the first picture noised that far (ComfyUI's denoise:
      the last steps of a round(steps / strength) run; a few-step model starts at strength itself). `reference:
      false` makes it a plain img2img (the pictures do not condition the model); `image.generate` takes `image` (an
      init picture) with `strength` for the same.
    - `audio.speak` `continue_from` (a speech file made here): its last sentences (up to 15 s, cut at a pause) are
      the in-context reference after the voice's sample, so the voice and its pace carry on between a book's chunks.
    - `<kind>.status` / `<kind>.cancel` find a job by `label` or, when that is absent or empty, `reentrant_id`;
      cancelling an ended job answers `already_ended` with its state, and not-found names what it looked up.
    - `system.busy.parallel`: how many jobs of each image / audio model run at once (one per card it is enabled on).
    - `video.status`: `preview` (a PNG of the shot so far after every step, from a fitted latent-to-RGB map),
      `failure` {code, retryable, message, hint} beside the text `error`, and `gpu`; `video.engines.list` inputs list
      the `ignored` keys.
    **API changes, 2026-10-15 (2), api 3** - for a client that also drives another engine box (nextcuda):
    - **/rpc errors are HTTP 200** with the envelope (before: the HTTP status mirrored `error.status`); a client
      reads `ok` and `error.code`. The OpenAI routes and file routes keep real statuses.
    - Image and audio results name their run details **`run`** (was `nextsycl`; the /v1 routes keep `nextsycl`).
    - `system.models` gives each model `capabilities` (neutral words: chat, tools, generate, edit, img2img, few_step,
      ocr, song, speech, clone, voice_design, text_to_video, reference_images ...) and the `methods` that take it.
    - `system.cards`: one neutral list of the GPUs (memory total / used / free, load, power, temperature, the models
      and processes on each, what the enabled models are counted for).
    - **`<kind>.status` answers one job** (label or reentrant_id needed); **`<kind>.jobs`** is the list (running,
      queued in run order, the last ended; `limit`, `project`).
    - **A queue for image and audio jobs**: as many run at once as the kind has servers (two); `priority`, `held`,
      `project`, `batch` and `queue` (false: 409 `busy`, retryable, when it would not start now) on submit;
      `<kind>.queue.list|move|pause|resume`; a waiting job is cancelled at once.
    - Jobs say **`stage`** (queued, held, starting, waiting, loading, running, then how they ended) and
      **`waiting_for`** in words (the jobs ahead, the model loading on GPU n, a card's room and who holds it, the
      job its server finishes first), plus `position`, `priority`, `project`, `batch`.
    - **Idle models make room at once** for a job that needs it (see the load rule above), and a job runs on the
      first of its cards that has (or can be given) the room; a job waits for room up to 30 minutes instead of
      failing after 90 s.
    - **Chat keep-up**: a chat request may send `X-Keep-Up-S: <seconds>` (/v1/chat/completions, through the front
      door or the switcher; empty or not a number = 300) or `keep_up_s` (llm.chat): the model is kept that long after
      the answer, and nothing stops it for room meanwhile. Without it the model may be preempted as soon as it is idle.
      Open WebUI sends it from its connection's headers (Admin Settings > Connections > the switcher's connection >
      Headers: `{"X-Keep-Up-S": "300"}`); the switcher's `GET /keep` lists what is kept.
    - **`llm.chat` answers 503 `no_room`** (retryable) like the other kinds when a chat model must load and its
      cards stay held, instead of a 15-minute timeout or a spill.
    - **Blobs, 2026-12-07 (docs/api/blob.md)**: four methods, all POST (no other verb under /rpc): `blob.upload` takes a file's raw
      bytes (`Content-Type` its type, `X-Blob-Name` optional) and answers HTTP 200 with its id in `X-Blob-Id` and the envelope (the id
      is the XXH3-128 hash of the bytes; `new: false` when the store had them); `blob.download {id, offset?, length?}` answers the
      raw bytes (`X-Blob-Id`, `X-Blob-Size`, `X-Blob-Offset`; a failure is the envelope as JSON, no `X-Blob-Id`); `blob.stat {id}`
      says `exists`; `blob.delete {id}`. Every request field that took base64,
      a data: URL or `upload:<name>` takes `blob:<id>` (or the bare id); every answer's `data[]` item that links a made file
      carries `id`; `response_format: "blob"` asks for ids only. Errors are the usual envelope (HTTP 200).
      `url` / `b64_json` / `wav` answers and the base64 `<kind>.upload` are deprecated.
    - **Uploads** (deprecated for blobs): `image.upload` / `audio.upload {name, data}` keep a picture or recording once (audio as WAV);
      `image`, `images`, `ref_audio` and voices.add's `sample` then take `upload:<name>`. `system.files.stat|delete`
      take their names.
    - Saved voices take an **`owner`** (voices.add / voices.design; voices.list filters by it; replacing or removing
      an owned voice must name it) and voices.list says whether each is **`ready`** and which enabled models speak it.
    - `continue_from` naming a file that is not here is 404 `not_found` (field continue_from), as the spec now says,
      the same as video's missing files and missing uploads.
    **API change, 2026-11-18: loaded X ago, last request Y ago** (nextcuda's fields, the same shapes; the page shows
    them under each loaded model). Times are UTC Unix seconds (float), ages whole seconds as of the answer, every
    field nullable (glue/serve/src/home/timing.rs):
    - Every row of `system.models` and `system.state` `models[]`: `loaded_at` (its longest-loaded copy: the earliest),
      `last_request_at` (the latest moment a request was on any copy: now while one runs, else when the last ended;
      null: none since the load), `loaded_s_ago`, `idle_s` (the smallest: 0 while a request runs), `unload_in_s` (the
      soonest idle unload, counted from the last request, else from the load; null when pinned, held, busy, or idle
      unload is off) and `instances[]`, one per loaded copy (empty: not loaded): `{gpu, gpus?, port, busy, loaded_at,
      last_request_at, loaded_s_ago, idle_s, unload_in_s}` (`gpus` a copy spanning cards; `port` null for a video
      engine, which is the daemon's).
    - `system.state` `cards[].vouched[]` and `system.busy` `slots[]`: `loaded_at`, `last_request_at`, `loaded_s_ago`
      and `idle_s` for the copy on that card / in that slot (null: none).
    - A request is anything that uses the copy: an RPC or OpenAI call sent on to its server, its page through
      `/open/<id>` (opened, or a POST - not the page's polling or files), a `/v1/realtime` session (busy while it
      lasts), chat through the switcher or the door (the chat server's own requests), a clip on the video daemon.
      `system.load`, the door's keep-alive touches for pins and holds, and health probes are not.
    - Where they come from: an image, audio or 3D server's `/internal_api/info` says `loaded_at` and its idle exit
      (`idle_exit_s`, `idle_since`); the door counts the requests it sends on (a door restarted knows none until the
      next); the chat server's `/internal_api/server/requests` says `loaded_at` and `last_request_at`; the switcher's `GET /internal_api/idle`
      its idle unload's clock (without a switcher, the door's own `idle_minutes`); the video daemon's
      `/internal_api/engine/status` each card's `loaded_at`, `last_request_at` and `unload_in_seconds`.
    `/api/...` is the page's own.
  - **The settings** (the Config tab; `system.config`, `system.configSet {set: {NAME: value | null}} | {text}`,
    `system.restart {service}`): `nextsycl.conf` as every setting the program reads - what it does, its default,
    what reads it - or as the file itself. A save keeps the file's comments and order, keeps a copy
    (`nextsycl.conf.bak-<time>`, the last 10), and lists what has to restart to see the change, a button each (this
    page, the switcher, the studio, the video daemon, the image and music servers, the chat model). A setting in a
    service's environment wins over the file and is marked.
  - **Maintenance mode** (`nextsycl maintenance on --message TEXT --eta MINUTES [--unload]` / `off` / `status`, the
    page's Maintenance button, `system.maintenance {on, message, eta_s, unload}`): the box set aside for development
    while callers are told. What would start work - `llm.chat`, image / audio / video generation, edits, speech,
    `system.load` / `enable`, the OpenAI POST routes - is refused with error code `maintenance` (503, retryable,
    `retry_after_s`, the notice in `error.maintenance`; `/v1` answers HTTP 503 with `Retry-After`). Status, listings,
    cancels and guides answer as always, and `system.busy` / `version` / `state` carry the notice. Queued image and
    audio jobs wait (stage `maintenance`); the video queue is held by a named hold, `maintenance`, that only maintenance's end lifts (a person's pause, or a
    GPU run's `gpu run` hold, stays as it was; `queue.resume` with no scope lifts every hold);
    running work finishes; `--unload` unloads the models not answering. Open WebUI's chats are answered with the
    notice by the switcher (it reads `maintenance.json` beside the registry). Turning it on prints a bypass key:
    requests with `X-Maintenance-Bypass: <key>` go through, so a developer can test through :8000 meanwhile.
  - **Restart when idle / drain and shutdown** (deploys; `nextsycl serve restart-when-idle [--cancel]` and
    `nextsycl serve drain-and-shutdown [--cancel]`, `system.restart_when_idle` / `system.drain_and_shutdown {cancel}`):
    serve ends itself (exit 0; the unit's `Restart=always` starts it on the new `dist/nextsycl`) once `system.busy`
    has said idle on two looks in a row (every 2 s, and when a job ends), so a deployer runs `./build.sh all`, asks, and
    does not wait. The first leaves the box open (new work is taken; it ends at the first gap); the second refuses new
    work from the call - what maintenance refuses, with code `draining` (503, retryable, `retry_after_s` 60; `/v1`
    HTTP 503 + `Retry-After`) - while what runs, and jobs already queued, finish. `system.busy` and `system.state`
    show `restart_pending` and `draining`; `cancel` lifts either. The servers serve started stay up, as with
    `system.restart serve`.

  ![nextsycl serve: the GPUs, the models](screenshots/home-desktop.webp)
  ![nextsycl serve: the API tab](screenshots/home-api.webp)
  ![nextsycl serve: the settings](screenshots/home-config.webp)

- **`switch`**: one OpenAI endpoint for a chat front end over the one model server that runs at a time. It lists the
  registry's enabled chat models (read on every request); a request naming another model asks the video studio to
  swap (`llm.mode`: it knows when a render holds a card), waits until the server answers as that model, and passes the
  request through, streamed answers included. The loaded model is not swapped out while it answers or within 90 s of
  its last request (that request gets a 409 naming it). Per entry: `tools: false` drops tool definitions, `tasks:
  false` declines a front end's background tasks. `--alias` keeps old model ids working. `--images`: the images API
  (`/v1/images/...`) goes to the image server and its model is listed while it runs - one base URL for chat and
  pictures. In maintenance mode it answers chat requests with the notice (503, `Retry-After`) and loads nothing.
- **`gpustat`**: the card's telemetry every few seconds into a JSON file the pages read: VRAM used (the DRM clients'
  `drm-resident-vram0` in /proc/*/fdinfo - root only) and total, busy %, power over a 15 s window, the power cap,
  temperatures, fan, the PCIe link it trained at and what the card and slot could do.

Example units: `docs/host/*.service.example`.
