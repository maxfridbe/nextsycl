# Environment variables

Every environment variable nextsycl reads - the program, the servers, the engines, the kernels, the build. One row
each: its default (what happens when it is unset), what it does, what reads it (`cli`, `serve`, `switch`, `studio`,
an engine as `llm <arch>` / `image <arch>` / `audio <arch>` / `video <arch>`, `kernels:<lib>`, `build`).
`cli/nextsycl/tests/architecture.rs` checks that every name the code reads is here.

- **nextsycl.conf or the environment.** The program's settings (`cfg.get`) are read from the environment, then
  `nextsycl.conf` beside the repository (`dist/../nextsycl.conf`, the file `nextsycl serve`'s Config tab edits),
  then `~/.config/nextsycl.conf`: the first that has the name wins - the environment over the files. An empty value
  counts as unset. The engine and kernel variables are read with getenv where they run (in the container): set them
  in the file - the program forwards `NS_QW_*`, `NS_DS2_*`, `NS_QI_*`, `NS_MM3_*`, `NS_Q3T_*`, `NS_VCP_*`, `NS_M3D_*`, `NSD_*` and `H3_*` to
  the engine's container - or with `--opt-NAME`.
- **`--opt-NAME VALUE`** sets an engine's declared variable for one command (README "Engine options"; `nextsycl
  <kind> engines` lists them). Rows with `(--opt-NAME)` are those.
- **Debug:** and **Experiment:** mark switches for measuring and A/B runs, not for serving.

## Runtime and paths

Where the program, its libraries, its models and its sockets are.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NEXTSYCL_LIB` | the library beside the executable, else dist/ of the working directory | the kind's kernel library to load (a `libnextsycl-<kind>.so` path) | runtime (every kind) |
| `NS_CONTAINER_PREFIX` | (none) | a prefix for the image, audio, 3D and video servers' container names (`nextsycl-audio`, `nextsycl-video` ...), environment only: a second front door or video studio on the box (a build copy's test beside production) starts, finds and stops its own servers, never the other's (the studio's ffmpeg-in-the-daemon too) | cli (image, audio, model3d, video start / stop / ps / logs), studio |
| `NS_CONTAINER_ENGINE` | podman, else docker (whichever is on PATH) | the container program | cli (llm, image, audio, video start) |
| `NS_DIST` | the program's own directory | dist/: where the program, the kernel libraries and wfe/ are looked for; nextsycl.conf is read from its parent | cli, serve |
| `NS_IMAGE` | localhost/nextsycl-build (`./build.sh image`) | the container image with the oneAPI runtime the servers run in; build.sh builds in it too | cli (llm, image, audio, video start), build (build.sh) |
| `NS_IN_IMAGE` | unset | set inside the image when the program re-runs a GPU command there (a host without oneAPI: `gpus`, `llm generate`, the selftests ...); set, the command runs in this process | cli |
| `NS_MODELS` | none (llm start fails: set it) | host directory with the model files, mounted as /models in the containers; `models pull` puts files there | cli (llm, image, audio, video start; models pull) |
| `NS_MODEL_DIRS` | none | more models folders, one a drive, comma-separated: a model moved to that drive (`system.move`, `nextsycl models move`) goes there, else to `<mount>/nextsycl-models`; NS_MODELS is the first models folder | serve (drives), cli (drives, models move) |
| `NS_MOUNTS` | none | more read-only mounts for the chat server's container, `host:inside[,...]` (another model folder, a draft layer, a profile) | cli (llm start) |
| `NS_SILO` | silos on | 0: no model silo, every model on the shared kernels (the A/B for a silo) | runtime (every kind) |
| `NS_SILO_NAME` | the architecture's own | another silo of the engine's ABI to load (dist/silo/libnextsycl-<name>.so) - a model card's `silo.name` | runtime (every kind) |
| `NS_SILO_REQUIRED` | 0 | 1: refuse to load when the silo is not built (no fall back to the shared kernels) - a model card's `silo.required` | runtime (every kind) |
| `NS_SILO_DIR` | silo/ beside the kind's kernel library | directory holding the silos (`libnextsycl-<arch>.so`) | runtime (every kind) |
| `NS_SILO_VARIANT` | by the card | a silo variant (`kernels/<kind>/<arch>/silo/variants/<name>`, built as dist/silo/libnextsycl-<arch>@<name>.so with its manifest beside it) on every GPU, or `none`: the default silo's ops alone. Unset: each GPU takes the variant its manifest's `match` rule fits (an engine that binds per GPU), or the one every GPU of the process fits - a model card's `silo.variant`. The variant chosen also brings its manifest's `settings` (engine options) as the engine's defaults, below a model card's settings, `--opt` and the environment | runtime (every kind) |
| `NS_SOCKET_DIR` | $XDG_RUNTIME_DIR/nextsycl (serve's pid and marker files: /tmp) | where the control sockets live (mounted into the containers) | cli, serve, llm, video, studio |

## Front door and services

`nextsycl serve` (:8000), `nextsycl switch` and the servers' web access (README "Host services").

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_API_TOKEN` | made once, kept in serve.json beside the registry | the front door API's bearer token; `audio voices design` uses it to call the front door | serve, cli (audio) |
| `NS_AUDIO_PORT` | 8087 | the audio server's port, as the front door reaches it | serve |
| `NS_AUDIO_PORT2` | 8097 | the second audio server's port (`audio start --slot 1`): a model enabled on two cards runs on both while its work keeps the first busy; 0: one server | serve |
| `NS_MODEL3D_PORT` | 8088 | the 3D server's port, as the front door reaches it | serve |
| `NS_MODEL3D_PORT2` | 8098 | the second 3D server's port (`model3d start --slot 1`), as `NS_AUDIO_PORT2` | serve |
| `NS_SPEECH_NORMALIZE` | 1 | 0: speech's text as sent (by default math and code symbols are said as words - √ "square root of", = "equals", d_k "d sub k" - and markdown's marks dropped; a request's `normalize: false` too) | serve (audio) |
| `NS_AUTO_PULL` | 0 | 1: a request naming a model a card offers that is not downloaded starts its download (`system.models.pull`) and waits for it, a job saying `downloading <model>: N%`; 0: it is refused 409 `model_not_downloaded` (error.model, bytes, fits, pull). Read on every request, so the page's checkbox needs no restart | serve |
| `NS_CHAT_UI_PORT` | 8080 | Open WebUI's port (the page's link) | serve |
| `NS_CORS` | loopback origins only | more web origins that may call the servers from a browser, comma-separated (`*`: any) | cli (llm, image, audio start) |
| `NS_GPU_LOCK` | /tmp/ds2run.lock | the lock file (flock) GPU work the front door does not manage holds while it runs - tests, benchmarks, builds: while it is held no model loads (requests get the retryable error `cards_taken`, 503, retry_after_s; /v1 Retry-After), image / audio / 3D jobs wait, the video queue pauses, the switcher swaps in no chat model. A run that names its cards in the side file `<lock>.cards` (`{"pid": <holder pid>, "gpus": [1]}`, /tmp/ds2run.cards) takes only those: the other cards keep serving (protocol: [architecture.md](architecture.md#the-gpu-run-lock)). `off`: none | serve, switch |
| `NS_BENCH_LOCKED` | - | set to 1 by `nextsycl models bench` when it re-runs itself under the run lock (flock on NS_GPU_LOCK); not for setting by hand | models bench |
| `NS_MAX_RSVP_S` | 86400 | the longest hold a request's `rsvp_s` (or X-Keep-Up-S, `keep_up_s`) may ask for, in seconds; more is clamped to it. Read on every grant | serve |
| `NS_IDLE_MINUTES` | 10 | an enabled model unloads after this long without a request (0: never); the switcher uses the same unless --idle-minutes | serve, switch |
| `NS_IMAGE_PORT` | 8086 | the image server's port, as the front door reaches it | serve |
| `NS_IMAGE_PORT2` | 8096 | the second image server's port (`image start --slot 1`), as `NS_AUDIO_PORT2` | serve |
| `NS_PORT` | 8085 | the chat server's port (also the url the registry gives chat entries) | cli (llm start), serve, switch |
| `NS_PLATFORM_DIR` | ../vibe-creative-platform | the platform checkout the vendored rpcgen is compared with (a test: the copy is behind the platform's rpcgen; no checkout, nothing compared) | glue/serve (test) |
| `NS_SERVE_PORT` | 8000 | the front door's port; `audio voices design` calls it there | serve, cli (audio) |
| `NS_SERVE_HTTPS_PORT` | 8443 | the front door's HTTPS port beside the plain one (`--https-port` wins; 0: no HTTPS): the same routes, a self-signed certificate kept in `tls/` beside serve.json, `GET /cert.pem` on both ports (docs/host-services.md "HTTPS") | serve |
| `OWUI_TOKEN` | a sign-in (works as is with WEBUI_AUTH=False) | Open WebUI's admin token for `glue/openwebui/install.sh` (it installs the pp / tg speed filter) | glue (openwebui install) |
| `NS_SWITCH_PORT` | 8001 | the model switcher's port, as the front door reaches it (the switcher itself listens on --port, 8001) | serve |

## Model registry and catalog

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_MODEL_CARDS` | dist/model-cards, else dist/../model-cards | the model cards' directory (`<kind>/<id>.yml`): what `models search` and `pull` offer, the prompt guides | cli (models search, pull), serve |
| `NS_REGISTRY` | ~/.config/nextsycl/models.json | the model registry (`nextsycl models`) | cli, serve, switch, studio, llm, image, audio, video |
| `NS_ARCHIVE` | archive.json beside `NS_REGISTRY` | the archived models' record: files moved off this box (`nextsycl models archive`; docs/registry.md, Archived models) - an archived card shows as such on the page and in `models search` | cli (models), serve |
| `NS_STUDIO_MODES` | none (no sync) | the H3 studio's llm-modes file: each registry change rewrites its nextsycl modes (one a model) | cli (models), serve |

## llm engines

### Every engine's KV caches

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_KV_QUANT` | the engine's (exact where it has none) | The attention caches as TurboQuant rows (docs/kv-quant.md; crates/kvquant): `off` (also `0`, `none`, `exact`: the engine's exact half caches, bit for bit as before - over any default), `tq<N>` (keys and values N bits a coordinate), `k<N>v<M>`, either with `i<L>` (an engine's auxiliary keys, a DSA indexer's, at L bits; else exact); N, M, L each 2, 3, 4, 5, 6 or 8; unset or `default`: the engine's own default (set only where its gate passed; a card may set its own). Adopted by: nemochonk (default exact), inkling2 (default `tq6` on its full-attention slots, slot 5 exact: NS_INK2_KV_EXACT), museglimmer (default `tq8`, the user's decision), glm5next (default `tq8` on its MLA latents, the user's decision; `off` = the q8 / fp16 latents NS_KV picks; `i<L>` passes the indexer's pooled keys through a row's round trip, still float32; per-layer widths NS_GLM_KV_LAYERS) (--opt-kv-quant) | llm nemochonk, inkling2, museglimmer, glm5next (crates/kvquant) |

### The chat server: `nextsycl llm start`

Settings the program turns into the chat server's flags and container; a registry entry's own values win.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_CACHE_DIR` | ~/.cache/nextsycl/prompts | where prompt-cache checkpoints go when pushed out of host memory (mounted as /cache) | cli (llm start) |
| `NS_CACHE_DISK_GIB` | 32 | the prompt cache's disk budget (0: no disk tier) | cli (llm start) |
| `NS_CACHE_TTL_HOURS` | 24 | how long disk checkpoints are kept | cli (llm start) |
| `NS_CTX` | 65536 | tokens of context a session, or one a session: 262144,32768 (--ctx) | cli (llm start) |
| `NS_EFFORT` | low | default reasoning effort (--effort) for requests that name none; a model's registry entry (its card's env) may set its own | cli (llm start) |
| `NS_GPUS` | all | the chat server's GPUs when the command and the model do not say ("0 1" or "0,1") | cli (llm start) |
| `NS_HOST` | 127.0.0.1 | the chat server's address (0.0.0.0: the network) (--host) | cli (llm start) |
| `NS_KEEP_REQUESTS` | 100 | ended requests kept for ps and inspect (--keep-requests) | cli (llm start) |
| `NS_MAX_TOKENS` | to the context's end | tokens a request without max_tokens may make (--max-tokens) | cli (llm start) |
| `NS_THINK_BUDGET` | none | a thinking request's tokens of thought at most: then `</think>` is its next token, forced, and it answers (a model's registry entry sets it; needs `</think>` to be one token of the vocabulary) | serve (llm server) |
| `NS_MODEL` | /models/glm53-iq2/GLM-5.3-Flash-Uncensored-IQ2-imatrix-MTP-ds4.gguf | the model file when no registry entry names one (--model) | cli (llm start) |
| `NS_NAME` | glm-5.3-flash-uncensored | the model name the chat server answers as (--name) | cli (llm start) |
| `NS_NO_MTP` | off | 1: decode without the draft block (--no-mtp) | cli (llm start) |
| `NS_PARALLEL` | 2 | requests decoded together (--parallel) | cli (llm start) |
| `NS_SERVE_TOKEN_LOG` | unset | a measurement: a file the chat server appends every committed token to (`request n token seconds`, seconds since the server started) and, as `# seconds ...` lines, each prompt read's begin and end (`read-begin R tokens slot S from F SOURCE`, `read-end R tokens seconds`), each pair round's start and end (`pair start A B`, `pair end tokens A:end B:end`), each request's end (`end R finish`), and with bounded admission each stop (`stop R ran-seconds stop-seconds steps`) or piece (`admit R from to seconds`); unset: nothing written | serve (llm server) |
| `NS_SERVE_ADMIT_MS` | unset (off) | bounded admission (speed round 10, docs/ports/deepseek41-1214.md): a prompt read while other requests decode is read as alone (the same passes, the same numbers) but its passes stop between two layers once they ran this many milliseconds since the last stop, and the decoders step `NS_SERVE_ADMIT_STEPS` rounds there - the running user waits about this long a token instead of the whole prompt read. Only with an engine that stops between layers (`Engine::yields`: deepseek41 with the exact card's plain settings; elsewhere, and with the -fast / -draft cards' settings, the old read). Off: a prompt of a chunk or less is read at once beside a decode, a longer one in three-chunk groups shared by time | serve (llm server) |
| `NS_SERVE_ADMIT_STEPS` | 1 | the decode rounds the running requests step at each bounded-admission stop | serve (llm server) |
| `NS_PROMPT_CACHE_MIB` | 4096 | host memory for the prompt cache, MiB (0: off) (--prompt-cache-mib); the checkpoint being taken counts in it (room is made first, from the engine's `checkpoint_bytes`, where it gives one: glm5next) | cli (llm start) |
| `NS_QW_*` | none | every NS_QW_ setting in nextsycl.conf or the environment is passed into the chat server's container (a registry entry's own value wins) | cli (llm start) |
| `NS_DS2_*` | none | every NS_DS2_ setting (the deepseek2 engine's) is passed into the chat server's container the same way | cli (llm start) |

### Every llm engine

The llm kind's common options (`nextsycl_llm::COMMON_OPTIONS`); what each engine makes of them differs, as noted.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_PROFILE` | off | Time the passes by section (1: GPU synced at each boundary; gpu: device timestamps, no syncs; deepseek2: 1 its decode passes, prompt its prompt passes) (--opt-profile) | llm glm5next, llm mistrallarge4 (1: synced laps by category; gpu: device timestamps per MoE layer - attention, the read-back, the host turn, the waits for file reads, the MoE half), llm qwen35 (NS_Q35_PROFILE needs gpu), llm deepseek2, llm minimaxm3, image depthanything (1: each op class of a pass), image janus-pro (gpu: its silo's kernels summed by op after each request), kernels:ns (gpu: profiling queues) |
| `NS_SPLIT` | even by layer count (glm5next); planned by free VRAM (qwen4exp, qwen35) | Layers per GPU. glm5next: A,B,... layer counts of each GPU but the last; qwen4exp, qwen35: the first layer of each GPU after the first (same for two GPUs) (--opt-split) | llm glm5next, llm qwen4exp, llm qwen35 |
| `NS_VRAM_GUARD_GIB` | glm5next: off; qwen4exp: 1.5 | VRAM (GiB) to keep free. glm5next: a prompt read stops with an error once a GPU has less free after a chunk; qwen4exp: the load plan's margin a GPU (--opt-vram-guard-gib) | llm glm5next, llm qwen4exp; cli (passes it to the container) |

### glm5next

GLM-5.3 (`llm/glm5next`, `kernels/llm/glm5next`; docs/glm5next.md).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_ARENA_MIB` | max(1 GiB, ~660 KiB a token of the prompt chunk) | MiB of each GPU's arena for the prompt path's temporaries (--opt-arena-mib) | llm glm5next |
| `NS_DECODE_DIRECT` | 0 | Experiment: 1 = decode reads host-slot experts in place instead of making them resident | llm glm5next |
| `NS_GLM_FREE_GIB` | 1.5 | VRAM (GiB) each GPU keeps free at its peak - a full prompt chunk's pass with every session held: the expert store is what is free at load less the plan (the pass's buffers, a small pass's beside decode, the arenas, the sessions' caches and states, 0.375 GiB for the runtime) and this; the big arena and the pass's buffers behind it are lent to the store between prompt chunks; the load logs the plan a GPU (docs/ports/glm53-reap50.md, VRAM kept free) | llm glm5next |
| `NS_GLM_VRAM_TRACE` | unset | 1: a line a prompt pass and GPU with the VRAM free once the pass's buffers are taken (Level Zero's count; for measuring the plan's peak) | llm glm5next |
| `NS_GLM_STANDIN` | unset | expert stand-ins or leaving cold experts out (docs/ports/glm53-reap50.md, Stand-ins): a decode pass (up to 8 rows, not the MTP block's layer) does not fetch a routed expert held only in pinned host memory (or the file) whose share of every row's routing weight is under `NS_GLM_STANDIN_SKIP`; `zero` leaves it out (its part of the routed sum lost), a FILE (`nextsycl llm standins-fit --engine glm5next`) adds its rank-k sketch instead. Unset: none of it runs (every card's numbers as before). An approximation: measure with `llm audit`. With a FILE copy drafts are off (with `zero` they run) | llm glm5next |
| `NS_GLM_STANDIN_SKIP` | 0.2 | with `NS_GLM_STANDIN`: the share bar (an expert's weight over its row's routing weights' sum) | llm glm5next |
| `NS_GLM_STANDIN_PRIO` | 0 | with a stand-in FILE: 1 = the share is w^2 * left normalized over the row's experts | llm glm5next |
| `NS_GLM_STANDIN_PUFF` | 1 | with a stand-in FILE: the sketches' scale | llm glm5next |
| `NS_GLM_STANDIN_MAX_LEFT` | 1 | with a stand-in FILE: an expert whose sketch's held-out `left` is this or more is left out instead of stood in | llm glm5next |
| `NS_GLM_STANDIN_RANKS` | the file's | with a stand-in FILE: its first K ranks only | llm glm5next |
| `NS_GLM_STANDIN_AHEAD_BAR` | 0.75 | with `NS_GLM_STANDIN`: decode's prefetch of the next layer's guessed experts skips a one-row guess whose share is under this x the share bar | llm glm5next |
| `NS_GLM_STI_CAPTURE` | unset | a folder: every exact decode / prompt layer pass's FFN inputs, routing and routed expert rows appended there (L<nn>.bin, bf16, the grouped kernels' path: set `NS_PROMPT_F16_MIN=0` so prompt chunks take it too), the data `llm standins-fit --engine glm5next` reads | llm glm5next |
| `NS_DECODE_LANES` | 4 | Experiment: lanes a row in decode's grouped MoE kernels (also a verify pass's) | llm glm5next |
| `NS_DENSE_F16` | 1 | Experiment: 0 = only the experts take the fp16 XMX prompt path, not the dense matrices | llm glm5next |
| `NS_DRAFTS` | 1 | Drafts a verify pass checks at most: 1, 2 or 3 (the draft block chained on its own output) (--opt-drafts) | llm glm5next |
| `NS_MTP_STOP` | 0.7,0.6 | `P,Q`: greedy drafts are kept while the draft block's top-1 probability is >= P and the running product of (0.25 + 0.75 p) >= Q; past that no further draft (none: a plain one-token pass); `0,0` keeps every draft. The committed tokens do not depend on it (--opt-mtp-stop) | llm glm5next |
| `NS_MTP_GATE` | 0 | `G` (greedy): the draft block makes a draft only after a token the main model gave a top-1 probability >= G; otherwise it writes its cache rows alone (no experts, no head). The committed tokens do not depend on it (--opt-mtp-gate) | llm glm5next |
| `NS_MTP_CACHE_ONLY` | 1 | 0: a draft-block pass without a head (prompt passes, NS_MTP_GATE's skipped drafts) still runs its FFN half (nothing reads it; its `mtp_out` tap for dumps) | llm glm5next |
| `NS_MTP_VOCAB` | 65536 | the MTP draft head on ids below N (GLM's BPE ranks) + the 60 control tokens; a session with more than 10% of its committed tokens outside drafts with the whole head; 0: always the whole head. The verify head is whole: only drafts change (--opt-mtp-vocab) | llm glm5next |
| `NS_ESIMD_MAX` | the GPU's limit (B70 256, B65 128) | Experiment: most tokens of an expert the ESIMD gate/up kernel takes; 0 = never | llm glm5next |
| `NS_EXPERT_PROFILE` | none (cli service sets /cache/expert-profile-<model id>.txt, a new one first copied from the port's measured reference/<arch>/expert-profile-<model id>.txt beside the model cards, else from the shared expert-profile.txt) | File of layer expert weight lines: which experts fill VRAM first at load; the server writes decode's requests to it at stop (--opt-expert-profile) | llm glm5next, serve (llm server, saves it) |
| `NS_FREE_MISSES` | 0 | Debug: 1 = decode's expert misses read resident slots instead (WRONG output; the speed with no copies) | llm glm5next |
| `NS_FUSED_DOWN_MAX` | 128 | Experiment: most tokens of an expert the fused down kernel takes in prompt chunks (Q2_K only); 0 = never | llm glm5next |
| `NS_FUSED_MAX` | 64 | Experiment: most tokens of an expert the fused gate/up kernel takes in prompt chunks (oneMKL above); 0 = never | llm glm5next |
| `NS_SILO_MOE` | 1 | 0: the silo's grouped decode experts off (IQ3_S / Q6_K down: the REAP-50 IQ3_M and Q4_K_M files), each expert's products one at a time instead - a check of the silo's | llm glm5next |
| `NS_SILO_MOE_GU` | 0 | 1: the silo's grouped experts compute gate \| up as well (moe.cpp); by default the shared grouped kernels' gate \| up and activation run, and the silo takes only the down projection they do not | llm glm5next |
| `NS_SILO_MMV` | 1 | 0: the dense IQ3_S matrices (the REAP-50 IQ3_M file's attention, shared expert, dense FFN) at decode widths through the shared mmvq instead of the silo's mmv.cpp (grid in local memory, float activations) - for comparing | llm glm5next |
| `NS_GLM_MMV_RPS` | 1 | rows a sub-group in the silo's IQ3_S decode product (1, 2 or 4; for measuring) | llm glm5next |
| `NS_GLM_MMV_KU` | 2 | blocks decoded a step in the silo's IQ3_S decode product (1, 2 or 4; for measuring) | llm glm5next |
| `NS_GLM_MOE_IQ3S` | (unset) | `old`: the silo's grouped experts read IQ3_S with the 16-lane kernels (ggml's vec_dot calls) instead of the 32-lane ones in mmv.cpp's layout; for comparing | llm glm5next |
| `NS_GLM_MOE_RPG` | 4 | rows a work-group in the silo's IQ3_S expert down kernel (2, 4 or 8; for measuring, a row's sums do not depend on it) | llm glm5next |
| `NS_GLM_MOE_KU` | 2 | blocks decoded a step in the silo's 32-lane IQ3_S expert kernels (1, 2 or 4; for measuring) | llm glm5next |
| `NS_WRITE_GGUF_HEADER` | (unset) | 1: `cargo test -p nextsycl-gguf ns_gguf_header` rewrites kernels/ns/ns_gguf.h from crates/gguf formats (the GGUF block layouts and codebooks the kernels include) instead of only checking it | build (crates/gguf) |
| `NS_FIXED_LAYERS` | 1 | 0: no layer kept whole in VRAM - by default a part's few layers whose experts are larger than the rest (the REAP-50 IQ3_M file's Q4_K-down layers 3-4) stay whole in VRAM of their own, so the expert slots fit the usual size | llm glm5next |
| `NS_MTP_HID` | mean | normed: the MTP draft block reads the final hidden state after output_norm (llama.cpp's glm5-next fork and vLLM) instead of the 4 streams' mean before it (ds4's form) - an acceptance A/B | llm glm5next |
| `NS_HC_FUSED` | 1 | Experiment: 0 = the hyper-connection pre-mix as separate steps, not the fused two-launch kernel | llm glm5next |
| `NS_KDA_FB_FUSE` | 1 | 0: not (default: a KDA layer's ssm_f_b and ssm_g_b (IQ4_NL) at decode widths in one silo launch that also quantizes their inputs (kda.cpp; bit for bit the two quantize + mmvq pairs)) (--opt-kda-fb-fuse) | llm glm5next |
| `NS_KDA_MULTI` | 1 | 0: not (default: a KDA layer's six input products (IQ3_S q, k, f_a, g_a, beta; Q4_K v) at decode widths in one silo launch from a table (kda.cpp; bit for bit the six launches)) (--opt-kda-multi) | llm glm5next |
| `NS_MOE_SHARED_FIRST` | 1 | how a decode layer reads its router back. 1: the router's and the guess's logits in one buffer, copied in queue order to pinned host memory, the routing-free shared expert queued behind the copy, the host spinning only on the copy (the card computes while the host picks); 2: one buffer, one blocking read, the shared expert after the pick; 0: two blocking reads, the shared expert after the pick (the order before 2026-12-09). Exact in every mode (--opt-moe-shared-first) | llm glm5next |
| `NS_GLM_MOE_FUSEQ` | 0 | 1: decode's routed-expert gate \| up with the clamped SwiGLU and its q8_1 quantization in one silo launch (kda.cpp; bit for bit the shared phase 1 = gate \| up launch + quantize launch; IQ3_S / Q4_K gate \| up) (--opt-glm-moe-fuseq) | llm glm5next |
| `NS_KDA_COLS` | by GPU size (4 at 200+ compute units, else 8) | Experiment: columns a sub-group in the KDA scan kernel: 1, 2, 4 or 8 | kernels:llm glm5next |
| `NS_KV` | q8 | The MLA latent cache's exact form, used with NS_KV_QUANT=off (the default is TurboQuant tq8 rows, 516 bytes): q8 (544 bytes a token and layer) or f16 (1,024) (--opt-kv) | llm glm5next; cli (passes it to the container) |
| `NS_LEND` | 1 | 0 = the prompt arena does not hold experts while no chunk needs it (--opt-lend) | llm glm5next |
| `NS_MLA_DEC` | 1 | Experiment: 0 = decode widths take the generic MLA attention kernel, not the 512-latent decode one | kernels:llm glm5next |
| `NS_MLA_HG` | 1 head a work-group | Experiment: 4 = 4 heads a work-group in prompt-chunk MLA attention (measured slower) | kernels:llm glm5next |
| `NS_MLA_KERNEL` | 0 | Experiment: 1 = prompt chunks take the per-row MLA attention kernel, not the GEMM path | llm glm5next |
| `NS_KERNEL_TRACE` | (unset) | a file: each distinct call of the shared decode kernels (ns_quantize_q8_1, ns_mmvq, ns_dequant_f16, ns_moe_grouped: the function, its types and shape) appended to it once - which types and shapes the engines send there | kernels:llm common |
| `NS_MMVQ_GROUPS` | 512 | work-groups of the shared decode kernels that keep a codebook in local memory (each fills it once, then strides over rows) | kernels:llm common |
| `NS_NGRAM` | 0 | Up to K (1..4) tokens drafted from the context's repeats (prompt lookup); 0 = the draft block's (--opt-ngram) | llm glm5next |
| `NS_GLM_ECHO` | 1 | With the draft block loaded: copy drafts - the decoder indexes its conversation (a bigram index, 4 bytes a token) and each step builds the echo's chain of guesses (the latest 64 earlier places of the last pair vote by the square of their match's length); the planner verifies [token, chain] in one pass of up to 8 rows instead of the draft block's draft (which it then does not make) when its expected tokens a millisecond beat the conversation's measured drafter steps by 40% (match them, once the echo has been right 16 times and as often as it claimed; each guess's chance by its match and the echo's record in the conversation; a pass's time a measured shape times the measured one-row time); the first guess at least 0.8 likely, a chain at most 3 guesses + 2 for each right one so far. Past the sessions' KDA snapshots a pass is wide: each KDA layer's convolution and scan inputs kept (~1.8 MB a layer a session at 8 rows, in the load plan's reserve; the state before the pass in the first snapshot slot), a rollback scans the kept rows again with the same kernel and puts back the indexer ring's slots of the positions before the pass. The same greedy text (spec-check --rows 2..8); at a temperature a copy guess is kept when the sampler's draw is the guess. 0 off (--opt-echo) | llm glm5next |
| `NS_GLM_ECHO_ROWS` | 8 | with NS_GLM_ECHO: the most rows a copy chain's verify pass has (2..8) | llm glm5next |
| `NS_GLM_ECHO_FIX` | unset | N: every copy chain of at least N - 1 guesses verified at N rows, the planner bypassed (a timing aid) | llm glm5next |
| `NS_GLM_STEPLOG` | unset | FILE: a line a decode step with copy drafts on (position, plain / mtp / copy, rows, tokens kept, ms, the echo's trust) | llm glm5next |
| `NS_PIPELINE` | 1 | 0 = a long prompt's chunks on two GPUs run in turn, not pipelined (--opt-pipeline) | llm glm5next |
| `NS_PIPE_TRACE` | 0 | Debug: each pipeline stage's time a chunk and the GPUs' free VRAM | llm glm5next; cli (passes it to the container) |
| `NS_PREFETCH` | 8 | Experts swapped in ahead of their layer, at most, a layer; 0 = none (--opt-prefetch) | llm glm5next |
| `NS_PREFETCH_P` | 0.6 | Experiment: chance of use from which a guessed expert is fetched ahead | llm glm5next |
| `NS_PREFILL_CHUNK` | glm5next 4096 (64..8192; 6144 until 2026-12-28) | Tokens a prompt chunk (--opt-prefill-chunk); glm5next: the pass's buffers and the big arena scale with it, both lent to the expert store between prompt chunks (docs/ports/glm53-reap50.md, VRAM kept free) | llm glm5next; cli (passes it to the container) |
| `NS_PROFILE_PART` | all parts | Debug: with NS_PROFILE, only part (GPU) i's sections | llm glm5next |
| `NS_PROMPT_DEQUANT` | 0 | Experiment: 1 = prompt chunks take the float32 expanded-GEMM MoE path | llm glm5next |
| `NS_PROMPT_F16_MIN` | 1024 | Experiment: prompt chunks of this many tokens or more multiply in fp16 on the XMX units; 0 = never | llm glm5next |
| `NS_PROMPT_LANES` | 32 | Experiment: lanes a row in prompt chunks' grouped MoE kernels | llm glm5next |
| `NS_SPEC_DRAFT_TEMP` | 1.0 | The draft distribution's temperature relative to the request's (--opt-spec-draft-temp) | llm glm5next |
| `NS_SPEC_SAMPLING` | 1 | 0 = argmax drafts, accepted when the sampled token is them, instead of speculative sampling (--opt-spec-sampling) | llm glm5next |
| `NS_SPLIT_COPY` | 1 | Experiment: 0 = an arriving expert's gate/up waits until its down is in too | llm glm5next |
| `NS_LOAD_SEQ` | 0 | 1 = the GPUs' parts load one after the other; 0: all at once, a thread each (the pinned host mirror is one pool they claim from as they need it) | llm glm5next |
| `NS_SWAP_WAIT` | 0 | Experiment: 1 = decode's expert swaps wait for the GPU's queued work first (not needed) | llm glm5next |
| `NS_TRACE_EXPERTS` | off | Debug: FILE to append every decode expert request to (GPU, tick, layer, experts) for offline policy studies | llm glm5next |
| `NS_TRACE_GUESS` | off | Debug: FILE to append the next two layers' router guesses on this layer's input (16 best a row), for scoring prefetch | llm glm5next |

### qwen4exp

Qwen3.8-Flash-Next on the Strata kernels (`llm/qwen4exp`, `kernels/llm/qwen4exp`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_QW_CHUNK` | 2048 | a prompt chunk's tokens (at least 16; ~0.4 MiB a token on each GPU) (--opt-chunk) | llm qwen4exp |
| `NS_QW_COUPLED` | 1 | 0: a sampled request's draws on the host and the drafts the draft layer's argmax (Strata's default); else on the GPU with drafts coupled to the draws (--opt-coupled) | llm qwen4exp |
| `NS_QW_CVEC` | none | control vectors applied: FILE[:SCALE],... (controlvector GGUFs: the refusal or speed projection) (--opt-cvec) | llm qwen4exp |
| `NS_QW_CVEC_DIR` | per-layer | per-layer: each layer's own direction; single:L: layer L's for all (--opt-cvec-dir) | llm qwen4exp |
| `NS_QW_CVEC_LAYERS` | 1 to the last layer | FIRST,LAST: the layers the control vector steers (--opt-cvec-layers) | llm qwen4exp |
| `NS_QW_CVEC_MODE` | project | how the control vector applies: project or add (--opt-cvec-mode) | llm qwen4exp |
| `NS_QW_EAGER` | graphs on | Debug: 1 launches every kernel as it runs, no SYCL graphs (the A/B) | kernels:qwen4exp |
| `NS_QW_I8` | 1 | 0: the prompt experts dequantized to FP16 and multiplied by oneMKL; else the silo's fused int8 DPAS products where the card runs them (Battlemage; gate/up IQ3_XXS/IQ3_S/IQ2_S, down IQ4_NL/Q2_0) | llm qwen4exp |
| `NS_QW_I8_ROWS` | 128 | an expert group with this many rows an expert or more takes the FP16 GEMMs (faster there); 0 = int8 always | llm qwen4exp |
| `NS_QW_I8_DBG`, `NS_QW_I8_MT`, `NS_QW_I8_WG`, `NS_QW_I8_GRF`, `NS_QW_I8_FORCE` | off / auto | the int8 kernels' bring-up switches (Strata's STRATA_I8_*): debug skips, rows a thread, work-group kernels, the register mode, FORCE=0 off | kernels:qwen4exp silo |
| `NS_QW_EXPERT_PROFILE` | layer order | expert profile file ranking which experts fill VRAM first when not all fit (--opt-expert-profile) | llm qwen4exp |
| `NS_QW_MTP` | no drafts | the MTP draft layer: Strata's runtime directory (--opt-mtp) | llm qwen4exp |
| `NS_QW_PLE_PREFETCH` | 1 | 0: a window's per-layer embedding rows read one after another, not asked for together first (fadvise WILLNEED) (--opt-ple-prefetch) | llm qwen4exp |
| `NS_QW_PROFILE` | off | Debug: 1 prints each decode round's time by part on stderr (costs ~9%) (--opt-qw-profile) | llm qwen4exp, kernels:qwen4exp |
| `NS_QW_SELECT_GEMM` | from 8K cells | the prompt's QSA block scores as oneMKL GEMM tiles from 2,048 blocks of context (below, the warp kernel is faster); 1 always, 0 never | kernels:qwen4exp |
| `NS_QW_SPEC` | 4 | the speculative window: the token and up to N - 1 drafts (2 to 8; Strata's --spec) (--opt-spec) | llm qwen4exp |
| `NS_QW_SPEC_MIN_P` | 0.5 | a draft enters the window while at least this likely under the draft layer (--opt-spec-min-p) | llm qwen4exp |
| `NS_QW_WINDOWS` | off | Debug: 1 reads a prompt in decode windows instead of chunks (a check) (--opt-windows) | llm qwen4exp |

### qwen35

Qwen3.8-27B dense (`llm/qwen35`, its silo `kernels/llm/qwen35/silo`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_NH_CHUNK` | auto | A prompt pass's rows in the nemotronh engine (default the largest of 2048, 1024, 512 that fits; with its silo - without it passes of 8) (--opt-chunk) | llm nemotronh |
| `NS_NH_DENSE` | 1 | 0: the nemotronh engine's dense decode products on the shared mmvq instead of its silo's | llm:nemotronh |
| `NS_NH_DENSE_GROUPS` | 512 | Debug: the work-groups of the nemotronh silo's dense products with a table | kernels:nemotronh silo |
| `NS_NH_DENSE_ROWS` | 0 | Debug: 1, 2 or 4 rows a sub-group in every 256-block type of the nemotronh silo's dense products (0: each type's own) | kernels:nemotronh silo |
| `NS_NH_MOE_MT` | 64 | Debug: rows a tile of the nemotronh silo's prompt expert products (32 or 64) | kernels:nemotronh silo |
| `NS_NH_MOE_XMX` | 1 | 0: the nemotronh prompt pass's experts expanded to half one at a time, then the GEMM (else one XMX launch a projection) | llm:nemotronh |
| `NS_NH_DRAFTS` | 2 | Tokens the nemotronh engine drafts a step with its MTP block (at most 7; 0: none; the MTP block needs its silo) (--opt-drafts) | llm nemotronh |
| `NS_NH_HOST` | auto | MoE layers (from the last back) whose experts the nemotronh engine keeps in pinned host memory on one GPU (default: as few as fit; the draft block's first) | llm nemotronh |
| `NS_NH_SCAN` | 1 | 0: the nemotronh engine's prompt rows through the Mamba scan row after row instead of in 64-row chunks | llm:nemotronh |
| `NS_NH_SPEED` | units x clock | The nemotronh engine's relative speed of each GPU, in order ('1,1.6'): its layers split by it (as far as each GPU's memory goes) | llm nemotronh |
| `NS_NC_CHUNK` | auto | A prompt pass's rows in the nemochonk engine (default the largest of 2048, 1024, 512 that fits) (--opt-chunk) | llm nemochonk |
| `NS_NC_DRAFTS` | 2 | Tokens the nemochonk engine drafts a step with the file's MTP block (the MXFP4_MOE file's blk.40; at most 7; 0: none; needs its silo) (--opt-drafts) | llm nemochonk |
| `NS_NC_MTP` | unset | A GGUF of the same model whose MTP block (blk.<layers>) the nemochonk engine drafts with when the model's own file has none: the stock MXFP4_MOE file (part 1 of its split) for the aimlapi uncensored files; drafted greedy text is the plain text, only the speed changes (--opt-mtp) | llm nemochonk |
| `NS_NC_ECHO` | 1 | Copy drafts in the nemochonk engine: the decoder indexes its conversation (a bigram index, 4 bytes a token) and each step builds the echo's chain of guesses (the latest 64 earlier places of the last pair vote by the square of their match's length); the planner verifies [token, chain] in one pass of up to 32 rows instead of a plain step or the MTP block's step (no MTP drafts then) when its expected tokens a millisecond beat the conversation's measured rate by 40% (15% once the echo has been right 16 times and as often as it claimed and the conversation's copy steps have yielded at least 0.8 of what was expected of them; each guess's chance by its match and the echo's record in the conversation, the guesses past a step's first token scaled by the copy steps' yield - tokens committed over expected; a pass's time a measured shape times the measured one-row time: a row ~0.16 of a pass inside a group of 8, ~0.77 for each group past the first); the first guess at least 0.8 likely, a chain at most 3 guesses + 2 for each guess right since the echo's last wrong one; a picture's positions are never guessed. Past 8 rows (and on cards without the MTP block) a verify pass is wide: the decode products take its rows 8 at a time, each delta-product layer's state and conv inputs before it and its conv inputs and gates are kept in the arena, a rollback runs the conv and the scan over the kept rows again. The same greedy text (spec-check --rows 2..32: 0 rows differ); at a temperature a copy guess is kept when the sampler's draw is the guess. 0 off (--opt-echo) | llm nemochonk |
| `NS_NC_ECHO_ROWS` | 32 | with NS_NC_ECHO: the most rows a copy chain's verify pass has (2..32) (--opt-echo-rows) | llm nemochonk |
| `NS_NC_ECHO_FIX` | unset | N: every copy chain of at least N - 1 guesses verified at N rows, the planner bypassed (a timing aid) | llm nemochonk |
| `NS_NC_STEPLOG` | unset | FILE: a line a decode step (position, plain / mtp / copy, rows, tokens kept, ms, the echo's trust) - the copy planner's measurements | llm nemochonk |
| `NS_NC_FORCE` | unset | Parity: DIR of a llama.cpp dump of the same pass; each nemochonk layer is fed the reference's own input (DIR/l_out-<l-1>.f32), so `llm check` shows each layer's own error | llm nemochonk |
| `NS_NC_HOST` | auto | MoE layers (from the last back) whose routed experts the nemochonk engine keeps in pinned host memory on one GPU, read in place over PCIe (default: as few as fit; refused when the pinned bytes + 8 GiB pass MemAvailable) | llm nemochonk |
| `NS_NC_KV` | auto | Where a nemochonk session's attention keys and values live: `dev` (VRAM; a session that does not fit is refused), `host` (two tiers always), `auto` (VRAM when the session fits beside the weights and the 1.5 GiB spare, else two tiers: the first positions in VRAM as far as they fit, the rest in pinned host memory - the indexer's keys stay in VRAM; decode reads its ~2 K picks a layer in place over PCIe, a prompt pass copies its rows' picks into the stage first; refused when the pinned bytes + 8 GiB pass MemAvailable). The 700K cards (docs/ports/nemochonk.md "700K") (--opt-kv) | llm nemochonk |
| `NS_NC_KV_DEV_CELLS` | all that fit | At most this many positions of a two-tier nemochonk session in VRAM (with `NS_NC_KV=host`: the host tier on a short prompt, a check) | llm nemochonk |
| `NS_NC_KV_RESERVE_GIB` | (the others') | VRAM a two-tier nemochonk session leaves free beside the spare for the server's other sessions: by default their caches on that GPU (the load is told the sessions' tokens in all; a 4K one ~80 MB, a 32K one 0.31 GiB over two cards) and 64 MiB, at most 0.5 GiB; 0.5 when the load was not told (--opt-kv-reserve-gib) | llm nemochonk |
| `NS_NC_KV_STAGE_MIB` | 256 | A two-tier nemochonk session's stage a GPU (MiB of exact rows, 1 KiB a key + value row: 256 = 262,144 rows; with TurboQuant caches the same rows in fewer bytes, e.g. 66 MiB at tq4): a prompt pass's rows' picks among the host tier marked, numbered and copied there once, then read from VRAM - the same halves in the same order; a row group whose picks pass it is cut in halves (--opt-kv-stage-mib) | llm nemochonk |
| `NS_NC_MOE_XMX` | 1 | 0: the nemochonk prompt pass's routed experts expanded to half one at a time, then the GEMM (else the silo's XMX kernel, one launch a projection) | llm nemochonk |
| `NS_NC_PIPELINE` | 1 | 0: a nemochonk prompt of several chunks over several GPUs chunk after chunk instead of as a pipeline (a thread a GPU) | llm nemochonk |
| `NS_NC_PROFILE` | 0 | 1: the nemochonk engine waits for and times each kernel by name (the table after a run; the waits slow the run); gpu (with `NS_PROFILE=gpu`): each op's device time from timestamps, nothing waited for - its kernels and the gaps before them, a prompt pass's ops as `[prompt]`, the host's time between passes as `(between passes)` (inflated by reading the stamps) | llm nemochonk |
| `NS_NCS_IDS` | (per shape) | R,GROUPS: the nemochonk silo's routed-expert decode products a check of another layout - R rows a sub-group (1, 2, 4, 8; 0: one row a sub-group, the first layout; -1: an 8-lane group a row) and at most GROUPS work-groups an expert (0: as the rows make); every layout gives the same bits. Default: 768 inputs -1,32, others 2,32 | llm nemochonk |
| `NS_NC_SPEED` | units x clock | The nemochonk engine's relative speed of each GPU, in order ('1,1.6'): its layers split by it (as far as each GPU's memory goes) | llm nemochonk |
| `NS_NC_VISION` | unset: no pictures | The nemochonk engine's vision tower file (NemoChonk's mmproj GGUF: `clip.projector_type pixtral`, e.g. Unsloth's mmproj-BF16.gguf; pictures in chat as `[IMG]` spans; it needs the silo; named only, never found beside the model: the card sets it); 0: none (--opt-vision) | llm nemochonk |
| `NS_NC_VISION_PIN` | 1 | 0: the nemochonk vision tower's matrices (3.1 GiB, bf16) read from the file for each picture instead of kept in pinned host memory from the load (pinning is skipped by itself when it would leave less than 8 GiB of MemAvailable) (--opt-vision-pin) | llm nemochonk |
| `NS_NC_VISION_DUMP` | unset | PREFIX: a picture's patches and rows written as raw float32 to PREFIX.patches.f32 and .rows.f32 by the nemochonk engine (a check against reference/nemochonk/vis-ref.py) | llm nemochonk |
| `NS_NH_PIPELINE` | 1 | 0: a prompt of several chunks over several GPUs chunk after chunk, not as a pipeline (each GPU on its own chunk at once) | llm nemotronh |
| `NS_NH_PROFILE` | off | Debug: 1 waits for each kernel of the nemotronh engine and times it by name (the wall time it costs, launch overhead included; the waits slow the pass), the table printed after a run | llm nemotronh |
| `NS_NH_MULTI_GROUPS` | 1024 | Debug: the work-groups of a MoE layer's experts in one launch (the nemotronh silo) | kernels:nemotronh silo |
| `NS_PEAK_GBS` | 608 | Debug: memory bandwidth (GB/s) the NS_Q35_PROFILE tables show each kernel's share of | llm qwen35 |
| `NS_PEAK_TF16` | 183 | Debug: f16 TFLOP/s peak the NS_Q35_PROFILE tables compare the f16 GEMMs with | llm qwen35 |
| `NS_PEAK_TF32` | 22.9 | Debug: f32 TFLOP/s peak the NS_Q35_PROFILE tables compare the other kernels with | llm qwen35 |
| `NS_Q35_CHUNK` | 2048 rows when they fit beside the weights and a session, else 1024 or 512 | a prompt pass's rows (at least 16) (--opt-chunk) | llm qwen35 |
| `NS_Q35_DRAFTS` | 3 | tokens drafted a step with MTP, EAGLE-4 or DSpine (at most 7; 0: none) (--opt-drafts) | llm qwen35 |
| `NS_Q35_DSPINE` | unset (MTP) | the DSpine draft's folder (config.json, model.safetensors: Tencent's `Qwen3.8-27B-DSpine-b16`), or `auto`: a `dspine/` folder beside the model; loaded in MTP's place (and EAGLE-4's) on one GPU (--opt-dspine) | llm qwen35 |
| `NS_Q35_DSPINE_Q` | q4_k | the blocks the DSpine draft's layer matrices and fc are made in at load from its bfloat16 (ggml's reference quantizers: the same bytes everywhere): q4_k (1.71 -> 0.91 GiB on the GPU, a faster draft), q5_k, q8_0 (before 2026-12-03) (--opt-dspine-q; docs/ports/dspine.md "Standing cost") | llm qwen35 |
| `NS_Q35_DSPINE_TABLES` | host | where the DSpine refinement's vocabulary tables (TG + TSV, 0.71 GiB of half) live: host (a draft gathers the 113 rows it reads, 0.34 MB, and uploads them; the same values, the same drafts) or gpu (before 2026-12-03) (--opt-dspine-tables) | llm qwen35 |
| `NS_Q35_DSPINE_DUMP` | unset | Debug: a folder the DSpine draft writes its inputs and outputs into (aux states of every pass, each draft's rows), for `tooling/dspine-ref.py` | llm qwen35 |
| `NS_Q35_EAGLE` | unset (MTP) | the EAGLE-4 draft's folder (config.json, model.safetensors: Qwen3.8-27B's `LlamaForCausalLMEagle4`), or `auto`: an `eagle4/` folder beside the model; loaded in MTP's place on one GPU (--opt-eagle) | llm qwen35 |
| `NS_Q35_EAGLE_HEAD` | low | the EAGLE-4 draft's head: low (its low-rank head's 128 candidates scored by the full head, as trained: 35 MB read a draft step) or full (the full head's argmax: 1.35 GB) | llm qwen35 |
| `NS_Q35_EAGLE_CTX` | 32768 | positions the EAGLE-4 draft's cache holds (20 KiB each); no drafts past them (--opt-eagle-ctx) | llm qwen35 |
| `NS_Q35_XMX` | 5 | The fewest columns (a verify round's rows) at which the qwen35 silo uses its XMX (DPAS int8) matrix products for Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0 instead of dp4a; 0 off (MTP's 2-4 rows stay dp4a and exact) | kernels:qwen35 silo |
| `NS_Q35_XMX_MIN_OUT` | 2048 | Experiment: the fewest output rows a matrix needs for the XMX product (narrower ones keep dp4a, or the small Q8_0 kernel) | kernels:qwen35 silo |
| `NS_Q35_XMX_Q80` | 1 | 0: Q8_0 matrices keep their dp4a product (no XMX) | kernels:qwen35 silo |
| `NS_Q35_XMX_Q6K` | 1 | 0: Q6_K matrices keep their dp4a product (no XMX) | kernels:qwen35 silo |
| `NS_Q35_Q80_SMALL` | 1 | 0: narrow or short Q8_0 matrices (DeltaNet alpha/beta, the DSpine draft's k/v/o) keep the shared dp4a product instead of the sub-group-a-row kernel | kernels:qwen35 silo |
| `NS_Q35_XMX_SHAPE` | 0 (by matrix size) | Experiment: work-group shape (1-10) of the XMX products of 64-weight types | kernels:qwen35 silo |
| `NS_Q35_XMX_SHAPE6` | 0 (by matrix size) | Experiment: work-group shape (4, 5, 6, else 8x1) of the XMX Q6_K product | kernels:qwen35 silo |
| `NS_Q35_XMX_CHECK` | unset | Debug: 1 runs each XMX product again with dp4a and prints the worst relative difference per type, shape and column count | kernels:qwen35 silo |
| `NS_Q35_MMVQ_GROUPS` | 512 | Experiment: work-groups of the silo's matrix-vector kernels with a lookup table | kernels:qwen35 silo |
| `NS_Q35_MMVQ_ROWS` | 0 (each type's own) | Experiment: rows a sub-group (1, 2 or 4) for every 256-block type of the silo's matrix-vector kernels | kernels:qwen35 silo |
| `NS_Q35_MTP` | the first .gguf in an MTP/ folder beside the model | the MTP draft block's GGUF (--opt-mtp) | llm qwen35 |
| `NS_Q35_LOOP` | 1 (the stock model) | Looped Qwen3.8 (docs/ports/looped-qwen38.md): the adapter's core layers (24-39) run N times in all, 2 to 8, each extra pass with its own caches; needs `NS_Q35_LOOP_ADAPTER` and the silo (--opt-loop) | llm qwen35 |
| `NS_Q35_LOOP_ADAPTER` | unset | the Looped Qwen3.8 adapter's `ckpt_*.safetensors` (sliderforthewin/Looped-Qwen3.8-27B: `v3.1/ckpt_200` or `ckpt_final`), its `.json` beside it (--opt-loop-adapter) | llm qwen35 |
| `NS_Q35_LOOP_OMEGA` | the checkpoint's, else 0.15 from 3 passes on, 0 below | LoopCD-Hidden's weight (0: off) (--opt-loop-omega) | llm qwen35 |
| `NS_Q35_LOOP_CD_REF` | prev | what LoopCD-Hidden extrapolates away from: `prev` (the pass before the last) or `first` (pass 0) (--opt-loop-cd-ref) | llm qwen35 |
| `NS_Q35_LOOP_MTP` | unset | the Looped adapter's calibrated MTP head (`model-mtp.safetensors`, bfloat16; made Q8_0 at load) in the GGUF MTP's place: it reads the model's embedding and head and the hidden state before the output norm (--opt-loop-mtp) | llm qwen35 |
| `LQ_REF_VENV` | /var/mnt/2TBSSD/nextsycl-ref/venv | Debug: the Python venv (torch, gguf, safetensors) `reference/looped-qwen38/run-ref.sh` mounts into its container | reference looped-qwen38 |
| `LQ_SCRAMBLE_HEADS` | unset | Debug: 1 makes `reference/looped-qwen38/ref.py` apply the DeltaNet LoRAs in the GGUF's head order (a missing reorder), to show the check tells it apart | reference looped-qwen38 |
| `NS_Q35_MTP_INPUT` | prenorm | Debug: `normed` feeds the calibrated MTP head (NS_Q35_LOOP_MTP) the hidden state after the output norm, as the GGUF MTP reads it, instead of before it (what the adapter's code calibrated on) | llm qwen35 |
| `NS_Q35_MTP_CHAIN` | target | the calibrated MTP head's chained drafts: `target` reads the target's last hidden state again (the adapter's own drafting), `own` the head's normed output (llama.cpp's MTP) (--opt-mtp-chain) | llm qwen35 |
| `NS_Q35_VISION` | an `mmproj*.gguf` beside the model | the vision tower's file (the model's mmproj GGUF, Qwen3-VL's ViT and merger: pictures in chat); 0: none (the model reads no pictures) (--opt-vision) | llm qwen35 |
| `NS_Q35_IMAGE_TOKENS` | 4096 | the most prompt positions a picture takes (2 x 2 patches of 16 pixels each; larger pictures are scaled down to fit, and to what the prompt arena holds) (--opt-image-tokens) | llm qwen35 |
| `NS_Q35_VISION_DUMP` | unset | PREFIX: a picture's patches and rows written as raw float32 to PREFIX.patches.f32 and .rows.f32 (a check against llama.cpp's mtmd: reference/llama-dump/ns-mtmd-dump.cpp) | llm qwen35 |
| `NS_Q35_CHAIN_HEADS` | mean | LogProbChain (`logprob_chain`): how a full-attention layer's heads combine into a position's attention - their mean, or `max` | llm qwen35 |
| `NS_Q35_GRAPHS` | 0 | 1: decode passes' position-free stretches (all but the full-attention layers' rotary positions, cache writes and attention) as SYCL graphs, recorded once a session and row count, replayed after - the same tokens, no faster on the B70 / B65 (the host keeps ahead of the GPU) | llm qwen35 |
| `NS_Q35_KV` | f16 | the attention cache's form a card: f16 - half (512 bytes a head's row) everywhere, the fastest; auto - q8_0 (272) on the card the plan fills first (the last: one card, that one), half on the others where it fits; auto-q4 - q4_0 (144) there instead; q8 (q8_0), q4 (q4_0) - that on every card. A quantized cache needs the silo (without it: half). B70, Q4 with MTP: one session holds 196K tokens in half, 368K in q8_0, 704K in q4_0; against half after a 12.8K prompt, KL q8_0 0.00024, q4_0 0.0032 (noise 0.00014: `llm generate --score`) | llm qwen35 |
| `NS_Q35_KV_ROT` | 0 | 1: a quantized cache rotated (a 32-value Hadamard transform a block on keys, values and queries, the attention's output turned back) | llm qwen35 |
| `NS_Q35_PROFILE` | off | Debug: 1 times every kernel on the device with its bytes and arithmetic (needs NS_PROFILE=gpu; one GPU only) | llm qwen35 |

## Image

Qwen-Image 2.1 (`image/qwenimage21`), HunyuanImage 2.1 (`image/hunyuanimage21`), P-H3-Image (`image/ph3image`), MiniMax-H3-Image (`image/h3image`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_IMAGE_OUT` | ~/.local/share/nextsycl/images | where pictures are saved | cli (image) |
| `NS_HI_*` | - | every NS_HI_ setting in nextsycl.conf is passed to the image server | cli (image serve) |
| `NS_HI_GUIDANCE` | apg | the HunyuanImage base model's guidance: apg (the pipeline's MIX_mode_0: CFG through step 5, or 38 when the negative quotes text, then adaptive projected guidance) or cfg (plain CFG every step) (--opt-guidance; per request too) | image hunyuanimage21 |
| `NS_HI_INT8` | 0 | 1: the DiT's products in int8 x int8 on the silo (rows of both factors turned by a 256-block Hadamard, one scale a row). Approximate: the distilled 512 check's latents 2.0e-2 from the reference against 2.5e-3 exact; the same picture with other details at 2048x2048 (PSNR 24.7 dB against the exact one; 1024x1024 39 dB). B70: distilled 1024 2.5 -> 2.0 s, 2048 7.8 -> 5.9 s; base 1024 20.2 -> 14.4 s (--opt-int8) | image hunyuanimage21 |
| `NS_HI_PROFILE` | off | Debug: set: a GPU wait after each named step of the DiT, the totals printed after the picture (slower; shows where the time goes) | image hunyuanimage21 |
| `NS_MOSS_*` | - | every NS_MOSS_ setting in nextsycl.conf is passed to the image server | cli (image serve) |
| `NS_IDEO_EXPAND` | auto | Ideogram-4.6's DiT blocks expanded from their quantized form (Q6_K, Q4_K_M ...) to half on the card once at load (the per-forward dequantizing then goes): auto keeps 3 GiB free beyond the work of a 1 MP picture and the encoder after each block (a 32 GiB card holds all 34: 16.6 GB of half, beside the 8.7 GB text encoder only at the cost of a few blocks staying quantized), 0 never, 1 all of them. The int8 ConvRot file is never expanded | image ideogram |
| `NS_IDEO_MAGIC_PROMPT` | 1 | Ideogram-4.6's magic prompt as the default of a request's `magic-prompt` option (`--opt-magic-prompt`): the text encoder with Ideogram's LoRA rewrites the prompt into the JSON caption the DiT was trained on (two calls, about half a minute; the answer's `revised_prompt` is the caption). 1 is Ideogram's own CLI's default; 0 sends the prompt as written. A prompt that already is a JSON caption is never rewritten; a card without the `magic-*` files has none | image ideogram |
| `NS_IDEO_MAGIC_TOKENS` | 2048 | the most tokens one call of the magic prompt writes (`magic-tokens`); a longer answer is an error, as Ideogram's (its own cap is 4096: 2.4 GiB more of key / value cache on the card, which the load keeps free beside the DiT) | image ideogram |
| `NS_MOSS_EXPAND` | auto | MOSS-Image's DiT blocks expanded from their quantized form to half on the card once at load (the per-forward expansion then goes: ~9 % of a forward; the same values): auto keeps 8 GiB free after each block (a 32 GiB card holds all 42: 10.2 GB of half beside the 9.5 GB text encoder), 0 never (the quantized matrices stay, 3.4 GB), 1 all of them | image mossimage |
| `NS_MOSS_STEPS` | 50 | MOSS-Image's default steps for a request that names none (a turbo LoRA's card sets 4 or 8) | image/mossimage |
| `NS_MOSS_CFG` | 3 | MOSS-Image's default guidance (a turbo LoRA's card sets 1: no unconditional branch) | image/mossimage |
| `NS_MOSS_BENCH_SIZE` | 1024 | Debug: the picture side the `image check --stages bench` stage times a forward and the VAE at (a multiple of 16) | image mossimage (check) |
| `NS_JANUS_TEMPERATURE` | 1 | Janus-Pro's sampling temperature for the picture tokens (the release's is 1; a request's `temperature` option wins) | image janus |
| `NS_JV_DECODER` | bf16 | Jeveration's picture decoder: `bf16` (its 24 blocks' products and attention in bfloat16 on XMX; the picture 59 dB from the reference's) or `f32` (the reference's precision, 72 dB, 2.7x slower) (--opt-decoder) | image jeveration |
| `NS_MOSS_BENCH_REPEAT` | 1 | Debug: the bench stage's prompt said this many times over (a long prompt through the text encoder, up to 4096 tokens) | image mossimage (check) |
| `NS_MOSS_PROFILE` | off | Debug: set: a GPU wait after each part of a text-encoder layer, the seconds in full attention, DeltaNet and the FFN printed on stderr (slower) | image mossimage |
| `NS_SVR_*` | - | every NS_SVR_ setting in nextsycl.conf is passed to the image server | cli (image serve) |
| `NS_SVR_CHUNK` | 33 | SeedVR2's frames that go through the model together (1 + 4 n): more is steadier over time and takes more of the card (the DiT's tokens grow with it; the VAE's slices do not) (--opt-chunk) | image seedvr2 |
| `NS_SVR_MIN_FREE_GIB` | off | SeedVR2 refuses to load on a card with less free memory than this (another process holding the card: a run beside it would push it past its memory) | image seedvr2 |
| `NS_SVR_OVERLAP` | 4 | SeedVR2's frames neighbouring chunks share, made twice and crossfaded (a raised cosine across them) (--opt-overlap) | image seedvr2 |
| `NS_SVR_TILES` | by size | SeedVR2's spatial tiles: by default the made frame whole when a chunk of it fits the card, else the fewest tiles that do (2 at 1280 x 704 x2: each the whole pipeline over its part, the clip's noise, the overlaps of 128 pixels blended); 1: tiles even when it fits (for checking them), 0: never |
| `NS_SVR_POOL_GIB` | 2 | SeedVR2's let-go VAE volumes held for reuse (a new volume of a size takes one: the queue is in order) before the card is waited for and they are freed; the slices end with a wait anyway |
| `NS_SVR_GPUS` | the server's card | SeedVR2's cards, by index ("0,1"): each holds the VAE and its own pinned copy of the DiT, and a clip's chunks go to whichever card is free (crossfaded and handed out in order) | image seedvr2 |
| `NS_SVR_MEMLOG` | off | Debug: set: the card's memory in use printed at each of SeedVR2's large allocations (the VAE's convolutions and attention, the DiT's buffers) | image seedvr2 |
| `NS_SVR_PIECE` | about 1 GiB | Debug: the frames SeedVR2's VAE takes at a time at full resolution (its default: as many as fit in about 1 GiB at the widest layer; 1 at 1728x960). Any number gives the same frames - the convolutions carry their last frames over - so a check can show it | image seedvr2 |
| `NS_SVR_VERIFY` | off | Debug: set: SeedVR2's DiT weights read back from the card after each upload and compared with the host's (a line with the bytes that differ) | image seedvr2 |
| `NS_SVR_PROFILE` | off | Debug: set: each of SeedVR2's GPU steps timed alone (a wait before and after), summed by kind with the FLOPs and bytes its shapes imply; a table a chunk against the card's bfloat16 XMX peak (Xe cores x 2048 x clock) and 608 GB/s (slower; for finding where the time goes) | image seedvr2 |
| `NS_SVR_SEED` | 666 | SeedVR2's noise seed (the reference's); chunk n draws from seed + n (--opt-seed) | image seedvr2 |
| `NS_FVSR_*` | - | every NS_FVSR_ setting in nextsycl.conf is passed to the image server | cli (image serve) |
| `NS_FVSR_GPUS` | the server's card | FlashVSR's cards, by index ("0,1": the DiT's 30 blocks split over both, the cards pipelined; the LQ projection and the patches on the first) (--opt-gpus) | image flashvsr |
| `NS_FVSR_KEEP` | 0 | 1: FlashVSR keeps a clip's buffers (the KV ring, the decoder's past: 13-17 GiB at 1728 x 960) for the next clip; by default they are let go when a clip ends, so an idle server leaves the card to other models | image flashvsr |
| `NS_FVSR_SPLIT` | 30; 14,16 on two | FlashVSR's DiT blocks a card, in order (they sum to 30) (--opt-split) | image flashvsr |
| `NS_FVSR_DECODER` | first | FlashVSR's card for the tiny decoder with two cards: first or last (--opt-decoder) | image flashvsr |
| `NS_FVSR_TILE` | by size | 1: FlashVSR runs a clip in tiles of 1792 x 1024 of the upscaled frame (each its own stream over segments of 192 frames, the overlaps blended); 0: whole; by default whole when the stream fits the card(s), else tiles (x4) | image flashvsr |
| `NS_FVSR_QTILE` | 129 | Debug: the silo's block-sparse attention kernel: 129 (a work-group a 128-query block, 32 keys a step), 128 (64 keys a step), 130 (64 features a step of q k^T), 131 (three pipeline stages), 64 (ARK's 64-query tile, a LUT row each 64 queries) or 256 (ARK's: two 128-query rows a work-group) | image flashvsr |
| `NS_FVSR_WREORDER` | 0 | Debug: 1: FlashVSR's linear layers' weights in oneDNN's own layout (a reordered copy of each beside it: 2.4 GB more for the DiT) rather than read as they are |
| `NS_FVSR_PIPELINE` | 1 | Debug: 0: FlashVSR's two cards take turns instead of overlapping (the second card's blocks of chunk k beside the first's decoder of k - 1 and blocks of k + 1) |
| `NS_FVSR_PROFILE` | off | Debug: set: each of FlashVSR's GPU steps timed alone (a wait before and after), summed by kind with the FLOPs and bytes its shapes imply; a table at the end of a clip against the card's XMX peak and 608 GB/s (slower; for finding where the time goes); `shapes`: the decoder's convolutions named by their shapes too | image flashvsr |
| `NS_PH3_*` | - | every NS_PH3_ setting in nextsycl.conf is passed to the image server | cli (image serve) |
| `NS_USVG_WEIGHTS` | half | Unlimited-SVG's writing step: `half` (the release's bf16 as half: the checked path) or `q8` (Q8_0 copies of the routed experts and the head made at load, with the silo: fewer bytes a token; the card unlimited-svg-q8) (--opt-weights) | image unlimitedocr |
| `NS_PH3_THREADS` | 8 | P-H3-Image's readers of the denoiser and the VAE at load (--opt-threads) | image ph3image |
| `NS_PH3_PROFILE` | off | Debug: set: P-H3-Image's decoder waits after each stage and prints the seconds by stage, and (set, not `0`) the silo's attention waits after each phase and prints its preparation / kernel / result milliseconds every 50 calls (slower) | image ph3image |
| `NS_PH3_SAGE_MIN_S` | 1024 | the shortest denoiser sequence P-H3-Image's silo runs SageAttention for (int8 q, k); shorter ones on the shared kernels' attention (oneDNN, bf16). Sage from 1,024 tokens is ~15 % faster a step at 1 and 4 MP; the shared kernels' own threshold (NSD_SAGE_MIN_S) is 8,192 (--opt-sage-min-s) | image ph3image |
| `NS_PH3_SAGE_TLA` | 1 | P-H3-Image's SageAttention kernel: the silo's own (`dist/silo/libnextsycl-ph3image-tla.so`, built from `kernels/image/ph3image/silo/tla`: a copy of MiniMax-H3-Image's - ARK's int8 kernel with its mainloop copied, the scores' scale folded into the exponent, the result written as bfloat16 straight into the activations, no conversion pass and no half result buffer), when that library is built; `0`: ARK's kernel from `libnextsycl-flash.so` and the conversion pass, as before (--opt-sage-tla) | image ph3image |
| `NS_PH3_VAE_BATCH` | 16 | P-H3-Image's decoder tiles (256 px, 261 tokens each) decoded together: their products shared (--opt-vae-batch) | image ph3image |
| `NS_PH3_TE_RESIDENT` | auto | P-H3-Image's text encoder (~5 GiB) kept on the card between requests: auto when the card has room for it beside an 8 MP picture's work after the denoiser and the decoder, 1 always, 0 loaded for each request (--opt-te-resident) | image ph3image |
| `NS_PH3_CHECK_SEED` | 3 | Debug: the seed `image check` draws P-H3-Image's noise from (the reference's `--seed`) | image ph3image (check) |
| `NS_H3I_THREADS` | 8 | MiniMax-H3-Image's readers of the denoiser and the VAE at load (--opt-threads) | image h3image |
| `NS_H3I_VAE_BATCH` | 16 | MiniMax-H3-Image's decoder tiles (256 px, 261 tokens each) decoded together: their products shared (--opt-vae-batch) | image h3image |
| `NS_H3I_SAGE_MIN_S` | 1024 | the shortest denoiser sequence MiniMax-H3-Image's silo runs SageAttention for (int8 q, k); shorter ones on the shared kernels' attention (oneDNN, bf16) (--opt-sage-min-s) | image h3image |
| `NS_H3I_SAGE_TLA` | 1 | MiniMax-H3-Image's SageAttention kernel: the silo's own (`dist/silo/libnextsycl-h3image-tla.so`, built from `kernels/image/h3image/silo/tla`: ARK's int8 kernel with its mainloop copied, the scores' scale folded into the exponent, the result written as bfloat16 straight into the activations - 3.5 - 4 % faster at 1,074 - 16,434 tokens on the B70, no conversion pass and no half result buffer), when that library is built; `0`: ARK's kernel from `libnextsycl-flash.so` and the conversion pass, as before (--opt-sage-tla) | image h3image |
| `NS_H3I_SILO_EXPAND` | 1 | MiniMax-H3-Image's GGUF block matrices expanded to bfloat16 by its silo (Q8_0, Q3_K, Q4_K, Q5_K; the same bits as the shared kernels', 16 values a work-item), and Q3_K held on the card as stored (3.44 bits a value) instead of as Q6_K; `0`: the shared kernels' expansion, Q3_K transcoded to Q6_K (--opt-silo-expand) | image h3image |
| `NS_H3I_Q8_PRODUCT` | 1 | MiniMax-H3-Image's Q8_0 file: the block products read the int8 values with their half scales (oneDNN weight decompression in the silo; each matrix repacked once at load, same size), no bfloat16 expansion; `0`: expanded first (--opt-q8-product) | image h3image |
| `NS_H3I_KEEP_REFINER` | 0 | `1`: MiniMax-H3-Image keeps its token refiner on the card from load (1.5 GiB measured on the Q4_K_M file) and saves its load, 0.08 - 0.17 s a picture; unset or `0`: loaded for each picture (--opt-keep-refiner) | image h3image |
| `NS_H3I_PROFILE` | unset | Debug: MiniMax-H3-Image prints each denoiser step's time by stage (norm, qkv, rope, attention, out, gate, fc1, swiglu+fc2, head) and, for a GGUF, the k-quant expansion alone; the queue is drained between stages, so the step is a little slower (--opt-profile) | image h3image |
| `NS_H3I_CHECK_SEED` | 3 | Debug: the seed `image check` draws MiniMax-H3-Image's noise from (reference/h3-image/ref.py's `--seed`) | image h3image (check) |
| `NS_H3I_LORA_STRENGTH` | 1 | the strength of MiniMax-H3-Image's card LoRA (role `lora`: the pDMD 2-step LoRA on `minimax-h3-image-pdmd2*`), on the side path; other values scale the distillation (--opt-lora-strength) | image h3image |
| `NS_H3I_STEPS` | 6 | MiniMax-H3-Image's default steps (6: the heads' own grid; the pDMD 2-step cards and LoRA: 2); a request's `steps` first, then this as a request option a LoRA card brings (--opt-steps) | image h3image |
| `NS_H3I_SHIFT` | unset | MiniMax-H3-Image samples on ComfyUI's shifted flow schedule (MiniMaxH3SigmaShift shift_video + the simple scheduler: 2 steps at 12 -> 1, 0.923, 0) instead of the heads' grid; the heads stay weighted by their grid. The pDMD 2-step cards and LoRA: 12; a request's `shift` first (--opt-shift) | image h3image |
| `NS_H3I_HEADS` | bank | MiniMax-H3-Image's output heads: `bank` (the six weighted by the grid each step spans, as ComfyUI) or `first` (head 0 alone: the diffusers route, whose converted transformer keeps one head) (--opt-heads) | image h3image |
| `NS_H3I_TEXT_CACHE` | 0 | MiniMax-H3-Image keeps the text encoder's result and the token refiner's output for the last N prompts (with their pictures; on the card: 1 - 17 MB each): a repeated prompt (another seed or size, a polish pass, an edit of the same picture) skips the 32B encoder; `0`: off; the 2-step cards: 8 (--opt-text-cache) | image h3image |
| `NS_H3I_IMAGE_CACHE` | 0 | MiniMax-H3-Image keeps the VAE latents of the last N pictures at each size and use (an edit's references, an img2img start; host memory, 0.4 MB at 1 MP): an edit of the same picture skips the VAE encoder; `0`: off; the 2-step cards: 8 (--opt-image-cache) | image h3image |
| `NS_H3I_MIN_AREA` | 4194304 | MiniMax's `min_generation_area` (the model card, diffusers' MiniMaxH3ImagePrepareCanvasStep): a MiniMax-H3-Image picture smaller than this many pixels is drawn on a canvas of this area at its aspect (sides scaled by sqrt(area / (w h)), rounded to 32) and resized back with Lanczos. Below ~4 MP the model leaves a fine 16-pixel grid on flat areas (the float32 reference too: docs/ports/minimax-h3-image.md); `1024`: off, drawn at the size asked (1 MP is then 4x cheaper). A request's `min-area` or `min_generation_area` option first (--opt-min-area) | image h3image |
| `NS_H3I_LIVE_SIZE` | 1024x1024 | Debug: the canvas of `image check --stages live` (a live editor's request sequence through MiniMax-H3-Image, each request timed) | image h3image (check) |
| `NS_H3I_BENCH_SIZES` | 1024x1024,2048x2048,2912x2912,4096x4096 | Debug: the canvases of `image check --stages bench` (MiniMax-H3-Image: one picture per size and step count, the model loaded once) | image h3image (check) |
| `NS_H3I_BENCH_STEPS` | 2,3,4 | Debug: the step counts of `image check --stages bench` | image h3image (check) |
| `NS_QI_*` | - | every NS_QI_ setting in nextsycl.conf is passed to the image server | cli (image serve) |
| `NS_QI_DUMP` | off | Debug: a directory: what the denoiser is given (embeds, pads, cond latents, noise) written there as raw float32 files | image qwenimage21 |
| `NS_QI_INT8` | 0 | 1: the DiT's block matrices in int8 ConvRot (~1.4x a step, half the VRAM) (--opt-int8) | image qwenimage21 |
| `NS_QI_KV8` | auto | The prompt's and an edit's pictures' k\|v rows, kept for every step, in 8 bits (a scale per head and row: a third of half's bytes). auto: only when half would not fit beside the model now (an edit's 1 MP picture at 640x352 needed 11.2 GiB in half); 1: always; 0: never (--opt-kv8; per request `kv8` too) | image qwenimage21 |
| `NS_QI_MEM` | off | Debug: set: the card's free memory at points of a run (the GPU waited for first), each phase's lowest printed with each picture's time (what a size needs beside the loaded model); `2`: every probe, with the VAE's convolutions and norms named | image qwenimage21 |
| `NS_QI_VAE_ROOM_GIB` | the card's free memory less 1.5 GiB | Debug: the room (GiB) the VAE decode plans for: under what the whole picture's up path needs, it decodes in bands of latent rows (with the rows its convolutions reach each side) - to check the banded decode at sizes that fit whole | image qwenimage21 |
| `NS_QI_PROFILE` | off | Debug: set: a GPU wait after each named step, the totals printed (slower; shows where the time goes) | image qwenimage21 |
| `NS_QI_SIGMAS` | the model's own schedule | a few-step preset: noise levels from 1 down, comma separated (their count is the steps) (--opt-sigmas; per request too) | image qwenimage21 |
| `NS_QI_SIGMA_SHIFT` | dynamic | dynamic: the picture size's shift on the NS_QI_SIGMAS levels; none: as given (--opt-sigma-shift; per request too) | image qwenimage21 |

## Video

The video daemon and the studio (`nextsycl video`) and the H3 engine (`video/h3`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `H3_*` | - | every H3_ setting in nextsycl.conf is passed to the video daemon's container (and set before the GPU opens) | cli (video serve), video |
| `H3_STALL_S` | 1200 | the studio's watchdog: a running job that writes nothing this many seconds is stopped | studio |
| `H3_RESIDENT_BLOCKS` | all on the card | keep only the first N denoiser blocks on the card and read the rest from the int8 file as each runs (one card copy, ~0.4 GB a block; the page cache keeps the file hot). 0: every block streamed - the card for the activations of Open-H3-Regenerate-2K's 2560x1440 sequences (the minimax-h3-regen2k-ic card) (--opt-resident-blocks) | video h3 |
| `H3_TE_PIN` | 1 | 0: no pinned host copy of the text encoder between clips (two pinned layer slots instead) (--opt-te-pin) | video h3 |
| `H3_PROMPT_CACHE` | ~/.cache/nextsycl/h3-prompts | where the stand-in text encoder's conditioning is kept by prompt (keyed on the donor, key and sink files and the text: crates/h3/src/standin.rs) | video h3 |
| `H3_TE_PIN_LOCK` | /tmp/h3-te-pin.lock | the lock file that lets one worker a host hold the pinned text-encoder copy | video h3 |
| `H3_THREADS` | 8 | threads reading the checkpoint at load (--opt-threads) | video h3 |
| `H3_MPEG` | 0 | 1: MPEG-Diffusion - every generate job from text alone runs the two-track sampler (half resolution, then full-resolution tokens on the region the region head picks; crates/h3/src/mpeg.rs, docs/ports/mpeg-diffusion.md); needs the card's mpeg-maps and region-head files and opens the H3 silo (its gather) on the core's queue; a request's `"mpeg": false` runs it at full resolution (the minimax-h3-mpeg card; --opt-mpeg) | video h3 |
| `H3_MPEG_SWITCH` | 16 | with H3_MPEG: half-resolution steps before the region joins, of the schedule's (20 by default) (--opt-mpeg-switch; job key mpeg_switch) | video h3 |
| `H3_MPEG_HR_STEPS` | 6 | with H3_MPEG: two-track steps after the switch, linear in sigma to 0 (0: the schedule's rest) (--opt-mpeg-hr-steps; mpeg_hr_steps) | video h3 |
| `H3_MPEG_ALPHA` | 0.5 | with H3_MPEG: the region's threshold m + alpha (p - m) over the smoothed head scores (higher: a smaller region) (--opt-mpeg-alpha; mpeg_alpha) | video h3 |
| `H3_MPEG_FLOOR` | none | with H3_MPEG: a clip whose 99th-percentile smoothed score is under this stays half resolution (--opt-mpeg-floor; mpeg_floor) | video h3 |
| `H3_MPEG_FEATHER` | 4 | with H3_MPEG: the paste's ramp inside the region's edge, in full-res latent pixels (--opt-mpeg-feather; mpeg_feather) | video h3 |
| `H3_VAE_ATTN_PER_TILE` | off | 1: the video decoder's attention a tile at a time (--opt-vae-attn-per-tile) | video h3 |
| `H3_REGEN_VAE` | standard | regen2k's decoder: `fast` - Open-H3-Regenerate-2K's fast decoder (the card's fast-vae file, crates/h3/src/fastvae.rs; needs the H3 video silo, dist/silo/libnextsycl-h3.so, and falls back to the video decoder without it or without the room) - or `standard`, the H3 video decoder; a request's `regen_vae` overrides (--opt-regen-vae; the minimax-h3-regen2k-ic card) | video h3 |
| `H3_REGEN_LORAS` | side | regen2k's LoRAs (HyperFlow, LMS Sharp, the IC LoRA): `side` - beside the int8 blocks, two thin products per LoRA and linear - or `merge` - merged into each streamed block's int8 copy before it runs (the delta B (A H) by the shared linear, each row quantized again by the H3 video silo's `requant`; needs streamed blocks and the silo); a request's `regen_loras` overrides (--opt-regen-loras; the minimax-h3-regen2k-ic card; docs/ports/open-h3-regenerate-2k.md) | video h3 |
| `H3_PI_REFS` | 0 | EXPERIMENTAL: 1 lets reference pictures, clips and voices through to a pi-H3 adapter - the adapter over the Ref2VA denoiser, which it was not trained on (docs/ports/pi-h3.md "Over Ref2VA"; --opt-pi-refs) | video h3 |
| `H3_MOE` | 1 | with a card's `experts` file (minimax-h3-moe, minimax-h3-ref2va-moe): 1 runs blocks 15-34's MLP on the Agnes shared + 8 routed experts, 0 on the dense MLP (the base model from the same card: an A/B; docs/ports/h3-moe.md; --opt-moe) | video h3 |
| `H3_MOE_RESIDENT` | 0 | with the experts: the first N MoE blocks' experts kept on the card (0.79 GiB each); the rest stay in pinned host memory and go to one of two card slots while the block before runs (--opt-moe-resident) | video h3 |
| `H3_PI_CURVE` | unset | EXPERIMENTAL: with a pi-H3 adapter over the Ref2VA denoiser, the FL2VA checkpoint whose `adaln_t_table` (the timestep curve the adapter's AdaLN projections are on) replaces the base's (--opt-pi-curve) | video h3 |
| `H3_PI_STEPS` | from the file name | a pi-H3 adapter's step count (2 or 4: LakonLab's max_raw_t 0.93 / 0.96, final step 0.6); read when the card names an `adapter` file (Lakonik/pi-H3; crates/h3/src/piflow.rs), else from its name (`pi_h3_2step_...`) - a request's steps are set aside for it (--opt-pi-steps; the minimax-h3-pi-* cards) | video h3 |
| `H3_DECODE_FRAMES` | unset | a path: the decode job also writes its frames there as a check dump (`images` [F, H, W, 3], float32 in [0, 1]) - for comparing one decoder with another through the decode job's `check` | video h3 |
| `H3_VAE_FLOAT32` | off | 1: every tile of the fp16 video decoder in float32 (~8x slower; for checks). Without it, only a tile that comes out non-finite in half precision is decoded again in float32, and the job log names it | video h3 |
| `NS_VIDEO_CHARACTERS` | docs/video/characters.example.json | characters for the speech tool | cli (video tools) |
| `NS_VIDEO_DOOR` | 127.0.0.1:8000 | the front door the studio asks which cards a pin or hold has and the host's free memory (`--door` wins; off: none) | studio |
| `NS_VIDEO_ENGINES` | none | the video daemon's other models, space-separated registry ids (serve: the enabled video models decide) | cli (video start), serve |
| `NS_VIDEO_GPUS` | all | the video daemon's GPUs, e.g. "0 1" (serve: the enabled video models' GPUs) | cli (video start) |
| `NS_VIDEO_GPUSTAT` | /run/gpustat.json | the GPU telemetry file (`nextsycl gpustat`, root: every user's processes) the studio reads; the front door plans loads with its `vram_used_mb` per card where it sees more than its own sampler | cli (video serve), studio, serve |
| `NS_VIDEO_GPU_LOCK` | none | a lock file shared with the card's other users (mounted, passed as --gpu-lock) | cli (video start) |
| `NS_VIDEO_HTTPS_PORT` | the studio's port + 1 (8090 -> 8091) | the studio's HTTPS port beside the plain one (`video studio --https-port` wins; 0: no HTTPS): the same routes, a self-signed certificate kept in `<--dir>/tls/`, `GET /cert.pem` on both ports. `video serve` passes it on, or its port + 1 unless another service of the box has that port (8095 + 1 is `NS_IMAGE_PORT2`'s: then none) | studio, cli (video serve) |
| `NS_VIDEO_IDLE` | 600 | seconds without a job before a video worker unloads and lets its card go (0: never) | cli (video start) |
| `NS_VIDEO_LISTEN` | 127.0.0.1 | the studio's address | cli (video serve) |
| `NS_VIDEO_LLM_MODES` | none | the studio's chat modes file (the language models it switches) | cli (video serve), studio |
| `NS_VIDEO_LLM_SWITCHER` | none | a model switcher URL: its chat model stops before a video load on a shared card and comes back after | cli (video start) |
| `NS_VIDEO_MEMINFO` | /proc/meminfo | where the studio reads MemAvailable when the door has not said (tests give a file) | studio |
| `NS_VIDEO_MODEL` | the first video model | the model jobs get unless they name one: a registry id (serve: the enabled video models decide) | cli (video start), serve |
| `NS_VIDEO_MODELS_DIR` | none | a directory mounted as /models in the video container: what clips, templates and scene files name as /models/... (upscalers, LoRAs) | cli (video start) |
| `NS_VIDEO_OUT` | ~/.local/share/nextsycl/video | where clips go | cli (video), studio |
| `NS_VIDEO_PORT` | 8095 (`video serve`); the front door assumes 8090 | the studio's port | cli (video serve), serve |
| `NS_VIDEO_SHARED_GPUS` | none | GPUs shared with the chat model: a clip there stops chat first | cli (video start) |
| `NS_VIDEO_STUDIO` | http://127.0.0.1:8095 | the studio the video tools talk to | cli (video tools) |
| `NS_VIDEO_STUDIO_DIR` | ~/.local/share/nextsycl/studio | the studio's state (queue, projects, plan.json) | cli (video serve, plan), studio |
| `NS_VIDEO_TEMPLATES` | none | prompt templates for the studio | cli (video serve), studio |
| `NS_HV15_CFG` | 1 | HunyuanVideo-1.5's classifier-free guidance scale: 1 one pass a step (the cfg-distilled card), 6 the base card's (a second pass over the negative prompt, default empty); a request's `cfg` first (--opt-cfg) | video hunyuanvideo15 |
| `NS_HV15_STEPS` | 50 | HunyuanVideo-1.5's steps when a request does not say (the cfg-distilled model needs its 50) (--opt-steps) | video hunyuanvideo15 |
| `NS_HV15_SHIFT` | 5 | HunyuanVideo-1.5's schedule shift (the 480p T2V cards' 5; the step-distilled I2V's 7) (--opt-shift) | video hunyuanvideo15 |
| `NS_HV15_ATTN` | half | HunyuanVideo-1.5's attention: `half` (the silo's, ARK's half flash: the same bits as the shared kernel), `half:N` (its tile N, 0 - 4: debugging), `shared` (the shared kernels' call), `sage` (SageAttention v1, int8 q and k: 1.5x the attention, 1.3x the clip; approximate - docs/ports/hunyuanvideo15.md); a request's `attention` first (--opt-attention) | video hunyuanvideo15 |
| `NS_HV15_CACHE` | off | HunyuanVideo-1.5's step caching: `deepcache` (upstream's: steps 11 - 44 of 50 reuse block 53's input but every 4th - 25 of 50 cached, 1.9x the steps; scaled to other step counts), `deepcache:START,END,INTERVAL[,BLOCKS]`; approximate; a request's `cache` first (--opt-cache) | video hunyuanvideo15 |
| `NS_HV15_PROFILE` | unset | Debug: 1 = HunyuanVideo-1.5 drains the queue between the parts of a DiT pass and logs each part's device time a step after the steps (slower) | video hunyuanvideo15 |
| `NS_C3_CFG` | 6 | Cosmos3-Nano's guidance scale (the model card's 6: a second pass over the negative prompt, on the second card when there is one; 1: one pass a step); a request's `cfg` first (--opt-cfg) | video cosmos3 |
| `NS_C3_STEPS` | 35 | Cosmos3-Nano's steps when a request does not say (the model card's 35) (--opt-steps) | video cosmos3 |
| `NS_C3_SCHEDULE` | karras | Cosmos3-Nano's sigmas: `karras` (the shipped scheduler config: karras 200 -> 0.147 as flow sigmas, what the diffusers example runs) or `flow` (linspace shifted by NS_C3_SHIFT: the served defaults'); a request's `schedule` first (--opt-schedule) | video cosmos3 |
| `NS_C3_SHIFT` | 10 | Cosmos3-Nano's flow-schedule shift (karras ignores it, as diffusers does) (--opt-shift) | video cosmos3 |
| `NS_C3_SOUND` | on | Cosmos3-Nano makes the clip's sound with the video (`off`: video alone, no sound tokens) (--opt-sound) | video cosmos3 |
| `NS_C3_GEN` | exact | Cosmos3-Nano's generation-pathway weights: `exact` (the official bfloat16 shards as half, when the card's shards are there) or `int8` (the packed file's int8 rows); the prompt pathway is int8 either way (--opt-gen) | video cosmos3 |
| `NS_C3_MM` | half | Cosmos3-Nano's generation-pathway products: `half`, `int8` (the packed int8 rows on the int8 matrix engine, activations quantized a row at a time - nsd_int8_linear: faster, approximate; 6.5 GB less on the card) or `w8` (the packed rows widened to half inside oneDNN's product: the silo's weight-only int8, 6.5 GB less) (--opt-mm) | video cosmos3 |
| `NS_C3_NEGATIVE` | nvidia | Cosmos3-Nano's negative prompt when a request gives none: `nvidia` (NVIDIA's recommended one - the card's assets/negative_prompt.json, as json.dumps writes it) or `empty` (the pipeline's default) (--opt-negative) | video cosmos3 |
| `NS_C3_CACHE` | off | Cosmos3-Nano's step caching (DeepCache over the layer stack; approximate: docs/ports/cosmos3-nano.md): `off`, `deepcache` (steps 30-90%, every 3rd step full, layers 1-34's change reused), `deepcache:START,END,INTERVAL,A,B`; a request's `cache` first (--opt-cache) | video cosmos3 |
| `NS_C3_SPLIT` | thread | Cosmos3-Nano on two cards: the second card's guidance pass in its own process (`process`: this program again with NS_C3_WORKER) or a thread of this one (`thread`) (--opt-split) | video cosmos3 |
| `NS_C3_WORKER` | unset | set by the cosmos3 engine on the process it starts for its second card (worker.rs: the pass over pipes); not for users | video cosmos3 |
| `NS_C3_WORKER_EXE` | this program | the program the cosmos3 engine starts as its second card's worker | video cosmos3 |
| `NS_C3_PACKED` | the `denoiser` file | Cosmos3-Nano's packed transformer (int8 rows: `nextsycl video cosmos3-pack`; the card's made-locally part `{packed}`) | video cosmos3 |
| `NS_C3_FPS` | 24 | Cosmos3-Nano's frame rate (it sets the vision tokens' time positions and the duration sentence) (--opt-fps) | video cosmos3 |
| `NS_C3_TEMPLATES` | on | Cosmos3-Nano appends the pipeline's duration and resolution sentences to both prompts (`off` for NVIDIA's JSON prompts) (--opt-templates) | video cosmos3 |
| `NS_MR_MODE` | distilled | MovieRoll's sampling chain, the card's file's: `distilled` (the 5-step ladder, no guidance) or `base` (50 steps, 10 a round, AnnealCFG 4 -> 1 over an empty negative prompt) (--opt-mode) | video movieroll |
| `NS_MR_CONTEXT_NOISE` | 0.15 (base 0.05) | MovieRoll's context noise: the clean history re-noised by this sigma before it enters the KV cache (distilled t2v 0.15, i2v 0, base 0.05: upstream's released values); a job's `context_noise` first (--opt-context-noise) | video movieroll |
| `NS_MR_THRESHOLD` | 18 | MovieRoll: cached chunks that trigger a KV recompute (the first chunk, every event's middle and the 3 newest re-encoded; 2 to 40); a job's `threshold` first (--opt-threshold) | video movieroll |
| `NS_MR_ATTN` | half (the cards: sage) | MovieRoll's attention: `half` (the silo's half flash over queries and keys apart), `sage` (int8 q and k: approximate - the cards' default, 1.25x the denoise, docs/ports/movieroll.md), `shared` (the shared kernels'); a job's `attention` first (--opt-attention) | video movieroll |
| `NS_MR_KV` | auto | MovieRoll's KV cache of the history: `half`, `int8` (K and V int8 with a float32 scale a row and head: half the memory, ~5.8 instead of 11.5 GiB at 864 x 480), `auto` (half when the film fits the card with it - the passes, the decode and the card's last 1.5 GiB counted - else int8; a film that fits neither is refused as too long, with the most that fits); a job's `kv` first (--opt-kv) | video movieroll |
| `NS_MR_PRODUCTS` | half | MovieRoll's DiT video MLP: `half` (the Q8_0 matrices widened inside the product) or `int8-mlp` (int8 x int8 on the silo, the input and the matrix turned by Hadamard blocks of 256 and quantized a row: approximate - docs/ports/movieroll.md) (--opt-products) | video movieroll |
| `NS_MR_PROFILE` | unset | MovieRoll (profiling): 1 times a pass's stages and the decoder's levels, the queue drained at each (slower: for the breakdown only), logged at the film's end | video movieroll |
| `NS_MR_IMAGE` | 0 | MovieRoll: 1 loads the VAE's encoder (the image-to-video card: the picture is the film's first chunk); 0 leaves it out (0.7 GiB) (--opt-image) | video movieroll |

## Audio

ACE-Step 1.5 (`NS_ACE_`), YuE2 (`NS_YUE2_`), MiniMax Music 3 (`NS_MM3_`), Qwen3-TTS (`NS_Q3T_`), Libra-TTS (`NS_LIBRA_`), Sophon-Realtime (`NS_SOPHON_`), Haru-4B (`NS_HARU_`), VoxCPM2 (`NS_VCP_`), AuK (`NS_AUK_`), Whisper (`NS_WH_`), MOSS-SoundEffect (`NS_MSFX_`). A per-request option's variable is only its name: it rides in the request (`"options"`), the engine does not read the environment for it.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_AUDIO_OUT` | ~/.local/share/nextsycl/audio | where songs, speech and saved voices are kept | cli (audio), serve |
| `NS_BLOB_OUT` | ~/.local/share/nextsycl/blobs | where the front door keeps what POST /rpc/blob.upload received, by id (an XXH3-128 hash of the bytes); a made file is registered where it is, nothing copied (docs/api/blob.md) | serve |
| `NS_MEDIA_ROOTS` | the blob store and the kinds' output directories | colon-separated directories an audio / image / model3d server may read an `nsfile:<path>` from (the front door names blobs, uploads and inline files to a server by path instead of carrying base64); set by the launcher, which mounts them read-only into the server's container; never set by hand | audio, image, model3d |
| `NS_VOICE_TRANSCRIBE` | 1 | the front door hears each saved voice that has no text or no word times (never heard) once with the enabled recogniser (Whisper large-v3-turbo: an `audio.transcribe` job labelled "voice transcript: NAME", priority -5, one at a time; a minute after the start, then every 10 min, and at once after `audio.voices.add` without text) and keeps the transcript with it: `text` filled when it had none (a text given stays), `words` (their times: an in-context clone cuts the recording between two words and takes that part's transcript from them), `transcribed` {model, at, text}; 0: the voices are left as they are | serve |
| `NS_YUE2_DUMP` | off | Debug: a folder to write each song's abc.u32, codes.u32 and latents.f32 into (raw little-endian), to compare runs stage by stage, and chunks.txt (the flow's chunks, first and end frame a line) | audio yue2 |
| `NS_YUE2_ACT` | half | the flow's and prefill's product inputs: half, or bf16 with NS_SILO=0 only (coarser: oneDNN's product stays in the type) | audio yue2 |
| `NS_YUE2_MIN_CODES` | 200 | Debug: the song may not end before this many codes: the worst case (15000, the 600 s cap; 9000 = 360 s), for measuring memory | audio yue2 |
| `NS_YUE2_SS2_ANGLES` | bf16 | Debug: SheetSage2's rotary table: bf16 (upstream's transcribe, under bf16 autocast), or fp32 (a reference dumped without autocast) | audio yue2 |
| `NS_YUE2_COT` | full | what YuE2 writes before the music: full (a melody and chords score), melody, off (--opt-cot; a request's `cot` wins) | audio yue2 |
| `NS_MSFX_SHIFT` | 5.0 | MOSS-SoundEffect: the flow-match schedule's shift (sigma_shift: s' = k s / (1 + (k - 1) s)) (--opt-shift; a request's `shift` first) | audio mosssfx |
| `NS_MSFX_SUFFIX` | 1 | MOSS-SoundEffect: 0 leaves the prompt without the " duration: X.Xs" the pipeline appends (as in training) (--opt-duration-suffix) | audio mosssfx |
| `NS_MSFX_DECODE_MARGIN` | 16 | MOSS-SoundEffect: latent frames past the seconds asked that the VAE decodes (its receptive field: the same samples as the whole latent's decode, docs/ports/moss-soundeffect.md); `full` decodes the whole 30 s latent as the pipeline does (--opt-decode-margin) | audio mosssfx |
| `NS_MSFX_DT` | f16 | MOSS-SoundEffect: the DiT's matrices and products on the card, `f16` (half, from the checkpoint's float32), `bf16` (as the reference's bfloat16 autocast; the shared kernels) or `int8` (the step's products as int8 rows over a float32 scale a row, turned by Hadamard blocks of 256 as the shared int8 product turns the activations, which it quantizes a row: 1.1 GiB less on the card, the whole clip 1.4e-2 from upstream against 2.5e-3, and on the B65 slower - 15.5 s a clip against 13.3; docs/ports/moss-soundeffect.md) (--opt-dit-dtype) | audio mosssfx |
| `NS_MSFX_DIT_KERNELS` | silo | MOSS-SoundEffect: a DiT step on the silo's kernels (`silo`: one q k v product, the GELU and the gated residual adds as the products' epilogues, the layer norms a sub-group a row, the q / k RMS norms and rotary positions one pass; half or int8) or the shared nsd ones (`shared`: a pass each, as before 2026-12-24); without the silo, or with bf16, the shared ones (--opt-dit-kernels) | audio mosssfx |
| `NS_MSFX_ATTN` | flash | MOSS-SoundEffect: the DiT's self-attention through the flash kernel a branch at a time on q k v where the product left them (`flash`), or oneDNN's batched kernel over both branches, copied to its layout (`batch`, as before 2026-12-24) (--opt-attention) | audio mosssfx |
| `NS_MSFX_GRAPH` | 0 | MOSS-SoundEffect: 1 records a DiT step as a command graph at the second step of each request and replays it (the silo's graph calls; oneDNN's products and the flash kernel record fine) - measured no faster on the B65 (13.27 s a clip either way: the step is the card's work, its ~400 launches already hidden behind it), so off; off while profiling; a recording that fails falls back for good, with a line on stderr (--opt-graph) | audio mosssfx |
| `NS_MSFX_PROFILE` | off | MOSS-SoundEffect (profiling): set: each part of a DiT step timed with the queue drained after it (slower; no graph), the milliseconds a step on stderr after each request (--opt-profile) | audio mosssfx |
| `NS_MSFX_TE_DT` | f16 | MOSS-SoundEffect: the text encoder's matrices and products, `f16` (converted to half from the bfloat16 checkpoint: rel 8e-4 against the float32 reference, bf16 1.2e-2) or `bf16` (as shipped); the products into the residual stream write float32 either way (--opt-te-dtype) | audio mosssfx |
| `NS_MSFX_VAE_SILO` | 1 | MOSS-SoundEffect: 0 runs the DAC decoder's convolutions on the shared kernels' plain loops instead of the silo's oneDNN primitives (for an A/B; much slower) | audio mosssfx |
| `NS_MSFX_VAE_FPMATH` | strict | MOSS-SoundEffect's silo: the DAC decoder's oneDNN convolutions computed in `strict` float32 (default), or `tf32`, `bf16`, `f16` (narrower, faster, not checked) | audio mosssfx |
| `NS_AUK_TILES` | 1 | the VAE's decoder and encoder over windows of one fixed length, so their kernels are made once (at load) and not for every request's and recording's length (~1 s each); 0: all at once | audio auk |
| `NS_AUK_CACHE` | 8 | recordings whose audio-tower rows and VAE statistics are kept (a repeat voice skips ~1.4 s of its prompt); 0: none | audio auk |
| `NS_AUK_FUSE` | 1 | the flow's small element-wise ops in the silo's fused kernels (a gated add with the next adaptive layer norm and the product's half result read as it is; q and k's norm and rotary rotation in one launch); 0: the shared kernels (the silo's convolution stays) | audio auk |
| `NS_AUK_INT8` | 0 | the flow transformer's attention and MLP matrices in int8 ConvRot (the `auk-int8` card sets it): less video memory and faster flow steps, a quality trade (see docs/ports/auk.md) | audio auk |
| `NS_AUK_PROFILE` | 0 | Debug: 1 prints a table of seconds a part (each op drained, so slower); steps prints the stage and flow step times only | audio auk |
| `NS_AUK_REPEAT` | 1 | Debug: the one request made N times, each timed on stderr (the first pays the kernels' first use) | audio auk |
| `NS_AUK_REPEAT_VARY` | off | Debug: 1 makes each repeat a little longer with a shorter recording (the lengths a server meets) | audio auk |
| `NS_AUK_SPEED` | 1.0 | the per-request option speed's name: a length guessed from the recording's transcript (or the text alone) is divided by it - above 1, faster speech; a request's options only, the variable itself is not read (--opt-speed) | audio auk |
| `NS_AUK_SWAY` | -1 | the per-request option sway's name: the sway coefficient bending the sampling times toward the start (the release's -1; 0 an even grid); a request's options only, the variable itself is not read (--opt-sway) | audio auk |
| `NS_ACE_CHECKPOINT` | acestep-v15-turbo | the ACE-Step DiT checkpoint a model directory loads (acestep-v15-base: the base model, for lego) | audio acestep |
| `NS_ACE_DCW` | the turbo's: 1, the base's: 0 | the wavelet-domain correction of each step (DCW; as the reference: on for turbo) (--opt-dcw) | audio acestep |
| `NS_ACE_DECODE_CHUNK` | by the card | the VAE decode's window in latent frames, 128-512 (the reference's for the card's free memory: 256 from 12 GB, 128 below) (--opt-decode-chunk) | audio acestep |
| `NS_ACE_NORMALIZE` | 1 | 0: the song is not brought to a -1 dB peak (--opt-normalize) | audio acestep |
| `NS_ACE_PLANNER` | on | 0: the 5 Hz planner LM is not loaded (no `planner` requests; less VRAM) | audio acestep |
| `NS_ACE_SHIFT` | 3.0 | the schedule's shift (t' = s t / (1 + (s - 1) t)) (--opt-shift) | audio acestep |
| `NS_ACE_VAE_SAMPLE` | 1 | 0: a recording's VAE posterior taken at its mean, not sampled as the reference (--opt-vae-sample) | audio acestep |
| `NS_ACE_VAE_SILO` | 1 | 0: the VAE's convolutions on the shared kernels' plain loops (nsd_conv1d), not the silo's oneDNN ones (libnextsycl-acestep.so) - the A/B's other side, many times slower | audio acestep |
| `NS_ACE_VAE_FPMATH` | strict | the silo's convolutions: strict (float32), or tf32 / bf16 / f16 (oneDNN may compute narrower; not exact) - an experiment | audio acestep (silo) |
| `NS_ACE_VAE_PROFILE` | 0 | Debug: 1 waits for and times each VAE operation, by kind (the vaebench stage logs the table; every song slower) | audio acestep |
| `NS_MM3_*` | - | every NS_MM3_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_MM3_DIT_INT8` | 0 | 1: the flow transformer's block matrices in int8 ConvRot (--opt-dit-int8) | audio minimaxmusic3 |
| `NS_MM3_FPMATH` | strict | the decoder's oneDNN convolutions' math: strict (float32), f16, bf16 or tf32 | kernels:audio (minimaxmusic3) |
| `NS_MM3_INT8` | 0 | 1: the language model and depth decoder in int8 (half the VRAM, ~1.7x the frames a second) (--opt-int8) | audio minimaxmusic3 |
| `NS_MM3_NSD_CONV` | 0 | Debug: 1: the vocoder on the shared plain-loop convolutions (exact float32, slow) instead of oneDNN's | audio minimaxmusic3 |
| `NS_LIBRA_*` | - | every NS_LIBRA_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_LIBRA_GREEDY` | 0 | the per-request option greedy's name: always the most likely code (top-k 1, no repetition penalty); a request's options only, the variable itself is not read (--opt-greedy) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_TEMPERATURE` | 0.5 | the per-request option temperature's name: the first and the residual codes' temperature; a request's options only (--opt-temperature) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_TOP_K` | 50 | the per-request option top-k's name: the first code's top-k; a request's options only (--opt-top-k) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_PACE` | - | the per-request option pace's name: slow / fast, with a style (instructions); a request's options only (--opt-pace) | audio qwen3tts (libra-tts) |
| `NS_MING3_TASK` | - | the per-request option task's name: tts, design, freeform, ip, basic, emotion or dialect (by default from what the request carries); a request's options only (--opt-task) | audio ming3 |
| `NS_MING3_EMOTION` | - | the per-request option emotion's name: 高兴 / 悲伤 / 愤怒 / 恐惧 / 厌恶 / 惊讶 / 中性; a request's options only (--opt-emotion) | audio ming3 |
| `NS_MING3_SPEED` | - | the per-request option speed's name: 慢速 / 中速 / 快速 (with pitch and volume); a request's options only (--opt-speed) | audio ming3 |
| `NS_MING3_PITCH` | - | the per-request option pitch's name: 低 / 中 / 高; a request's options only (--opt-pitch) | audio ming3 |
| `NS_MING3_VOLUME` | - | the per-request option volume's name: 低 / 中 / 高; a request's options only (--opt-volume) | audio ming3 |
| `NS_CV_STEPS` | - | the per-request option steps: the flow's Euler steps (the checkpoint's 10); a request's options only (--opt-steps) | audio cosyvoice3 |
| `NS_CV_CAMPP` | - | `host`: the speaker model (campplus.onnx) runs on the host instead of the card | audio cosyvoice3 |
| `NS_CV_TIMES` | - | `1`: the voice conversion prints the flow's and the vocoder's times to stderr | audio cosyvoice3 |
| `NS_SVC_STEPS` | 30 | the per-request option steps: the diffusion's Euler steps (Seed-VC's demo uses 30; 10 is its command line's default); a request's options only (--opt-steps) | audio seedvc |
| `NS_SVC_CFG` | 0.7 | the per-request option cfg_rate's name: the guidance rate (inference_cfg_rate), 0 off; a request's options only (--opt-cfg_rate) | audio seedvc |
| `NS_SVC_PITCH_SHIFT` | 0 | the per-request option pitch_shift's name: semitones to shift the melody by (-24 to 24), on top of the register match; a request's options only (--opt-pitch_shift) | audio seedvc |
| `NS_SVC_AUTO_F0` | true | the per-request option auto_f0_adjust's name: move the source's voiced pitch to the target's median (true) or keep its register (false); a request's options only (--opt-auto_f0_adjust) | audio seedvc |
| `NS_SVC_TIMES` | - | `1`: the singing conversion prints its stage times to stderr | audio seedvc |
| `NS_MING3_DIALECT` | - | the per-request option dialect's name: cantonese or chuanyu dialect; a request's options only (--opt-dialect) | audio ming3 |
| `NS_MING3_SPLIT` | 24 | the per-request option split's name: the text is cut into fragments of about this many words or characters, each made on its own; a request's options only (--opt-split) | audio ming3 |
| `NS_MING3_TRIM` | 1 | the per-request option trim's name: 0 keeps the silence the model leaves after each fragment (1 cuts it to 0.3 s, as the reference); a request's options only (--opt-trim) | audio ming3 |
| `NS_MG3_FAST` | 1 | 0: the engine's own per-launch step instead of the silo's fused one (the silo's ops unused; a check of the silo's) | audio ming3 |
| `NS_MG3_GRAPH` | 1 | 0: the silo's kernels launched one by one instead of replayed as command graphs | audio ming3 |
| `NS_MG3_PROFILE` | 0 | 1: time each kernel of a frame (and of the prompt's layers), printed at the end; the frame runs ungraphed with a sync after each kernel | audio ming3 |
| `NS_MG3_XMX` | 0 | 1: the flow transformer's and aggregator's products on the matrix engines (DPAS) with half activations - an opt-in precision change (docs/ports/ming3-tts.md "Round 2"); needs the silo | audio ming3 |
| `NS_MG3_INT8` | 0 | 1: the flow transformer's weights as per-row int8 (the matrix-engine product reads them; the half copies are dropped); the `ming3-tts-int8` card sets it; implies the matrix-engine product | audio ming3 |
| `NS_MG3_XKS` | auto | tuning: sub-groups sharing K in the matrix-engine product (1, 2, 4 or 8; auto: 4 for half, enough for ~1,024 sub-groups for int8) | audio ming3 |
| `NS_MG3_XT` | 1 | tuning: 8-row weight tiles a sub-group in the matrix-engine product (1 or 2) | audio ming3 |
| `NS_MG3_XUB` | 2 | tuning: blocks of 32 K a sub-group loads ahead of its DPAS in the matrix-engine product (1, 2 or 4) | audio ming3 |
| `NS_MG3_TIMES` | 0 | 1: print each fragment's set-up, first-steps and per-frame times | audio ming3 |
| `NS_LIBRA_CHECKPOINT` | - | `nextsycl audio voice enroll NAME --arch libra-tts` / `audio libra-fit`: the Ekam/Libra-TTS download (model.safetensors, config.json, tokenizer.json, frontend/, speech_tokenizer/) when no `--dir` / `--model` names it (else the first registered libra-tts model) | cli (audio voice enroll) |
| `NS_LIBRA_CLONING` | 0 | 1: Libra-TTS clones again - a recording (ref_audio, with the optional speaker file), a saved voice's enrolled row, a recording in context. Off by default (the user's decision 2026-12-04; docs/ports/libra-tts.md): the engine refuses them and the card offers neither `clone` nor `enrolled` | audio qwen3tts (libra) |
| `NS_LIBRA_ENROL_MODE` | 0 | Libra's GPU enrolment: the products' oneMKL compute mode - 0 float32, 1 bf16x3, 2 bf16x2, 3 tf32 (faster, less exact; 0 is the one checked against the reference fit) | audio qwen3tts (libra enrol) |
| `NS_LIBRA_ENROLLED` | - | the option enrolled's name: a saved voice's enrolled voice row (`<voice>/enrolled/libra-tts.npy`, [2048] float32) spoken in the voice's place; the audio server sets it for an enrolled saved voice (--opt-enrolled FILE.npy) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_IN_CONTEXT` | 1 for an enrolled saved voice, else 0 | the per-request option in-context's name: with a recording and its transcript, its codec frames ahead of the new ones, the model continuing them (method 3); a request's options only (--opt-in-context) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_CLONE_SCALE` | 1.0 | the per-request option clone-scale's name: a recording's x-vector scaled by this before it takes the voice's place; a request's options only (--opt-clone-scale) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_CODEC` | `<dir>/speech_tokenizer/model.safetensors` | `audio ... --dir DIR` with Libra-TTS's checkpoint: the 12 Hz speech tokenizer's model.safetensors (Qwen3-TTS's; Libra's codec.safetensors is the same decoder relaid) | audio qwen3tts (libra-tts) |
| `NS_LIBRA_SPEAKER` | - | `audio ... --dir DIR` with Libra-TTS's checkpoint: Qwen3-TTS Base's model.safetensors, whose speaker encoder clones a recording (`--ref-audio`) | audio qwen3tts (libra-tts) |
| `NS_Q3T_*` | - | every NS_Q3T_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_Q3T_GREEDY` | 0 | the per-request option greedy's name: most likely code, no repetition penalty; a request's options only, the variable itself is not read (--opt-greedy) | audio qwen3tts |
| `NS_Q3T_INT8` | 0 | 1: the talker's and code predictor's matrices in int8 (less VRAM, faster frames) (--opt-int8) | audio qwen3tts |
| `NS_Q3T_INT8_ROWS` | 0 | 1: int8 with a scale a row (as without the silo), not a scale every 32 weights | audio qwen3tts |
| `NS_Q3T_SPK` | card | `host` runs the speaker encoder (ECAPA-TDNN: Base's clone x-vector, and Libra's x-vector method) on the host, float32 (the reference path); else it runs on the card (the shared speaker-encoder kernels, `ns_audio_spk_*`) | audio qwen3tts |
| `NS_Q3T_PROFILE` | 0 | 1: each request's stages timed on stderr (the request, the prompt's build and prefill, the frames - with the silo the graph's recording and the time a frame; without it each stage synchronised -, the codec) | audio qwen3tts |
| `NS_Q3T_STREAM_FIRST` | 8 | a streamed answer (stream / stream_format) hands out its first sound after this many frames (8: 0.64 s of speech); then at 4x and 16x that, then at every 300-frame codec chunk end (or at once when less than 0.2 s of what was handed out is left to play) | audio qwen3tts |
| `NS_Q3T_STREAM_SCHEDULE` | - | `codec`: the streamed answer's hand-outs at the codec's bucket lengths (the older schedule, which decodes each chunk's start again at every hand-out; the A/B) | audio qwen3tts |
| `NS_Q3T_WARM_ROWS` | 128 | a model's load runs the talker's prefill once at every padded prompt length up to this many rows (0: none), so no request pays a primitive's creation (0.23 s a new length on the B65) | audio qwen3tts |
| `NS_Q3T_PAD_ROWS` | - | 0: the prompt's prefill at its exact row count (not padded to 32, 48, 64, 96, 128 ... rows; the A/B) | audio qwen3tts |
| `NS_Q3T_INT8_KEEP` | - | with int8: a comma list of what stays half (qkv, o, gu, down, head, heads, pred, first=N, last=N): `down` makes int8 closer to half at a few percent of its speed | audio qwen3tts |
| `NS_LIB_FROM_DISK` | unset: the kernel libraries are read from inside the binary | `1`: open `libnextsycl-<kind>.so`, `libdnnl.so.3` and `libnextsycl-flash.so` from the files beside the executable instead (rebuild a kernel without relinking the program) | runtime (every kind) |
| `NS_LIB_DIST` | `dist/` beside the repository | build time: the directory `crates/sys/build.rs` embeds the kernel libraries from | build |
| `NS_FLASH_LIB` | set by the program to the embedded flash-attention library's `/proc/self/fd/N` path; unset: the file beside the kernel library | the path of `libnextsycl-flash.so` the diffusion kernels open | kernels:diffusion |
| `NS_WFE_FROM_DISK` | unset: the front ends are read from inside the binary | `1`: read the pages and modules from `dist/wfe` instead of the embedded copy (edit a page and reload, no rebuild) | serve, studio, image/audio/model3d servers |
| `NS_WFE_DIST` | `dist/wfe` beside the repository | build time: the directory `glue/serve/build.rs` embeds into the binary | build |
| `CARGO_MANIFEST_DIR`, `OUT_DIR` | set by cargo | where `glue/serve/build.rs` finds the repository and writes the list of embedded front-end files | build |
| `NS_MM31_CHUNK` | 4096 | The minimaxm3 engine's prompt pass rows: every pass reads the experts that are off the cards once, so a wider pass reads less per token (--opt-chunk) | llm:minimaxm3 |
| `NS_MM31_SPARSE_ALL` | 0 | 1: the minimaxm3 engine's first three layers take the sparse-attention indexer too (the model config says every layer is sparse; llama.cpp's graph leaves them dense, the reference) (--opt-sparse-all) | llm:minimaxm3 |
| `NS_MM31_VISION` | unset: no pictures | The minimaxm3 engine's vision tower file (the model's mmproj GGUF: `clip.projector_type minimax_m3`, pictures in chat; it needs the silo; named only, never found beside the model: the vision card sets it); 0: none (--opt-vision) | llm:minimaxm3 |
| `NS_MM31_PROFILE_PROMPTS` | 0 | 1: the minimaxm3 engine's prompt passes count toward the expert profile (NS_EXPERT_PROFILE, written when a server stops) too - each token routed to an expert once - not only decode's requests; how the vision card's profile of picture prompts was made | llm:minimaxm3 |
| `NS_MM31_VISION_PIN` | 0 | 1: the minimaxm3 vision tower's matrices (1.6 GiB, bf16) read into pinned host memory at load, so a picture copies them over PCIe instead of reading the file (the vision card sets it, with its pinned experts' budget less as much) (--opt-vision-pin) | llm:minimaxm3 |
| `NS_MM31_VISION_DUMP` | unset | PREFIX: a picture's patches and rows written as raw float32 to PREFIX.patches.f32 and .rows.f32 by the minimaxm3 engine (a check against llama.cpp's mtmd: reference/llama-dump/ns-mtmd-dump.cpp) | llm:minimaxm3 |
| `NS_MM31_VRAM_GIB` | per card: free VRAM less the 1.5 GiB arena, the sessions' caches (the load's token count x 138 KB) and 2.5 GiB | The minimaxm3 engine's budget, per card, for routed experts kept in VRAM (placed at load, hottest first by the expert profile; the rest are read from the file for each pass) (--opt-vram-gib) | llm:minimaxm3 |
| `NS_MM31_PIN_GIB` | MemAvailable less 16 GiB, at most 40 (in all, shared by the cards in proportion to what their VRAM cannot hold); a server passes its own budget, MemAvailable less 14 GiB, which took 43 on hardac1 | The minimaxm3 engine's budget for routed experts kept in pinned host memory (the kernels read them over PCIe) (--opt-pin-gib) | llm:minimaxm3 |
| `NS_MM31_SPLIT` | half the layers | With two GPUs, how many layers the first runs (the minimaxm3 engine's layer split) (--opt-split) | llm:minimaxm3 |
| `NS_MM31_DIRECT` | unset | `1` = expert reads with O_DIRECT always, `0` = through the page cache always; default: the warm tier through the cache, everything else O_DIRECT (--opt-direct) | llm:minimaxm3 |
| `NS_MM31_SPLITREAD` | 8 | Pieces an expert matrix is read in at once by the minimaxm3 engine (each its own request, one thread each), so a miss reads with several requests in flight (--opt-splitread) | llm:minimaxm3 |
| `NS_MM31_LANE` | 1 | The copy lane (0 or 1) the minimaxm3 engine copies pinned and file-read experts into VRAM on, beside the compute queue (--opt-lane) | llm:minimaxm3 |
| `NS_MM31_SPLIT_ATTEND` | 1 | 0: decode passes run the prompt-pass attention kernel instead of the silo's key-split one (--opt-split-attend) | llm:minimaxm3 |
| `NS_MM31_FUSED` | 1 | 0: the minimaxm3 decode experts run as the shared kernels' three products each instead of the silo's fused gate+up and down launches (--opt-fused) | llm:minimaxm3 |
| `NS_MM3S_RPS` | 2 | Debug: output rows a sub-group of the minimaxm3 silo's expert products works at once (1 or 2) | llm:minimaxm3 |
| `NS_MM3S_KU` | 1 | Debug: blocks of a row the minimaxm3 silo's expert products decode before multiplying (1 or 2) | llm:minimaxm3 |
| `NS_MM31_DYNAMIC` | 1 | 0: the minimaxm3 engine keeps the experts where the load put them; by default decode passes keep the most recently used experts of each layer in VRAM and the next in pinned memory (the used ones swap into VRAM, copied on the copy lanes) | llm:minimaxm3 |
| `NS_MM31_TRACE` | unset | Debug: a file the minimaxm3 engine writes one line a layer of every one-token pass to ("layer expert expert ..."), for cache studies | llm:minimaxm3 |
| `NS_MM31_AHEAD` | 0 | Decode: how many experts of each layer ahead the minimaxm3 engine guesses (their routers on the CPU, in a thread, on this layer's residual stream) and starts reading or copying while this layer computes; 0 = none (measured the fastest: tg 9.93 against 9.71 at 3, 300 tokens), at most 12 (--opt-ahead) | llm:minimaxm3 |
| `NS_MM31_AHEAD_LAYERS` | 2 | Decode: how many layers ahead the minimaxm3 engine guesses the routing of (at most 16; 0 = none, and the routers stay off the host) | llm:minimaxm3 |
| `NS_MM31_PRECOPY` | 1 | Decode: 0 = a guessed expert in pinned memory waits for its layer instead of being copied into an empty VRAM place ahead | llm:minimaxm3 |
| `NS_MM31_AHEAD_READS` | 1 | Decode: 0 = guessed experts in the file wait for their layer; only those in pinned memory are copied ahead (with `NS_MM31_AHEAD` above 0) | llm:minimaxm3 |
| `NS_MM31_FREE` | 2 | Decode: empty VRAM places the minimaxm3 engine keeps per layer (1 to 8): a pinned or read expert lands there in one copy, the least recently used are demoted beside the compute | llm:minimaxm3 |
| `NS_MM31_FUSE1` | 1 | 0 = one-token passes run the separate launches, not the silo's fused attention steps | llm:minimaxm3 |
| `NS_MM31_ATTX` | 1 | 0 = a prompt pass's attention on the silo's vector-unit kernel, not its XMX one (half queries) | llm:minimaxm3 |
| `NS_MM31_KBENCH` | 0 | Debug: 1 = at the first session, each decode kernel timed alone on real weights on each card (GB/s) | llm:minimaxm3 |
| `NS_MM31_BELL` | 1 | 0 = one token's router result comes back by a blocking read, not through a doorbell in pinned memory with the shared expert queued behind it | llm:minimaxm3 |
| `NS_MM31_CPU_EXPERTS` | 0 | N > 0: a one-token pass's experts in pinned host memory are multiplied on N host threads (AVX-512; IQ1_M / IQ2_XXS gate and up with IQ3_XXS down) while the card runs the rest, not copied to the card first (a promotion still copies them into VRAM for their next use) | llm:minimaxm3 |
| `NS_MM31_PIECE_COPY` | on | `0`: a file-read expert of a decode pass is copied to VRAM when all its pieces are in. By default each piece is copied as it lands, so the card waits for the last piece's copy rather than the whole read and then the copy | llm:minimaxm3 |
| `NS_MM31_ORDER` | unset | `asis` = two cards in the order `--gpu` gives; by default the B65 takes the first layers and the B70 the rest and the head | llm:minimaxm3 |
| `NS_MM31_SPARE_GIB` | 1.9 | VRAM per card the minimaxm3 engine leaves free besides its arena and session caches when it sizes the experts (at least 1.6) | llm:minimaxm3 |
| `NS_MM31_EXTRA` | 1 | 0 = the prompt passes' scratch stays allocated in decode, not freed and given to expert places | llm:minimaxm3 |
| `NS_MM31_DRAFT` | unset | The DSpark drafter's GGUF for the minimaxm3 engine (`dspark-MiniMax-M3.1-Flash-Q8_0.gguf`, or its q4_K copy made by `nextsycl llm requant-draft ... --type q4_k`): drafts verified in the decode pass; unset: no drafts | llm:minimaxm3 |
| `NS_MM31_DRAFTS` | 1 | Tokens drafted a step (at most 6 and the drafter's block) | llm:minimaxm3 |
| `NS_MM31_DRAFT_SILU` | 0 | 1 = the drafter's feed-forward as plain SiLU (llama.cpp's checkout), not its metadata's swigluoai | llm:minimaxm3 |
| `NS_MM31_DRAFT_PMIN` | 0 | Drafts stop at the first the DSpark confidence head rates below this | llm:minimaxm3 |
| `NS_MM31_DRAFT_BACKOFF` | 2 | N: after N DSpark drafter passes in a row that draft nothing, the next 1, 3, 7, then 15 steps go without one, until a pass drafts again; `0`: a drafter pass every step | llm:minimaxm3 |
| `NS_MM31_DRAFT_LAZY` | 1 | `0` = every pass feeds the DSpark drafter's caches; default: decode passes leave their features in the session until the next drafter pass (or 64 wait) | llm:minimaxm3 |
| `NS_MM31_ECHO` | 1 | copy drafts: the decoder indexes its conversation (a bigram index, 4 bytes a token) and each step builds the echo's chain of guesses (the latest 64 earlier places of the last pair vote by the square of their match's length); the planner verifies [token, chain] in one pass of up to 8 rows instead of a plain step or the DSpark drafter's step (no drafter pass then: its features wait in the session) when its expected tokens a millisecond beat the conversation's measured rate by 40% (15% once the echo has been right 16 times and as often as it claimed, its first copy step then tried at 3/4: until one is measured a copy pass's time comes from the other path's steps; each guess's chance by its match and the echo's record in the conversation; a pass's time a measured shape times the measured one-row time: past 4-5 rows a row costs nearly a pass here, so chains are cut at 3-5); the first guess at least 0.8 likely, a chain at most 3 guesses + 2 for each right one so far; a picture's positions are never guessed. The same greedy text; at a temperature a guess is kept when the sampler's draw is the guess. 0 off (--opt-echo) | llm:minimaxm3 |
| `NS_MM31_ECHO_ROWS` | 7 | with NS_MM31_ECHO: the most rows a copy chain's verify pass has (2..7: the widest whose rows are one-token rows - an 8-row pass's logits differ, spec-check) | llm:minimaxm3 |
| `NS_MM31_ECHO_FIX` | unset | N: every copy chain of at least N - 1 guesses verified at N rows, the planner bypassed (a timing aid) | llm:minimaxm3 |
| `NS_MM31_STEPLOG` | unset | FILE: a line a decode step with copy drafts on (position, plain / draft / copy, rows, tokens kept, ms, the echo's trust) | llm:minimaxm3 |
| `NS_MM31_DRAFT_RING` | 1 | `0` = the drafter's caches hold each session's whole context; default: 2 x its 4,096-position window + a block, moved down as the text grows | llm:minimaxm3 |
| `NS_MM31_DRAFT_SCRATCH_MIB` | 128 | The drafter's VRAM reserve beside its caches and its share of the last card's prompt arena, MiB | llm:minimaxm3 |
| `NS_MM31_KCOPY` | 1 | 0 = the experts' tables through the runtime's memcpy, not a kernel from a pinned ring | llm:minimaxm3 |
| `NS_MM31_CACHE_GIB` | unset | At most this many GiB of next-ranked experts read once into the page cache at load (0: none; default: what the margin allows) | llm:minimaxm3 |
| `NS_MM31_CACHE_MARGIN_GIB` | 4 | MemAvailable the warm tier leaves | llm:minimaxm3 |
| `NS_MM31_KEEPALIVE_US` | unset | Experiment: an empty kernel on every card this often, so the GT does not sleep between a token's layers | llm:minimaxm3 |
| `NS_MM31_CACHE_DROP` | 1 | 0 = at load, what earlier runs left of the model's files stays in the page cache | llm:minimaxm3 |
| `NS_MM31_DECODE_CACHE` | 0 | 1 = decode's reads of experts outside the warm tier through the page cache too | llm:minimaxm3 |
| `NS_MM31_SILO_HALF` | 1 | 0 = a prompt pass's matrices dequantize to half on the shared kernel, not the silo's | llm:minimaxm3 |
| `NS_MM31_PLACEMENT` | learned | `code` = VRAM and pinned memory filled at load by the engine's code profile (llm/minimaxm3/profiles/code.txt: decode's experts over varied coding prompts), a coding card's setting; `learned` = by NS_EXPERT_PROFILE | llm:minimaxm3 |
| `NS_MM31_IDX_HALF` | 1 | 0 = the indexer's q and k projections in float32 as stored; by default they are kept as half (half their bytes a token and half their VRAM) | llm:minimaxm3 |
| `NS_MM31_HALF_PROJ` | 1 | 0 = a prompt pass's q, k, v, o and shared-expert products in float32, not half (the half GEMM) | llm:minimaxm3 |
| `NS_MM31_PIPE` | 1 | 0 = a prompt longer than a chunk runs chunk after chunk, with the stages' taps; by default two cards work at once (a chunk on the first while the second has the one before; the taps are not called) | llm:minimaxm3 |
| `NS_MM31_TOKLOG` | unset | Debug: a file the minimaxm3 engine writes a line to for every pass of up to 8 rows: milliseconds, experts from VRAM, pinned memory and the file, rows | llm:minimaxm3 |
| `NS_MM31_STREAM_DIR` | unset | Directories on other drives (a `:` list) for the minimaxm3 engine: a copy of the experts the cards do not keep at load is written to each once (`mm31-stream-<hash>.bin`, ~34 GiB; a copy for another placement in the directory is deleted first) and a read's pieces go round the drives (--opt-stream-dir) | llm:minimaxm3 |
| `NS_MM31_STREAM_ALL` | 0 | 1 = with `NS_MM31_STREAM_DIR`, every expert, not only those off the cards at load (~111 GiB a drive) | llm:minimaxm3 |
| `NS_MM31_STREAM_SHARE` | 100 | With `NS_MM31_STREAM_DIR`, the percentage of the off-card experts read from that drive (--opt-stream-share) | llm:minimaxm3 |
| `NS_MM31_FORCE` | unset | Debug: a llama.cpp dump's directory (`nextsycl llm check`): after each layer the minimaxm3 engine's hidden state is replaced by the dump's `l_out-N`, so every layer is checked on the reference's own input | llm:minimaxm3 |
| `NS_MM31_FILE` | unset: the test is skipped | the first shard of a MiniMax-M3.1-Flash GGUF: `cargo test -p nextsycl-llm-minimaxm3` checks the file against the model description | test minimaxm3 |
| `NS_MM31_VISION_PICS` | unset: the test is skipped | pictures (comma-separated) for `the_tower_on_a_gpu`: with `NS_MM31_FILE` and `NS_MM31_VISION`, the vision tower alone on a GPU, each picture's rows made cold and warm (the time to encode) | test minimaxm3 |
| `NS_MM31_VISION_GPU` | 0 | the GPU `the_tower_on_a_gpu` runs on | test minimaxm3 |
| `NS_MM31_VISION_REF` | unset | llama.cpp's rows of the same pictures (comma-separated, one a picture: `image-K.f32` of reference/llama-dump/ns-mtmd-dump.cpp): `the_tower_on_a_gpu` prints the cosine and relative error, whole and the worst row | test minimaxm3 |
| `NS_Q3T_BENCH_LONG` | a 446-character text | the long text `nextsycl audio check DIR --stages bench` times | audio qwen3tts |
| `NS_Q3T_BENCH_GREEDY` | 0 | 1: the bench stage's requests take the greedy option, so the speech repeats and the samples (printed as a hash) compare between schedules and between streamed and whole | audio qwen3tts |
| `NS_Q3T_EAGER` | 0 | 1: the silo's frame launched kernel by kernel, not replayed as a recorded graph (the A/B for the graph) | audio qwen3tts |
| `NS_Q3T_STREAMING` | clone 1, built-in and designed voices 0 | the per-request option streaming's name: the text fed a token a frame; a request's options only, the variable itself is not read (--opt-streaming) | audio qwen3tts |
| `NS_Q3T_TEMPERATURE` | 0.9 | the per-request option temperature's name: the talker's sampling temperature; a request's options only, the variable itself is not read (--opt-temperature) | audio qwen3tts |
| `NS_Q3T_TOP_K` | 50 | the per-request option top-k's name: the talker's top-k; a request's options only, the variable itself is not read (--opt-top-k) | audio qwen3tts |
| `NS_BZ2_*` | - | every NS_BZ2_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_BZ2_GREEDY` | 0 | the per-request option greedy's name: the most likely code, backbone and depth decoder (deterministic; may not end); a request's options only, the variable itself is not read (--opt-greedy) | audio breezetts2 |
| `NS_BZ2_BATCH` | 8 | the rows a frame takes for requests made together (a guided request - with an instruction - two, a plain one one); the server takes that many requests at once; 1: one at a time (--opt-batch) | audio breezetts2 |
| `NS_BZ2_TEMPERATURE` | 0.9 | the per-request option temperature's name: the sampling temperature, backbone and depth decoder; a request's options only, the variable itself is not read (--opt-temperature) | audio breezetts2 |
| `NS_BZ2_TOP_K` | 50 | the per-request option top-k's name: the sampling top-k, backbone and depth decoder; a request's options only, the variable itself is not read (--opt-top-k) | audio breezetts2 |
| `NS_S2P_BATCH` | 8 | the requests a frame takes together (the server takes that many at once); 1: one at a time (--opt-batch) | audio s2pro |
| `NS_S2P_GREEDY` | 0 | the per-request option greedy's name: the most likely code, slow and fast models (deterministic; may not end); a request's options only, the variable itself is not read (--opt-greedy) | audio s2pro |
| `NS_S2P_TEMPERATURE` | 0.7 | the per-request option temperature's name: the sampling temperature, slow and fast models; a request's options only, the variable itself is not read (--opt-temperature) | audio s2pro |
| `NS_S2P_TOP_P` | 0.7 | the per-request option top-p's name: the sampling top-p, slow and fast models; a request's options only, the variable itself is not read (--opt-top-p) | audio s2pro |
| `NS_S2P_TOP_K` | 30 | the per-request option top-k's name: the sampling top-k, slow and fast models; a request's options only, the variable itself is not read (--opt-top-k) | audio s2pro |
| `NS_FRT_STOP` | 0.5 | the per-request option stop's name: the stop head's threshold (a sentence ends when its sigmoid reaches it, after 6 patches); a request's options only, the variable itself is not read (--opt-stop) | audio fireredtts3 |
| `NS_FRT_FADE_MS` | 50 | the per-request option cross-fade-ms's name: the cross-fade joining a text's sentences; a request's options only, the variable itself is not read (--opt-cross-fade-ms) | audio fireredtts3 |
| `NS_FRT_FAST` | 1 | 0 runs the FireRedTTS3 speech engine on the shared kernels, eager (the silo's fused decode and flow head off) |
| `NS_FRT_GRAPH` | 1 | 0 runs the silo's fast path without recording the patch as two command graphs |
| `NS_FRT_CAMPP` | card | `host` runs the FireRedTTS3 speaker encoder (CAM++) on the host, float32 (the reference path); else it runs on the card (the shared speaker-encoder kernels, `ns_audio_spk_*`, in the audio library: with or without the silo) | audio fireredtts3 |
| `NS_MG3_CAMPP` | card | `host` runs the Ming-3.0-tts speaker encoder (CAM++) on the host, float32 (the reference path); else it runs on the card (the shared speaker-encoder kernels, `ns_audio_spk_*`) | audio ming3 |
| `NS_FRT_SPLIT` | 0\|1 | the per-request option split's name: 0 one generation for the whole text, else sentences of 60-80 tokens (the default); a request's options only, the variable itself is not read (--opt-split) | audio fireredtts3 |
| `NS_GP_FAST` | 1 | 0 runs the Gepard speech engine's frames on the shared kernels, a launch at a time (the silo's fused step and its graph off) | audio gepard |
| `NS_GP_GRAPH` | 1 | 0 runs the Gepard silo's fused step eager, without recording it as a command graph | audio gepard |
| `NS_GP_TEMPERATURE` | 0.3 | the per-request option temperature's name: the Gepard codebook heads' sampling temperature (0: the likeliest code of each head); a request's options only, the variable itself is not read (--opt-temperature) | audio gepard |
| `NS_GP_TOP_K` | 0 | the per-request option top-k's name: each head sampled from its k likeliest codes (0: all); a request's options only, the variable itself is not read (--opt-top-k) | audio gepard |
| `NS_GP_STOP` | 0.5 | the per-request option stop's name: the stop head's threshold (an utterance ends when its sigmoid passes it); a request's options only, the variable itself is not read (--opt-stop) | audio gepard |
| `NS_GP_REP_PENALTY` | 1.0 | the per-request option repetition-penalty's name: the logits of codes a head drew in the last 32 frames divided by it (multiplied when negative; 1 off); a request's options only, the variable itself is not read (--opt-repetition-penalty) | audio gepard |
| `NS_GP_CFG_FRAMES` | 0 | the per-request option cfg-frames's name: with guidance (`cfg` above 1: a second, text-free branch), only the first N frames guided (0: all); a request's options only, the variable itself is not read (--opt-cfg-frames) | audio gepard |
| `NS_GP_SPLIT` | 0\|1 | the per-request option split's name: 0 one utterance for the whole text, else groups of sentences of about 30 words (the default); a request's options only, the variable itself is not read (--opt-split) | audio gepard |
| `NS_GP_GAP_MS` | 120 | the per-request option gap-ms's name: the silence between a text's groups of sentences; a request's options only, the variable itself is not read (--opt-gap-ms) | audio gepard |
| `NS_GP_STREAM_FIRST` | 8 | the per-request option stream-first's name: a streamed answer's first sound after this many frames (46 ms each), decoded alone; a request's options only, the variable itself is not read (--opt-stream-first) | audio gepard |
| `NS_GP_STREAM_EVERY` | 32 | the per-request option stream-every's name: a streamed answer's sound then every this many frames (at most the decoder window less its context: 32); a request's options only (--opt-stream-every) | audio gepard |
| `NS_GP_WARM` | 1 | 0: Gepard pays its first request's costs on the first request instead of at load (the codec decoder's one window shape and the prompt buckets' oneDNN primitives, the silo's guided session, the 42 presets' speaker tokens: about 0.9 s on a B70) | audio gepard |
| `NS_DTS_EOS` | 0.8 | the per-request option eos's name: the dots.tts stop head's threshold (the patch after an LLM row whose stop probability passes it is the last); a request's options only, the variable itself is not read (--opt-eos) | audio dotstts |
| `NS_DTS_SPEAKER_SCALE` | 1.5 | the per-request option speaker-scale's name: the speaker vector's weight in the dots.tts flow head's condition; a request's options only, the variable itself is not read (--opt-speaker-scale) | audio dotstts |
| `NS_DTS_PROFILE` | 0 | 1: the dots.tts engine drains the queue after each part of a patch and prints ms a patch (flow, patch encoder, LLM, caching); 2: also the flow evaluations' parts (norms, products, q / k, attention, GELU) - slower, for measuring | audio dotstts |
| `NS_DTS_ATTN` | | `plain`: the dots.tts attention on its first kernel (a work-group's scores in local memory, at most 8,192 keys) instead of the decode-style one (the shared path) | audio dotstts |
| `NS_DTS_FAST` | 1 | 0 runs dots.tts on its shared kernels, a launch at a time (the silo's patch - two recorded graphs - off; also `NS_SILO=0`) | audio dotstts |
| `NS_DTS_GRAPH` | 1 | 0 runs the dots.tts silo's patch eager, without recording it as two command graphs | audio dotstts |
| `NS_DTS_DNN_DET` | 1 | 0 lets oneDNN pick split-K (non-deterministic) kernels for the dots.tts silo products; by default they are deterministic, so the same request gives the same speech | audio dotstts |
| `NS_DTS_SPLIT` | 1 | 0: the dots.tts LLM's prompt products 8 rows a pass (the decode's float32 product) instead of the silo's split half GEMMs (each row scaled and split in two halves, one GEMM, recombined) | audio dotstts |
| `NS_DTS_ATTN_ROWS` | 1 | 0: the dots.tts silo's cache step attends a work-group a row instead of a work-group a (condition, head) for its five rows (each key read once) | audio dotstts |
| `NS_DTS_ATTN_WIDE` | 1 | 0: the dots.tts silo's flow evaluation attends with 8 sub-groups over the keys instead of 16 (a long cache) | audio dotstts |
| `NS_DTS_SOLVER` | euler | the dots.tts checkpoint's sampler: `euler` (flow matching: SOAR, base, the one-step checkpoint) or `scm` (the two-step sCM checkpoint); a MeanFlow checkpoint is told by its duration embedder; a load setting (the dots-tts-mf-2steps card sets it) | audio dotstts |
| `NS_DTS_TAU_MID` | 1.3 | the sCM sampler's second noise level (its checkpoint's config.json sampling.tau_mid); a load setting | audio dotstts |
| `NS_DTS_REFS` | /refs/ | `nextsycl audio check --stages frontend` (dots.tts): the directory that holds the dump's recording (request.json names it under /refs/, the reference container's mount) | audio dotstts check |
| `NS_OV_SPEED` | 1.0 | the per-request option speed's name: the estimated length divided by it (0.25-4); a request's options only, the variable itself is not read (--opt-speed) | audio omnivoice |
| `NS_OV_DURATION` | the estimate | the per-request option duration's name: a fixed length in seconds instead of the estimate; a request's options only, the variable itself is not read (--opt-duration) | audio omnivoice |
| `NS_OV_SIGH_SECONDS` | 0.8 | the per-request option sigh-seconds's name: the time each `[sigh]` gets in the length estimate, added after the short-line boost (0: upstream's, the tag's letters - short lines then lose their words); a request's options only, the variable itself is not read (--opt-sigh-seconds) | audio omnivoice |
| `NS_OV_MIN_SECONDS` | 2.0 | the per-request option min-seconds's name: the shortest answer without a recording (0: upstream's, no floor - one-word lines then often come out as a hum or silence); a request's options only, the variable itself is not read (--opt-min-seconds) | audio omnivoice |
| `NS_OV_T_SHIFT` | 0.1 | the per-request option t-shift's name: the unmasking schedule's shift (smaller: more codes set late); a request's options only, the variable itself is not read (--opt-t-shift) | audio omnivoice |
| `NS_OV_LAYER_PENALTY` | 5.0 | the per-request option layer-penalty's name: how much later codebooks wait to be unmasked; a request's options only, the variable itself is not read (--opt-layer-penalty) | audio omnivoice |
| `NS_OV_POSITION_TEMPERATURE` | 5.0 | the per-request option position-temperature's name: Gumbel noise on which positions are unmasked first (0: by score alone, deterministic); a request's options only, the variable itself is not read (--opt-position-temperature) | audio omnivoice |
| `NS_OV_DENOISE` | 1 | the per-request option denoise's name: with a recording, the <\|denoise\|> token (clean speech asked for); a request's options only, the variable itself is not read (--opt-denoise) | audio omnivoice |
| `NS_OV_POSTPROCESS` | 1 | the per-request option postprocess's name: silences over 0.5 s in the answer shortened; a request's options only, the variable itself is not read (--opt-postprocess) | audio omnivoice |
| `NS_VXT_STEPS` | 7 | the option steps's name: the flow's Euler steps a frame (upstream's 7; fewer is faster, the model is trained for 7); read from a request's options (`audio gen --opt-steps` puts it there too), the variable itself is not read | audio voxtraltts |
| `NS_VXT_ENROLLED` | - | the option enrolled's name: an enrolled voice's fitted codes (experimental; `nextsycl audio voice enroll`) as the voice; read from a request's options (`audio gen --opt-enrolled` puts it there too), the variable itself is not read | audio voxtraltts |
| `NS_VV_GEMM_SIMT` | 0 | Debug: 1 runs the VibeVoice tokenizers' bfloat16 products on the plain tiled kernel instead of the matrix engines (an A/B) | kernels:audio (vibevoice) |
| `NS_VV_GEMV_KS` | by shape | Debug: the VibeVoice products' split of K between a work-group's sub-groups (1, 2 or 4), for every shape (a tuning switch) | kernels:audio (vibevoice) |
| `NS_VV_PROFILE` | 0 | Debug: 1 times a run's stages (logits, head, decoder, semantic encoder, connectors, language model; the GPU waited for at each boundary), the table on stderr at its end; 2 the tokenizers' operations one by one | audio vibevoice |
| `NS_VCP_*` | - | every NS_VCP_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_VCP_CONTINUE` | 0 | 1: VoxCPM2 continues a saved voice's recording (its transcript the prompt's) instead of taking its timbre alone - continuing led the recording's last words into each sentence | audio voxcpm2 |
| `NS_VCP_GRAPH` | 1 | 0: the silo's sampler queued an evaluation at a time instead of replayed as a recorded graph (the A/B for the graph; the host still waits once a patch) | audio voxcpm2 |
| `NS_VCP_SAMPLER_CHECK` | 0 | Debug: 1 (with NS_VCP_GRAPH=0): each of the silo's sampler steps checked against the host's on the same values (stderr: the worst difference; 0 expected) | audio voxcpm2 |
| `NS_VCP_INT8` | 0 | 1: the language models' matrices in int8 (less VRAM, faster patches) (--opt-int8) | audio voxcpm2 |
| `NS_VCP_MAX_RATIO` | 6 | the per-request option max-ratio's name: the most patches a text token (a runaway's bound); a request's options only, the variable itself is not read (--opt-max-ratio) | audio voxcpm2 |
| `NS_SOPHON_*` | - | every NS_SOPHON_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_SOPHON_BITS` | 4 | Sophon-Realtime's brain (Qwen3-32B): 4 (q4, made on the card from the FP8 checkpoint: ~19.5 GiB, one card) or 8 (q8: ~33 GiB, split over two cards; the close one, for checks) (--opt-bits) | audio sophon |
| `NS_SOPHON_SPK` | card | `host` runs the talker's speaker encoder (ECAPA-TDNN, a clone's x-vector) on the host, float32 (the reference path); else it runs on the card (the shared speaker-encoder kernels, `ns_audio_spk_*`) | audio sophon |
| `NS_SOPHON_TAGS` | 1 | 1: the talker is handed the sound tags ([laughter], [sigh], <laughter>...</laughter>, <strong>...) as upstream's is - Flash's own talker performs them (card sophon-realtime-32b-flash-tags); 0: they are taken out of what it reads and the engine lists no vocal events (the reply's text keeps them either way) - the card sophon-realtime-32b-flash sets 0 because its talker is Qwen3-TTS-12Hz-1.7B-Base's, which clones a saved voice closer but reads a tag aloud ("Laughter.") | audio sophon |
| `NS_SOPHON_CLONE` | xvector | how a cloned voice (a saved voice, a request's or session's reference) is spoken: `xvector` (its x-vector alone, upstream's talker.py way) or `icl` (Qwen3-TTS's in-context clone: the recording's codec frames and its transcript in the talker's prompt; its x-vector when no transcript is known). The card sophon-realtime-32b-flash sets icl (its Base talker clones closest that way), sophon-realtime-32b-flash-tags xvector (its fine-tuned talker ends its speech early in context); also a request's / session's option clone (--opt-clone) | audio sophon |
| `NS_SOPHON_ICL_MAX_S` | 16 | an in-context clone's recording at most this long (seconds, 3-60): a longer one is cut between two words by the saved voice's word times (Whisper's, kept by the front door), at a sentence's end in its second half when there is one; without word times it is cloned by its x-vector (--opt-icl-max-s) | audio sophon |
| `NS_SOPHON_ICL_LIVE` | prompt | a /v1/realtime reply's in-context layout: `prompt` (upstream's, as /v1/audio/speech uses: the reply's text beside the recording's frames, so the talker waits until the reply covers them or is whole - first audio later than with the x-vector) or `stream` (the recording's transcript beside its frames, then the reply fed a token a frame as written: experimental, WER 1.0 in 24 of 24 takes 2026-11-17) (--opt-icl-live) | audio sophon |
| `NS_SOPHON_SPLIT` | 30 | with two cards and bits 8: the brain's first layer on the second card (--opt-split) | audio sophon |
| `NS_SOPHON_Q8_LAYERS` | 62,63 | with bits 4: the brain's layers kept in q8 (comma-separated; `none`: all q4) - the last ones, where Qwen3's large activations make 4-bit codes cost the most (~0.2 GiB a layer) (--opt-q8-layers) | audio sophon |
| `NS_SOPHON_SEG_TOKENS` | 100 | A live reply, or a text read aloud (/v1/audio/speech), in an in-context cloned voice is spoken in runs: each a fresh talker pass with the recording at its head, cut at the first sentence end past this many tokens of text (~25 s spoken). One long pass let the voice fade (Meeseeks, a 214 s answer: cosine to the recording 0.77 at the start, 0.62 by two minutes). 0: one pass | audio sophon |
| `NS_SOPHON_CTX` | 16384 | the positions a conversation's context holds (0.25 MiB each on the brain's card). Its history: 8 turns, 120 s of the user's speech, and all its audio (the user's and the spoken replies', 6.25 positions a second) leaving room for a whole answer (2,048 tokens by default) and 1,024 more - the oldest turns go first. Was 6144: long spoken replies filled it and cut the next answers short (--opt-ctx) | audio sophon |
| `NS_SOPHON_TALKER_INT8` | 0 | 1: the talker's matrices in int8 (less VRAM) (--opt-talker-int8) | audio sophon |
| `NS_SOPHON_GREEDY` | 0 | 1: the brain's tokens and the talker's codes the most likely every time (deterministic; for checks); also a request's / session's option greedy (--opt-greedy) | audio sophon |
| `NS_SOPHON_TURN_CHECKS` | 0.2,0.35,0.5,0.8,1.3,2.0 | the pauses (seconds of silence) at which the brain is asked whether the user has finished (duplex.py's SOPHON_TURN_CHECKS) (--opt-turn-checks) | audio sophon |
| `NS_SOPHON_TURN_THRESHOLDS` | 0.95,0.85,0.7,0.5,0.35,0.25 | P(finished) that answers at each of those pauses (--opt-turn-thresholds) | audio sophon |
| `NS_HARU_*` | - | every NS_HARU_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_HARU_CTX` | 28672 | the positions a Haru-4B conversation holds: 7.5 a second plus the prompt (the card's tokens, the voice's frames); 28672 is about an hour, ~0.9 GiB of keys and values (--opt-ctx) | audio haru |
| `NS_HARU_GUIDANCE` | 1.5 | Haru-4B's audio head guidance (1-2): higher keeps the voice closer to the reference; also a session's option guidance (--opt-guidance) | audio haru |
| `NS_HARU_TOP_K` | 25 | Haru-4B's text stream top-k (0: all); also a session's option top-k (--opt-top-k) | audio haru |
| `NS_HARU_EOP_BIAS` | 0 | added to Haru-4B's end-of-padding logit (start speaking): above 0 it starts sooner; also a session's option eop-bias (--opt-eop-bias) | audio haru |
| `NS_HARU_SPEAK_FIRST` | 0 | 1: Haru-4B opens the conversation; also a session's option speak-first (--opt-speak-first) | audio haru |
| `NS_HARU_DRY` | 1 | 0: no DRY repetition penalty on Haru-4B's words; also a session's option dry (--opt-dry) | audio haru |
| `NS_HARU_STEREO` | - | a request's option only (stereo=1): an offline answer to a recording as two channels, the user left, the model right | audio haru |
| `NS_HARU_PROFILE` | 0 | 1: each Haru-4B frame's operations timed one by one (the GPU waited for after each: slower), the table on stderr after a check or an offline answer (--opt-profile) | audio haru |
| `NS_HARU_VOICE_CACHE` | 1024 | MiB of host memory for Haru-4B's voices' cache: a call's prompt (card + saved voice) kept after it ran, so a repeat call with the same voice and card restores it instead (~75 MB a 39 s voice, ~85 MB a 60 s one; the least recently used leaves first); 0: none (--opt-voice-cache) | audio haru |
| `NS_SOPHON_LOG` | 0 | Debug: 1 logs each turn check's P(finished) and each reply's prompt / speeds / text on stderr | audio sophon |
| `NS_SOPHON_PROFILE` | 0 | Debug: 1 times the talker's frame stages (synchronised: slower) | audio sophon |
| `NS_WH_*` | - | every NS_WH_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_WH_CONDITION` | 0 | 1: Whisper prompts each 30 s window with the text before it (openai's condition_on_previous_text: a steadier style, but a mistake carries on); also a request's option condition (--opt-condition) | audio whisper |
| `NS_WH_FALLBACK` | 1 | 0: a window that runs on without ending, or decodes unsure (average log-probability under -1), is kept as greedy decoding left it instead of decoded again at rising temperatures (openai's fallback); also a request's option fallback (--opt-fallback) | audio whisper |
| `NS_WH_NO_SPEECH` | 0.6 | a window is skipped as silence when <\|nospeech\|> is likelier than this and its text unsure; also a request's option no-speech (--opt-no-speech) | audio whisper |
| `NS_VI_*` | - | every NS_VI_ setting in nextsycl.conf is passed to the audio server | cli (audio serve) |
| `NS_VI_CHUNKS` | 1 | the Voice Isolator's offline chunks (8 s each) run together in one pass: one keeps the B70 busy (2 measured 3% faster at 1.7 GiB more); more are held to half the card's free memory (--opt-chunks) | audio voiceisolator |
| `NS_VI_PRECISION` | bf16x2 | the Voice Isolator's products: `bf16x2` (the default where the silo is: each float32 as two bfloat16 parts on XMX, 1.2x, the voice within 1e-5 of float32's), `fp32` (float32 on the vector units: the reference's numbers; the default without the silo) or `bf16` (1.4x, within 1e-3; docs/ports/voice-isolator.md) (--opt-precision) | audio voiceisolator |
| `NS_VI_PROFILE` | 0 | Debug: 1 times the Voice Isolator's stages (each pass's encoders, time / band attention, time / band Mamba, decoder - the queue drained at each, slower - and the host's STFT, passes and inverse), on stderr | audio voiceisolator |
| `NS_VI_THREADS` | the CPUs, at most 16 | host threads for the Voice Isolator's STFT, inverse STFT and resampling (--opt-threads) | audio voiceisolator |
| `NS_Z3_ENC_F32` | 0 | Debug: 1 runs ZONOS3's reference encoder (raw-reference cloning) in float32 instead of Zyphra's BF16 recipe - a diagnostic: the codes drift from the reference's | audio zonos3 |
| `NS_Z3_ENC_DUMP` | - | Debug: a directory where the reference encoder writes its first lane's stages as .npy (named as zac-encoder-cli --dump names them), for reference/zonos3 | audio zonos3 |
| `NS_Z3_EDIT_DUMP` | - | Debug: a directory where a speech edit writes its first region's prompt (ids.npy, ids.cond.json: zonos3-cli's sidecar), its generated rows as fed back (rows.npy), the window's codes (codes.npy), its text and spans (edit.json) and the file `edit` - for `audio check --stages forced` and reference/zonos3/edit_ref.py | audio zonos3 |

## 3D

The `model3d` kind (meshes from pictures, rigging, animation) and its engines' settings, `NS_M3D_*`.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_MODEL3D_OUT` | ~/.local/share/nextsycl/model3d | where meshes (GLB, with their picture and settings beside them) and 3D uploads are kept | cli (model3d), serve |
| `NS_M3D_*` | - | every NS_M3D_ setting in nextsycl.conf is passed to the 3D server | cli (model3d serve) |
| `NS_M3D_HY_TOKENS` | 3072 (2mini), 4096 (2.1) | the shape's latent tokens (Tencent's turbo example samples the turbo decoder's 512: coarser) (--opt-tokens) | model3d hunyuan3d |
| `NS_M3D_HY_DECODE` | fast | fast: the grid decoded coarse to fine, only near the surface (FlashVDM's hierarchical decoding); dense: every point (--opt-decode) | model3d hunyuan3d |
| `NS_M3D_HY_CHUNK` | by the decoder's width | points the shape decoder queries at once (--opt-chunk) | model3d hunyuan3d |
| `NS_M3D_HY_PAINT` | 1 | 0: 2.1 loads without its paint model (no textures; ~6.5 GiB less) even when the paint files are there (--opt-paint) | model3d hunyuan3d |
| `NS_M3D_HY_PAINT_STEPS` | 15 | the texture's UniPC steps (--opt-paint-steps) | model3d hunyuan3d |
| `NS_M3D_HY_PAINT_KEEP_MIB` | 3072, or 30 % of the free memory on a smaller card | the paint run's arena for what outlives a block (MiB); past it a run spills to plain allocations | model3d hunyuan3d |
| `NS_M3D_HY_PAINT_TMP_MIB` | 4096, or 45 % of the free memory on a smaller card | the paint run's arena for a block's temporaries (MiB) | model3d hunyuan3d |
| `NS_M3D_HY_ATTN` | flash | self-attention (DINOv2, the DiT, the shape decoder's transformer, the paint UNets): flash - the strided flash kernel the shared kernels use for cross-attention (half precision, q / k / v read in place); shared - the shared kernels' own choice (oneDNN's fused attention under 8,192 rows, SageAttention's int8 q and k from there: slower and less exact) (--opt-attn) | model3d hunyuan3d |
| `NS_M3D_HY_INT8` | 0 | 1: 2.1's DiT block matrices as int8 ConvRot (rotated by a 256 x 256 Hadamard matrix along their inputs, a scale a row; the activations quantized a row at a time): steps 0.38 -> 0.32 s on the B70, 2.7 GiB less VRAM. Approximate: a CFG step's velocity 4e-2 - 1.6e-1 from Tencent's (half: 2e-3 - 1.4e-2), the shape alike to the eye (2mini: ignored - no faster) (--opt-int8) | model3d hunyuan3d |
| `NS_M3D_HY_PROFILE` | off | Debug: 1 waits for the GPU after each stage of a request (the picture, DINOv2, each DiT step, the decoder's levels and their CPU parts, marching cubes, the paint model's stages) and prints the totals on stderr; 2 also times the parts of the DiT's and the paint UNet's blocks (more waits: slower) | model3d hunyuan3d |
| `NS_M3D_AAM_PROFILE` | off | Debug: set: AnimateAnyMesh waits for the GPU after each named step of the flow and prints the totals (slower; shows where the time goes) | model3d animateanymesh |
| `NS_M3D_AAM_TRAJ` | max(512, vertices / 8) | AnimateAnyMesh: the trajectory tokens DyMeshVAE samples (more: finer motion, slower) (--opt-traj; per request too) | model3d animateanymesh |
| `NS_M3D_UNIMATE_FACING` | auto | UniMate: which way the rig looks (auto, +z, -z, +x, -x): auto reads the sides in the joint names (Left / Right), else finds the rig's mirror symmetry and the feet's direction, else takes +Z; a wrong facing turns the walk sideways or backwards (--opt-facing; per request too) | model3d unimate |
| `NS_M3D_UNIMATE_NAMES` | auto | UniMate: auto cleans the joint names by rules (a name nothing recognizes is Bone); structure leaves the names out, the model reading the skeleton's graph, rest pose and depths alone (--opt-names; per request too) | model3d unimate |
| `NS_M3D_UNIRIG_BEAMS` | 15 | UniRig: the skeleton decoder's beams, sampled as UniRig's inference (1: greedy, the same skeleton every time) (--opt-beams; per request too) | model3d unirig |
| `NS_M3D_UNIRIG_PROFILE` | off | Debug: set: UniRig waits for the GPU after each named step and prints the totals (slower; shows where the time goes) | model3d unirig |
| `NS_M3D_SKINTOKENS_BEAMS` | 10 | SkinTokens: the decoder's beams, sampled as the demo (1: greedy, the same rig every time) (--opt-beams; per request too) | model3d skintokens |
| `NS_M3D_SKINTOKENS_SKIN_END` | upstream | SkinTokens: where the skin tokens end - upstream (the demo's: the last joint's fourth token is the end token, code 0) or fix (the model says it) (--opt-skin-end; per request too) | model3d skintokens |
| `NS_M3D_RIGNET_FACES` | 4000 | RigNet: the triangles the mesh is decimated to before rigging (the weights go back to every vertex of the input) (--opt-faces; per request too) | model3d rignet |
| `NS_M3D_RIGNET_BANDWIDTH` | the learned 0.0429 | RigNet: the joints' mean-shift bandwidth (smaller: more, closer joints) (--opt-bandwidth; per request too) | model3d rignet |
| `NS_M3D_RIGNET_THRESHOLD` | 1e-5 | RigNet: the joints' density threshold (lower: more joints) (--opt-threshold; per request too) | model3d rignet |
| `NS_M3D_RIGNET_PROFILE` | off | Debug: set: RigNet prints each step's time on stderr (the geometry, each network, the mean-shift, the volumetric geodesics) | model3d rignet |
| `NS_M3D_T2_PROFILE` | off | TRELLIS.2 / Pixal3D: set: each stage's time and the card's memory on stderr, and the run's peak (the card's free memory watched every 50 ms) (--opt-profile) | model3d trellis2 |
| `NS_M3D_T2_RESIDENT` | off | TRELLIS.2 / Pixal3D: set: every model stays loaded after its stage (faster repeats; ~11 GiB of weights on the card) - by default each stage loads its model and drops it after (--opt-resident) | model3d trellis2 |
| `NS_M3D_PX_SS_FLOW_MV` | the card's half GGUF where it is made, else the float32 file | Pixal3D: the multi-view sparse-structure flow's file, over the entry's `ss_flow_mv` (the float32 safetensors): the half GGUF the card makes (`nextsycl model3d flow-f16`: the same values on the card), or a Q8_0 one (`flow-q8`; opt-in, full precision is the user's decision 2026-12-24) | model3d trellis2 |
| `NS_M3D_PX_SHAPE_FLOW_512_MV` | as above | Pixal3D: the multi-view 512 shape flow's file, over `shape_flow_512_mv` (as above) | model3d trellis2 |
| `NS_M3D_PX_SHAPE_FLOW_1024_MV` | as above | Pixal3D: the multi-view 1024 shape flow's file, over `shape_flow_1024_mv` (as above) | model3d trellis2 |
| `NS_M3D_PX_TEX_FLOW_1024_MV` | as above | Pixal3D: the multi-view texture flow's file, over `tex_flow_1024_mv` (as above) | model3d trellis2 |
| `NS_M3D_HI3D_PROFILE` | off | Hi3D: set: each stage's time and the card's memory on stderr, each pass's voxels / tokens / decoded voxels / faces, and the run's peak (the card's free memory watched every 50 ms) (--opt-profile) | model3d hi3d |
| `NS_M3D_HI3D_RESIDENT` | off | Hi3D: set: every model stays loaded after its stage (DINOv2, CLIP, both transformers, the decoder: ~9 GiB of weights on the card) - by default each stage loads its model and drops it after (--opt-resident) | model3d hi3d |
| `NS_M3D_B3D_DINO` | the model's dino file | Budget3D-Idol: DINOv3 ViT-H+/16's model.safetensors (gated on Hugging Face: facebook/dinov3-vith16plus-pretrain-lvd1689m) when the registry entry's files do not name it - an override: the cards pull it (with the Hugging Face token) (--opt-dino) | model3d budget3d |
| `NS_M3D_B3D_VAE` | the model's vae file | Budget3D-Idol: the FLUX.2 VAE's vae/diffusion_pytorch_model.safetensors (the cards pull FLUX.2-klein-4B's, Apache-2.0; FLUX.2-dev's works too) when the files do not name it (--opt-vae) | model3d budget3d |
| `HF_TOKEN` (`HF_TOKEN_PATH`, `HF_HOME`) | `~/.cache/huggingface/token` | `models pull`: the Hugging Face token a card's gated file (`gated:`, DINOv3 ViT-H+) is downloaded with - huggingface_hub's own variables and file; sent to curl on its standard input, never on a command line; without one the pull says which terms to accept | models |
| `NS_M3D_B3D_RESIDENT` | off | Budget3D-Idol: set: the image encoders and the background remover stay loaded between requests (DINOv3 ViT-H+ is 3.4 GB in float32) - by default they load for a request and go after it; the denoiser and the decoders always stay (--opt-resident) | model3d budget3d |
| `NS_M3D_B3D_PROFILE` | off | Budget3D-Idol: set: each stage's time and the card's memory on stderr, and the run's peak; 2: the denoiser's parts too (RePo, norm + qkv + rotation, attention, out, MLP; each synced, slower) (--opt-profile) | model3d budget3d |

## Diffusion kernels: `NSD_*`

`kernels/diffusion`, shared by the image, audio and video engines. Read with getenv when the kernels first need them: set them in nextsycl.conf (forwarded as `NSD_*`) or with `--opt-NAME` where the engine declares one.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NSD_*` | - | every NSD_ setting in nextsycl.conf is passed to the image, audio and video servers | cli (image serve, audio serve, video serve) |
| `NSD_ATTN` | sage | onednn: long sequences' attention on oneDNN's fused kernel, not SageAttention (int8 q, k) (--opt-attn, video) | kernels:diffusion (image, audio, video) |
| `NSD_ATTN_ROWS` | 8192 | query rows a fused attention call takes (at least 16) (--opt-attn-rows, video) | kernels:diffusion (image, audio, video) |
| `NSD_ATTN_TABLE_MB` | 1536 | the most score-table memory (MiB, at least 64) a chunk of unfused attention may take | kernels:diffusion (image, audio, video) |
| `NSD_FLASH` | on | 0: no flash attention (libnextsycl-flash.so); oneDNN's fused SDPA instead | kernels:diffusion (image, audio, video) |
| `NSD_MEM_FRACTION` | 0.97 | the share of the card (0.05-0.97) the kernels' allocations and scratch may hold, never past the card less NSD_MEM_RESERVE_MB (--opt-mem-fraction, video) | kernels:diffusion (image, audio, video) |
| `NSD_MEM_RESERVE_MB` | 1536 | the card memory every engine leaves free (MiB): the cap never reaches into it, an allocation that would leave the card itself less is refused after the kernels give back their caches; on every card, shared or not | kernels:diffusion (image, audio, video), crates/h3 budget |
| `NSD_NORM_SCALAR` | off | Debug: set: the element-a-work-item norm and RMS-RoPE kernels, not the 16-byte vector ones | kernels:diffusion (image, audio, video) |
| `NSD_POISON` | off | Debug: set: every allocation filled with 0xff (finds reads of unwritten memory) | kernels:diffusion (image, audio, video) |
| `NSD_PROFILE` | off | set: the kernels' times by part (int8 linears, attention) and the video decoder's, on stderr; waits after each (--opt-profile, video) | kernels:diffusion (image, audio, video), video h3 |
| `NSD_ROTQ_SPLIT` | off | Debug: set: the int8 linear's rotation, scales and quantize as separate passes, not one fused kernel | kernels:diffusion (image, audio, video) |
| `NSD_SAGE_MIN_S` | 8192 | the shortest sequence SageAttention takes; shorter stay on oneDNN (--opt-sage-min-s, video) | kernels:diffusion (image, audio, video) |
| `NSD_SWIGLU_SCALAR` | off | Debug: set: the plain SwiGLU kernel, not the 16-byte vector one | kernels:diffusion (image, audio, video) |

## Strata kernels: `STRATA_*`

The vendored Strata kernels (`kernels/strata`: shared, tuned - read only here) under qwen4exp and qwen35. Upstream's tuning and A/B switches, read once per process. Many are upstream's HIP or CUDA paths, compiled out of the SYCL build: those rows say so and setting them does nothing here. Rows that mention a compute capability key off what the SYCL port reports for the Intel card.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `STRATA_ARGMAX_MULTI` | on | Greedy sampling across a cluster of work-groups a token; 0: always the one-block kernel. No effect on the SYCL build (no clusters: the plain greedy kernel runs) | kernels:strata (sampler) |
| `STRATA_ATTN_LANECELL` | off | Experiment: 1 = the warp decode-attention kernel scores one cell a thread (same bits, no shuffle reductions); only with STRATA_ATTN_PERCELL=0 | kernels:strata (decode attention) |
| `STRATA_ATTN_PERCELL` | on | 0 = decode attention's warp score kernel instead of the SYCL port's per-cell kernel (128-cell chunks) | kernels:strata (decode attention) |
| `STRATA_ATTN_PRE75` | on (where built) | 0 = PR #540's pre-sm_75 decode-attention kernel off (A/B); CUDA STRATA_EXPERIMENTAL_SM60 builds only, not in the SYCL build | kernels:strata (decode attention) |
| `STRATA_BF16_TC` | by compute capability | Experiment: the BF16 prompt GEMM's path, 0 native BF16, 1 through FP16, 2 the FP16 path on any card (a test mode); keyed to CUDA compute capabilities | kernels:strata (prompt GEMM) |
| `STRATA_DBG_NAN` | off | Debug: set = count NaN/zero rows after each FP16 GEMM (a sync a GEMM); HIP builds only, not in the SYCL build | kernels:strata (prompt GEMM) |
| `STRATA_DEC_BATCH` | on | Shared expert gate for several tokens as one bf16 gemv (fused sigmoid and scale); 0: one gemv a token | kernels:strata (shared expert) |
| `STRATA_DENSE_MMQ` | off | 1 = dense prompt GEMMs through the MMQ kernels; HIP builds with STRATA_PREFILL_MMQ only, not in the SYCL build | kernels:strata (prompt GEMM) |
| `STRATA_DOWN_LANES` | 8 (STRATA_EXPERT_LANES at build) | Lanes a row in the grouped expert down kernels: 4, 8, 16 or 32 (256 / lanes rows a work-group); a per-call count from the engine wins | kernels:strata (experts) |
| `STRATA_EMULATE_CC` | off | Test: 75 to 119 = answer compute-capability and shared-memory queries as that CUDA card would (CUDA-keyed paths) | kernels:strata (device queries) |
| `STRATA_EXPERT_SPLIT` | off | 1: upstream's multi kernels (one warp a row, own grid) for the split i-quant formats instead of the port's grouped expert kernels | kernels:strata (experts) |
| `STRATA_EXPERT_V2` | off | Experiment: 1: the S26 grouped expert kernels for IQ3_S gate/up + IQ4_NL down at 2560/640 (AMD-tuned) | kernels:strata (experts) |
| `STRATA_EXPERT_V2K` | off | Experiment: 1: the S27 grouped expert kernels for Q4_K/Q5_K gate/up + Q5_1/Q8_0 down at 2560/640 (UD-Q4_K_XL) | kernels:strata (experts) |
| `STRATA_EXP_MODE` | 7 | Grouped expert kernel mode for the bench. HIP gfx906 only: not compiled into the SYCL build | kernels:strata (experts) |
| `STRATA_FUSED_SWIGLU_Q81` | on | Shared expert SwiGLU fused with the q8_1 quantize of its result; 0: separate passes | kernels:strata (shared expert) |
| `STRATA_GDN_COMMIT_SPLIT` | on | 0 = the gated-delta-net step's commit (whole window kept) in the fused kernel instead of the split commit kernel | kernels:strata (gated delta net, verify) |
| `STRATA_GDN_CONVL2` | off | Experiment: nonzero = the fused tiled gated-delta-net conv kernel for long prompts | kernels:strata (gated delta net, prompt) |
| `STRATA_GDN_CONV_SERIAL` | off | Experiment: set = the prompt's gated-delta-net conv as the old serial walk (A/B) | kernels:strata (gated delta net, prompt) |
| `STRATA_GDN_HEAD` | off | 1 = the four-lanes-a-column recurrence (gfx1151); it selects HIP-only quad kernels, so no effect in the SYCL build | kernels:strata (gated delta net, prompt) |
| `STRATA_GDN_KEYHEAD` | off | Experiment: 1 = the prompt recurrence's key-head kernel (a key head's value heads in one thread), an A/B on Xe | kernels:strata (gated delta net, prompt) |
| `STRATA_GDN_NOY` | off | Experiment: nonzero = the output norm as a separate loop kernel after the quad recurrence; HIP builds only, not in the SYCL build | kernels:strata (gated delta net, prompt) |
| `STRATA_GDN_PIPELINE` | on | 0 = without the key-head recurrence (which also needs STRATA_GDN_KEYHEAD=1 on SYCL) | kernels:strata (gated delta net, prompt) |
| `STRATA_GDN_PP` | 0 | Experiment: 1 or 2 = the pipelined quad recurrence kernels; HIP builds only, not in the SYCL build | kernels:strata (gated delta net, prompt) |
| `STRATA_GDN_REC_HEADS` | off | Experiment: set = the prompt recurrence as the one-work-group-a-head kernel (A/B); also turns STRATA_GDN_HEAD off | kernels:strata (gated delta net, prompt) |
| `STRATA_GDN_SPLIT` | off | Experiment: 1 = the verify window's gated-delta-net step split (step, then norm) for windows of 2+ rows; same bits | kernels:strata (gated delta net, verify) |
| `STRATA_GROUPED_PAIR_MIN_HITS` | 0 (always the new kernels) | S2 grouped experts: below N hits the per-hit path keeps the old one-warp-a-row kernels (bitwise the same; bench knob) | kernels:strata (s2 grouped experts) |
| `STRATA_GROUPED_V1` | off | 1: the v1 grouped expert path - a block row per possible group and separate SwiGLU and q8_1 passes (A/B baseline) | kernels:strata (experts) |
| `STRATA_GR_DOWN_DIRECT` | on | Hyper-connection read: the direct down kernel; 0: the tiled one (13-19% slower at 3-6 tokens) | kernels:strata (hc read) |
| `STRATA_GR_DOWN_MAX4` | off | Experiment: 1: launches of up to 4 tokens keep 4 tokens' sums a thread instead of the max (same bits; no measured gain) | kernels:strata (hc read) |
| `STRATA_GR_DOWN_SLICED` | on | Hyper-connection read: the sliced down kernel (108.6 -> 76.5 us at 6 tokens); 0: direct | kernels:strata (hc read) |
| `STRATA_GR_FAST` | on | Latency-hidden norm/up of the hyper-connection read. HIP gfx906 only: not compiled into the SYCL build | kernels:strata (hc read) |
| `STRATA_GR_NORM_SPLIT` | on | Hyper-connection read: the norm split over work-groups; 0: one work-group a token | kernels:strata (hc read) |
| `STRATA_GR_SPLIT` | off | 1: K-split down in the multi-token hyper-connection read (not bitwise equal to single-token). HIP gfx906 only: not compiled into the SYCL build | kernels:strata (hc read) |
| `STRATA_GR_V3` | off | Experiment: 1: the v3 two-kernel stream-split hyper-connection read (another summation order) | kernels:strata (hc read) |
| `STRATA_GU_LANES` | 8 (STRATA_EXPERT_LANES at build) | Lanes a row in the grouped expert gate/up kernels: 4, 8, 16 or 32; a per-call count from the engine wins | kernels:strata (experts) |
| `STRATA_HC_CHECK` | off (the plain read) | Set: run upstream's hyper-connection read self-test at load and pick the variant it passes (crashes on the B70: opt-in) | kernels:strata (hc read) |
| `STRATA_HC_SPLIT` | the plain read (with STRATA_HC_CHECK: 2, staged) | Hyper-connection read variant: 0 plain, 1 at most split, 2 staged (the newest the check accepts); 1 or 2 without STRATA_HC_CHECK forces it (tests such as gr_parity) | kernels:strata (hc read) |
| `STRATA_HIPBLASLT_TUNING` | none | a hipBLASLt tuning table (path) for the prompt GEMMs; HIP builds only, not in the SYCL build | kernels:strata (prompt GEMM) |
| `STRATA_HIPBLASLT_VERBOSE` | off | Debug: set = log hipBLASLt lookups, fallbacks and a summary; HIP builds only, not in the SYCL build | kernels:strata (prompt GEMM) |
| `STRATA_HIP_PROMPT_F16` | off | 1 = the prompt's 16-bit GEMMs rounded through FP16 (faster on gfx103x, other numbers); HIP builds only, not in the SYCL build | kernels:strata (prompt GEMM) |
| `STRATA_HIP_ROUTER_FAST` | off | 1: the S6 router top-k kernel on gfx906. HIP only: not compiled into the SYCL build | kernels:strata (router) |
| `STRATA_HIP_ROUTER_OLD` | off | Set: the old router top-k kernel on AMD RDNA. HIP only: not compiled into the SYCL build | kernels:strata (router) |
| `STRATA_HIP_SWIGLU_FUSED` | off | 1: the one-pass SwiGLU + q8_1 kernel for grouped experts on gfx906. HIP gfx906 only: not compiled into the SYCL build | kernels:strata (experts) |
| `STRATA_HIP_WMMA` | off | 1 = RDNA4's int8-KV WMMA prompt-attention kernel; HIP builds only, not in the SYCL build | kernels:strata (prompt attention) |
| `STRATA_IQ_STAGE_GRID` | on | Stage the 64-bit i-quant codebook tables in shared local memory in the grouped expert kernels; 0: read from global | kernels:strata (experts) |
| `STRATA_IQ_STAGE_GRID_MMVQ` | off | 1: the single-matrix i-quant mmvq stages the codebook tables too (bitwise the same; slower at few columns) | kernels:strata (mmvq) |
| `STRATA_MMVF_ROWS` | off | Experiment: 1: the bf16 multi-token gemv as the rows kernel (several rows a work-group, every token) at n_out >= 64 | kernels:strata (bf16 gemv) |
| `STRATA_MMVQ_A2` | on | Wide Q6_K mmvq with aligned 16-byte loads; 0: the misaligned-load path (also restores the old wide-kernel gate) | kernels:strata (mmvq) |
| `STRATA_MMVQ_LOOP` | off | Experiment: 1: the wide Q6_K kernel runs 5+ columns as a runtime column loop | kernels:strata (mmvq) |
| `STRATA_MMVQ_PF` | 0 (off) | Experiment: weight-load steps issued ahead in the wide Q6_K kernel | kernels:strata (mmvq) |
| `STRATA_MMVQ_RPW` | 0 (the shared kernel) | Bench knob: rows a warp for the row-warp mmvq kernel (1, 2 or 4); 0 the shared kernel | kernels:strata (mmvq) |
| `STRATA_MMVQ_SG` | 32 | Decode mmvq sub-group: 32 all 32-lane; 16 all SIMD16; 1 SIMD16 for IQ4_XS only; 2 for short outputs (<= 1024) only; 3 both | kernels:strata (mmvq) |
| `STRATA_MMVQ_WAVE` | on | 0: the CUDA layout instead of the wave64 mmvq layout. HIP gfx906 only: not compiled into the SYCL build | kernels:strata (mmvq) |
| `STRATA_MMVQ_WIDE` | on | The wide 16-byte-load Q6_K kernel for decode shapes; 0: the older Q6_K kernels | kernels:strata (mmvq) |
| `STRATA_MMVQ_WIDE_32` | on | Q8_0 / IQ4_NL through the wide32 kernel (1-8 columns); 0: the small/multi kernels (old path) | kernels:strata (mmvq) |
| `STRATA_MMVQ_WIDE_K` | on | Q4_K / Q5_K / IQ4_XS through the wide kernel (1-8 columns); 0: the multi kernel (old path) | kernels:strata (mmvq) |
| `STRATA_MMVQ_WIDE_MAXC` | 8 (4 with STRATA_MMVQ_A2=0) | Most columns (tokens) the wide Q6_K kernel takes | kernels:strata (mmvq) |
| `STRATA_MMVQ_WIDE_MIN` | 0 (4096 with STRATA_MMVQ_A2=0) | Fewest output rows for the wide Q6_K kernel | kernels:strata (mmvq) |
| `STRATA_MMVQ_WIDE_RPW` | 1 | Experiment: rows a warp in the wide Q6_K kernel | kernels:strata (mmvq) |
| `STRATA_MULTI_BLOCK_ARGMAX` | on | 0 = multi_block_head_ops() off (the head ops in one work-group); nothing in the vendored tree calls it, so no effect here | kernels:strata (verify) |
| `STRATA_NORM_ROPE` | off on AMD, on elsewhere | 1: the fused norm + RoPE kernel on AMD. HIP only: the SYCL build always uses it (see STRATA_NO_NORM_ROPE) | kernels:strata (rope) |
| `STRATA_NO_MMVQ_ROWS2` | off | 1: one row a block for large K in the multi mmvq (default two rows a block for every K) | kernels:strata (mmvq) |
| `STRATA_NO_MULTI_GR` | off | 1: the hyper-connection read token by token instead of the multi-token kernels (exact-T variants off) | kernels:strata (hc read) |
| `STRATA_NO_NORM_ROPE` | off | 1: separate norm and RoPE instead of the fused norm + RoPE kernel | kernels:strata (rope) |
| `STRATA_NO_SUB16_GU` | off | 1: with STRATA_EXPERT_SPLIT=1, upstream's 8-row kernels instead of the 16-lane ones on 2560-wide split formats and the 16/32-row down | kernels:strata (experts) |
| `STRATA_OLD_GROUPED` | off | 1: the previous S2 grouped expert kernels (A/B; read once, chosen at each launch) | kernels:strata (s2 grouped experts) |
| `STRATA_OLD_IQ_MMVQ` | off | 1: the per-column i-quant mmvq kernels (bitwise equal; A/B timing) | kernels:strata (mmvq) |
| `STRATA_OLD_SAMPLER` | off | 1: the 0.1.20 sampler kernel instead of the split top-k (wins over STRATA_SAMPLER_ONE_BLOCK) | kernels:strata (sampler) |
| `STRATA_PA_FAST` | off | 1 = the WMMA prompt-attention kernel on chunks of STRATA_PF_SWITCH_MIN_T+ queries; HIP builds only, not in the SYCL build | kernels:strata (prompt attention) |
| `STRATA_PF_GEMM` | off | 1 = the S23 FP16 prompt GEMM on chunks of STRATA_PF_SWITCH_MIN_T+ tokens; HIP builds only (STRATA_USE_HIP), not in the SYCL build | kernels:strata (prompt GEMM) |
| `STRATA_PF_PAD` | off | 1 = with STRATA_PF_GEMM=1, the weight dequantized with row stride K + 64 (no 4 KB-multiple strides); HIP builds only, not in the SYCL build | kernels:strata (prompt GEMM) |
| `STRATA_PF_SWITCH_MIN_T` | 0 | the fewest tokens a chunk needs for STRATA_PF_GEMM / STRATA_PA_FAST; HIP builds only, not in the SYCL build | kernels:strata (prompt GEMM, prompt attention) |
| `STRATA_PLAN_PARALLEL` | on | 0 = the resident plan's entries grouped by thread 0 alone (the old way) | kernels:strata (verify) |
| `STRATA_PROMPT_ATTN_Q4` | on | 0 = Q4_0-KV prompt attention takes the old kernel (A/B); its code is behind the SYCL port's early return, so no effect in the SYCL build | kernels:strata (prompt attention) |
| `STRATA_PROMPT_ATTN_V1` | off | Debug: set = the first int8-KV prompt-attention kernel (another summation order); behind the SYCL port's early return, so no effect in the SYCL build | kernels:strata (prompt attention) |
| `STRATA_PROMPT_ATTN_XMX` | 0 (the older kernel) | 1 = the XMX prompt-attention port with 64-cell chunks, 32 = 32-cell chunks; unset or 0 = the caller's fallback kernel | kernels:strata (prompt attention) |
| `STRATA_Q6P_GRID` | 640 | Persistent work-groups of the packed Q6_K head kernel (STRATA_Q6_PACKED=1) | kernels:strata (mmvq) |
| `STRATA_Q6P_SELFTEST` | off | Debug: 1: bitwise check of the packed Q6_K head against the GGUF-layout kernels (1-4 columns) plus timings when packing; 2: also a grid sweep | kernels:strata (mmvq) |
| `STRATA_Q6_PACKED` | off | 1: repack the Q6_K output heads (main, MTP) into aligned planes at load (+VRAM; bitwise the same outputs) | kernels:strata (mmvq) |
| `STRATA_Q8_PACKED` | off | 1: lossless load-time repack of Q8_0 matrices into qs/d planes for aligned streaming decode loads | kernels:strata (mmvq) |
| `STRATA_QSA_CLUSTER` | on | 0 = top-k selection without the CTA-cluster kernel for few-query calls (sm_90+ path) | kernels:strata (QSA select) |
| `STRATA_QSA_EARLY_EXIT` | on | 0 = the multi-query score kernel's old staging (every work-group loads the queries first); same scores | kernels:strata (QSA select) |
| `STRATA_QSA_WARP` | off | 1, attn or select = the pre-sm_80 kernels on any card (A/B); the SYCL port discards the result, so no effect in the SYCL build | kernels:strata (QSA select, prompt attention) |
| `STRATA_ROPE_TABLE` | off | 1: RoPE from a precomputed cos/sin table (last-bit differences from the fast-math angles: outputs move) | kernels:strata (rope) |
| `STRATA_ROUTER_BLOCK` | off | Set: the block router top-k kernel instead of the one-wavefront one. HIP gfx906 only: not compiled into the SYCL build | kernels:strata (router) |
| `STRATA_S2_SWIGLU_Q8` | on | S2 grouped experts: SwiGLU and the scaled Q8_0 quantize in one kernel; 0: two launches | kernels:strata (s2 grouped experts) |
| `STRATA_SAMPLER_ONE_BLOCK` | off | 1: the one-block sampler kernel instead of the split top-k | kernels:strata (sampler) |
| `STRATA_SCORES_MULTI` | on | 0 = without the multi-query block-score kernel (decode and the pooled prompt path) | kernels:strata (QSA select) |
| `STRATA_SELECT_WMMA` | off | 1 = RDNA4's WMMA block scorer (selects slightly differently); HIP builds only, not in the SYCL build | kernels:strata (QSA select) |
| `STRATA_SPEC_COUPLED` | off | 1 = coupled draft sampling in Strata's own server; nothing in nextsycl reads the flag (qwen4exp uses NS_QW_COUPLED) | kernels:strata (sampler) |
| `STRATA_TOPK_ACTIVE_ANY` | off | Test: 1 = the Turing active-count top-k dispatch on any card (qsa_topk_active_parity) | kernels:strata (QSA select) |
| `STRATA_TOPK_CAPACITY_GUARD` | off | set = top-k ignores the prompt's active block count and keeps the capacity rule | kernels:strata (QSA select) |
| `STRATA_TOPK_OLD` | off | Experiment: set = the original top-k kernel (the reference kernel) | kernels:strata (QSA select) |
| `STRATA_TOPK_STREAM` | on | 0 = Turing prompt top-k above ~90K cells keeps the register kernel instead of the wide coalesced one | kernels:strata (QSA select) |
| `STRATA_TSUM` | off | Experiment: 1: sums as one transposed butterfly a warp in the S26/S27 grouped experts and the q8 hyper-connection read (bitwise the same) | kernels:strata (experts, hc read) |
| `STRATA_WMMA_BF16` | on (with STRATA_WMMA_GEMM) | 0 = STRATA_WMMA_GEMM leaves out the bf16 GEMMs; HIP builds only, not in the SYCL build | kernels:strata (prompt GEMM) |
| `STRATA_WMMA_GEMM` | off | 1 = RDNA3 / RDNA3.5 WMMA dense prompt GEMM before hipBLASLt; HIP builds only, not in the SYCL build | kernels:strata (prompt GEMM) |

### deepseek2

DeepSeek-V3 / R1 (`llm/deepseek2`, its kernels `kernels/llm/deepseek2`): the experts in VRAM, pinned host memory and the
file; decode multiplies the pinned ones on the CPU.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_DS2_ARENA_MIB` | 256 MiB and ~1.4 MiB a token of the prompt chunk | the passes' temporaries on each GPU (--opt-arena-mib) | llm deepseek2 |
| `NS_DS2_CHUNK` | 1024 | a prompt pass's tokens (1..4096) (--opt-chunk) | llm deepseek2 |
| `NS_DS2_CPU` | on | 0: the pinned experts go up to VRAM over PCIe instead of being multiplied on the CPU | llm deepseek2 |
| `NS_DS2_CPU_AVX512` | on where the CPU has AVX-512 VNNI | Experiment: 0 runs the CPU's products in plain code | llm deepseek2 |
| `NS_DS2_CPU_THREADS` | 16 | the CPU's workers for the pinned experts | llm deepseek2 |
| `NS_DS2_CPU_V1` | off | Experiment: 1 runs the first AVX-512 product (indices and scales a sub-block at a time) | llm deepseek2 |
| `NS_DS2_F16_MIN` | 64 | prompt passes of at least this many tokens multiply the dense matrices in fp16 | llm deepseek2 |
| `NS_DS2_GROUPS` | 8,4 | routing within the best K of G expert groups (DeepSeek-V3's own; 0: every expert, as llama.cpp runs this file) (--opt-groups) | llm deepseek2 |
| `NS_DS2_KEEP_PAGES` | off | 1: the expert reads stay in the page cache (by default dropped: the pinned slots are the cache) | llm deepseek2 |
| `NS_DS2_KVB16` | on | 0: kv_b kept as the file stores it (Q6_K, decoded where read: 1.2 GB more for experts, 7% fewer file reads, but 7.0 tok/s against fp16's 7.9) instead of fp16 k_b / v_b | llm deepseek2 |
| `NS_DS2_LEND` | on | 0: the prompt arena's memory is not lent to the experts while decode runs | llm deepseek2 |
| `NS_DS2_MLA_FUSED_MAX` | 8192 | decode passes take the one-launch MLA kernel up to this many cells (0: never) | llm deepseek2 |
| `NS_DS2_MMVQ_GROUPS` | 512 | Experiment: work-groups of the IQ1_S / IQ2_XXS matrix-vector kernels | kernels:llm deepseek2 |
| `NS_DS2_MULTI_GROUPS` | 1024 | Experiment: work-groups of the kernel that multiplies a layer's experts at once | kernels:llm deepseek2 |
| `NS_DS2_MULTI_MAX` | 32 | passes of up to this many tokens run the experts in the decode kernels (--opt-multi-max) | llm deepseek2 |
| `NS_DS2_NGRAM` | 0 | up to K tokens (at most 7) drafted from the context's repeats and verified in one pass (--opt-ngram) | llm deepseek2 |
| `NS_DS2_OWN_K` | on | 0: Q4_K / Q5_K decode products on the shared kernels instead of this engine's (the qwen35 silo's, copied) | llm deepseek2 |
| `NS_DS2_PREFETCH` | 0 | experts a layer starts loading ahead of the next, from its router's guess (--opt-prefetch) | llm deepseek2 |
| `NS_DS2_PREFETCH_P` | 0.5 | the guessed chance of use from which an expert is loaded ahead (--opt-prefetch-p) | llm deepseek2 |
| `NS_DS2_PREFETCH_UP` | off | 1: the look ahead also copies guessed pinned experts up to VRAM | llm deepseek2 |
| `NS_DS2_PROMOTE` | 3 | pinned experts the CPU multiplied that a layer copies up to VRAM behind it (while the copy lane is idle) | llm deepseek2 |
| `NS_DS2_READ_AHEAD` | 256 | prompt passes of at least this many tokens read the next layer's file-only experts behind the current layer's (0: never) | llm deepseek2 |
| `NS_DS2_READERS` | 16 | threads reading experts from the file (--opt-readers) | llm deepseek2 |
| `NS_DS2_SPAN` | 4096 | a prompt's tokens a pass takes a layer at a time: its experts loaded once for all of them, its attention a chunk at a time | llm deepseek2 |
| `NS_DS2_TAP_EXPERTS` | off | Debug: 1 shows the checks each row's experts' gate, up and down outputs (ffn_moe_gate / _up / _down) | llm deepseek2 |
| `NS_DS2_TRACE_EXPERTS` | off | Debug: FILE gets every decode request (GPU, layer, experts) for offline cache studies | llm deepseek2 |
| `NS_DS2_TRACE_GUESS` | off | Debug: FILE gets the next layer's router guesses (top 32) beside the requests | llm deepseek2 |
| `NS_DS2_TRACE_ROUTE` | off | Debug: L prints layer L's choices and weights a row | llm deepseek2 |

### deepseek4

DeepSeek-V4-Flash (`llm/deepseek4`, its kernels its silo `kernels/llm/deepseek4/silo`): a fork of glm5next, which also reads that
engine's settings (NS_PREFETCH, NS_NGRAM, NS_PREFILL_CHUNK, NS_PROFILE, ...).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_DS4_MULTI` | on | 0: decode runs each expert on its own instead of a layer's experts in two launches | llm deepseek4 |
| `NS_DS4_STORES` | on | 0: a GPU's routed experts in one store, every slot the size of its largest layer's expert (V4-Flash-0731's B65 part: 9.4 MiB slots for 7.2 MiB experts in 16 of its 18 layers) instead of a store a slot size | llm deepseek4 |
| `NS_DS4_STAGE` | on | 0: a prompt pass swaps an expert only the file holds into VRAM (the GPU waiting for each read, a VRAM expert given up to the file and read again the next chunk) instead of reading it with threads into a pinned staging slot and using it from there as a host-memory one | llm deepseek4 |
| `NS_DS4_CLEAN` | 16 | decode: VRAM slots of each expert store kept empty - after a layer's swaps, the least recently used experts past K empty slots are copied down to pinned memory while the GPU computes, so a later swap is one copy up instead of a copy down with the copy up behind it (each store gets K more pinned slots); 0: off | llm deepseek4 |
| `NS_DS4_MEMLOG` | off | 1: each GPU's free memory after load and in the run's report | llm deepseek4 |
| `NS_PROFILE_SPLIT` | off | 1: with NS_PROFILE, decode passes' sections counted apart from the prompt's ("decode: ...") | llm deepseek4 |
| `NS_SPLIT` | by speed | layers a GPU, all but the last (default: by the square root of each card's units x clock - B70 + B65: 25 / 18) | llm deepseek4 |
| `NS_DS4_ATT_ROWS` | 2048 | a prompt pass's query rows the attention block takes at a time (q_b, attention, o_a; 64..8192) | llm deepseek4 |
| `NS_DS4_ATTN_KB` | 32 | Experiment: cells a decode attention split takes (more: fewer, longer work-groups) | kernels:llm deepseek4 |
| `NS_DS4_ATTN_SPLIT` | on | 0: decode rows' attention in one work-group a head group instead of split over the cells and merged | kernels:llm deepseek4 |
| `NS_DS4_BENCH_LAYER` | 5 | the layer whose experts `llm kernels` times in the multi-expert launches | llm deepseek4 (kernels) |
| `NS_DS4_DENSE_F16_MIN` | 64 | dense products of at least this many rows in fp16 on XMX (0: never; the experts keep NS_PROMPT_F16_MIN) | llm deepseek4 |
| `NS_DS4_ATTN_XMX` | on | 0: attention on the vector units (the first kernel) instead of XMX | kernels:llm deepseek4 |
| `NS_DS4_ATTN_G` | 8 from 64 rows, else 2 | Experiment: groups of 8 heads an attention work-group takes (1, 2, 4, 8) | kernels:llm deepseek4 |
| `NS_DS4_DRAFTS` | 1 | 2: a second draft, the draft block chained on its own output, verified in a 3-row pass (measured slower: a poem 27.7 -> 22.7 tok/s, a 3.7K summary 26.0 -> 25.5; the second draft is kept ~45% of the time) | llm deepseek4 |
| `NS_DS4_MTP_EXPERTS` | 128 (DSpark: 64) | a draft block's experts kept in VRAM (of 256, 13 MB each; the most recently used); one missing is left out of that draft and read in for the next (256: all, 3.2 GiB a block). With the DSpark drafter, each of its three stages keeps this many | llm deepseek4 |
| `NS_DS4_DSPARK` | unset | V4-Flash-0731's DSpark drafter (`dspark-*.gguf`, architecture `dflash`; a draft card passes `{draft}`); 1: the first such file beside the model or in its parent folder; unset or 0: none. Its three stages run on the last GPU after the layers (blocks 43-45) | llm deepseek4 |
| `NS_DS4_DSPARK_DRAFTS` | 3 | the DSpark drafter's tokens a verify pass checks (1 .. 7; its block makes 5) | llm deepseek4 |
| `NS_DS4_IDX_PRE` | on | 0: prompt rows' indexer as the fp16 GEMM writing every head's score and a pass summing them, instead of the fused score kernel (256K prompt 700 -> 943 tok/s) | llm deepseek4 |
| `NS_DS4_IDX_PACKED` | on | 0: the fused prompt indexer packs the queries into local memory a work-group instead of once into global memory (35K: indexer 3.05 -> 1.90 s) | llm deepseek4 |
| `NS_DS4_IDX_ROWS` | 1 | Experiment: query rows a fused prompt indexer work-group takes (1, 2, 4) | kernels:llm deepseek4 |
| `NS_DS4_IDX_KT` | 2 | Experiment: key tiles sharing each query tile loaded in the local-memory prompt indexer (1, 2) | kernels:llm deepseek4 |
| `NS_DS4_ROUTE_LOG` | off | path: each decode pass's experts a layer written there ("layer e1,e2,..."), for offline cache studies | llm deepseek4 |
| `NS_DS4_IDX_FUSED` | on | 0: decode's indexer as a GEMM, a score pass and one radix select a row instead of the fused score kernel and two-level top-k | llm deepseek4 |
| `NS_DS4_MULTI_CACHED` | on | 0: the IQ experts' multi-matrix kernel loads each row's activations again instead of holding them over a sub-group's run of rows | kernels:llm deepseek4 |
| `NS_DS4_MULTI_DENSE` | on | 0: decode's dense products of one input a launch a matrix (shared kernels) instead of one multi-matrix launch a type | llm deepseek4 |
| `NS_DS4_MULTI_GROUPS` | 1024 | Experiment: work-groups of the multi-expert decode kernels | kernels:llm deepseek4 |
| `NS_SPLIT` | by compute units (B70 + B65: 24) | deepseek41: layers on the first GPU - a part begins at a kv source (2, 8, 14, 20) or, on two GPUs, at an index source (24, 28, 32, 36: its kv source's keys and the candidate blocks mirrored on the second GPU each pass). By default the boundary nearest each card's share of the compute units (B70 256, B65 160 -> 24.6 -> 24). Unsloth IQ2_XXS with the reserve lent (2026-10-21, 512 tokens, medians of three): 24 against 20 tg fast 17.4 -> 20.7, exact 12.2 -> 12.7, a 35K prompt pp 418 -> 442 tok/s, its secret code found. (On the VQ file, before the lending, 24 and 28 had measured slower: an 8.7K prompt 409-493 / 382-412 tok/s against 485, decode 17-18 / 16 against 19) | llm deepseek41 |
| `NS_DS41_ENGRAM_DIR` | `deepseek-engram` beside the model | the directory of DeepSeek-V4.1's two Engram shards (model-00047/48-of-00048.safetensors, read in rows) | llm deepseek41 |
| `NS_DS41_ENGRAM_ALIGN` | 512 | the Engram reads' unit in bytes (a power of two from 512: the drives' logical block, what O_DIRECT needs; 4096 reads whole pages) | llm deepseek41 |
| `NS_DS41_ENGRAM_READERS` | 48 | the Engram's reader threads: its row reads in flight (O_DIRECT, a 512-byte block each: a row's weights, then its scales) | llm deepseek41 |
| `NS_DS41_ENGRAM_CACHE` | 262144 | the Engram rows kept in host memory (264 B each; 0: none) | llm deepseek41 |
| `NS_DS41_ENGRAM_DEDUP` | 1 | an Engram fetch reads each row it asks for once and copies its repeats (a prompt's n-grams repeat: 17% of doc3k's rows, 29% of p8k's, 31% of long32k's); the same bytes. 1214 p8k pp 558 -> 580 (n = 5 / 6), the Engram wait 2.8 -> 1.3 s; 0: every row asked for read | llm deepseek41 |
| `NS_DS41_MTP` | 0 | 1: DeepSeek-V4.1's three DSpark draft towers loaded (2.9 GiB on the last GPU) and drafting - a gain on code (+3%, 84% kept), a loss on prose (59% kept: 15.7 against 20.3 tok/s) | llm deepseek41 |
| `NS_DS41_DRAFTS` | 2 | the DSpark towers' drafts a verify pass checks (1..7; a third is rarely kept) | llm deepseek41 |
| `NS_DS41_HOST_LRU` | 0 | 1: a full pinned host tier gives its least recently used expert back to the file to take a VRAM expert moved down (the loaded tier's least profiled first), so both tiers follow the text being read; no gain measured (tg 12.2 against 12.9 tok/s over 1,024 tokens after a 2.5K prompt), so off: the tier keeps the experts it was loaded with | llm deepseek41 |
| `NS_DS41_PIN_GIB` | 40 | pinned host memory for the experts that do not fit VRAM (at most what is available less 12 GiB); set, it also caps the server's own estimate (what is available less 10 GiB and the prompt cache), which leaves out the engine's staging slots (XQ: ~12 GB more) | llm deepseek41 |
| `NS_DS41_FREE_GIB` | 0.75 | VRAM each GPU keeps free beyond the plan (the xe driver has no out-of-memory path; the plan's own reserve for a pass is generous: at 0.75 an 8.7K prompt and 256 tokens peaked at 30.3 of 32 GiB - 2.4 GiB free -, at 1.5 at 29.5) | llm deepseek41 |
| `NS_DS41_FILE_AHEAD` | 8 | decode reads ahead (`NS_DS41_READERS` threads, a job a slab, into the staging slots) at most this many of the next layer's likely experts that only the file holds, from its router's guess (0: none) | llm deepseek41 |
| `NS_DS41_IDX_BENCH` | unset | `llm kernels` only: N1,N2,.. key counts - times the indexer's scores, its top-k and the two-level top-k at each (random keys, a prompt step's rows) and checks the two pick the same; nothing else runs | llm deepseek41 |
| `NS_DS41_IDX_ORDER` | 1 | the indexer's full scoring runs the rows of one span of keys side by side (the keys read from L2 by all of them); 0: each row's spans in turn (every key read from memory once a row) | llm deepseek41 |
| `NS_DS41_IDX_TWO` | 196608 | from this many keys an index source's top-k is taken in two levels (the blocks' maxima, the best blocks, their keys scored again, the top-k among them: the same picks); 0: never | llm deepseek41 |
| `NS_DS41_VISION` | the `*.vision.gguf` beside the model | the vision sidecar's file (DeepSeek-V4.1-Flash.vision.gguf: the ViT, the aligner, the image span's rows and the routers' image biases); 0: none (the model reads no images) | llm deepseek41 |
| `NS_DS41_VISION_DUMP` | unset | PREFIX: an image's patches, ViT output and rows written as raw float32 to PREFIX.patches.f32, .vit.f32, .rows.f32 (a check against the reference) | llm deepseek41 |
| `NS_DS41_KV_FUSE` | 1 | decode's fused launches: a layer's window keys normed, rotated, simulated and written to the ring in one; the attention output rotated back and simulated in one (both only with the simulation on); an mHC half's mixes, collapse and norm in two; two products of the same input in one at one row (q_a with kv, the shared gate with up, the router with the next layer's guess); 0: the separate kernels (not bit-identical to the fused ones: the logits differ from the first decode row, at ULP level at first - measured 2026-12-16, see the port doc's same-weights agreement question) | llm deepseek41 |
| `NS_DS41_FUSE` | 1 | decode rows (<= 8; the silo's fuse.cpp / k41.cpp, the same numbers): Q8_0 products in one launch over one quantization (q_a with kv, the shared gate with up; o_a's 8 groups at one row from one quantized row), q_a's norm + its Q8_1 for q_b + kv's post in one launch, the attention's residual update made inside the FFN half's mixes; 0: as before (2026-12-05 round 3) | llm deepseek41 |
| `NS_PROFILE_FROM` | unset | N: with NS_PROFILE=1, the profile restarts at decode step N (0: decode only; 64: past the warm-up after an unseen prompt) | llm deepseek41 |
| `NS_DS41_ATT_FUSE` | 1 | decode's attention (the XMX split form) with q's rotation and fp16 copy in one launch and the merge with the output's rotation back + simulation in one: 3 launches a layer instead of 5, the same numbers; 0: apart | llm deepseek41 |
| `NS_DS41_GPU_ROUTE` | 1 | decode routes one token on the GPU (the router's best, their weights, the products' tables from a slot table of VRAM-resident experts) and queues those experts' products before the host reads the routing; the host then does the rest (experts not in VRAM, the bookkeeping); off with the draft towers; 0: the host routes first | llm deepseek41 |
| `NS_DS41_FILE_AHEAD_P` | 0.4 | the chance of use (the guess's, from the measured rank hit rates) from which decode reads a file expert ahead (guesses that miss take the drive from the reads that matter). 512 tokens, IQ2_XXS fast: 0.2 started 13,200 reads ahead and took 672 (~280 MB a token, the drive's whole rate), tg 18.4-18.9; 0.4 started 6,281, took 670, tg 21.4; 0.6 / 0.9 the same tg. Exact: 0.2 10.6-11.7, 0.4 11.7-11.8 (on the VQ file, 0.2 against the old table had taken 8.7 -> 14.4) | llm deepseek41 |
| `NS_DS41_GPU_ARGMAX` | 0 | a plain greedy decode token's argmax runs on the GPU (the logits stay there, one id comes back; the lowest index of an exact tie, where the host pick takes the last) | llm deepseek41 |
| `NS_DS41_FUSE2` | 0 | decode's second round of fusions, 1: all, or 0x1 the attention output's Q8_1 made by the merge launch, 0x2 the shared expert's swiglu with its down quantization, 0x4 the routed experts' swiglu with theirs, 0x8 a layer's closing hc_post with the next layer's first mHC launch; 0: none | llm deepseek41 |
| `NS_DS41_LAUNCH_COUNT` | 0 | 1: the report counts a decode token's kernel launches by card, layer part and kernel (debug) | llm deepseek41 |
| `NS_DS41_BREAKDOWN` | 0 | 1 (with NS_PROFILE=gpu): the report splits a steady decode token by device stamps at each layer's boundaries (attention half, router + VRAM products + shared expert, read back + host routing, host turn, copy wait, other products + combine, layer start) per card, with the host counters over the same window (debug; the stamps add ~280 launches a token) | llm deepseek41 |
| `NS_DS41_BD_FROM` | 64 | the decode step NS_DS41_BREAKDOWN's window starts at | llm deepseek41 |
| `NS_DS41_BD_ATTN` | 0 | 1 (with NS_DS41_BREAKDOWN): the attention half in parts by card - Engram + mixes, q_a + kv, post (norms, rotation, ring), compressor, indexer, q_b, attend, o_a, o_b; "attention half" is then the rest (the mirror, the FFN half's mixes). Nine more stamps a layer (exact doc3k steady ~3.5 ms slower with them) | llm deepseek41 |
| `NS_DS41_TRACE_READS` | 0 | 1: the report adds decode's file reads by layer (staged, reads ahead taken and of them already done when taken, the layer's file wait) and the time finished reads waited for their copy up to be queued (a measurement; whole run, a token = DEC_STEPS) | llm deepseek41 |
| `NS_DS41_TRACE_EXPERTS` | unset | a path: decode's expert placement written there, a JSON line an event (a measurement; nothing else changes): each store's state at its first decode event (`S`: VRAM and host slots' experts and ticks, free host slots, usable VRAM slots), each decode layer's demand on a store (`E`: the experts, the tier each was in - V VRAM, P VRAM by a prefetch, R pinned host, A the file read ahead, F the file staged - the moves `d`/`k` down, `u` up, `e` host slots given back to the file, the ensure's host time `ns` and its file wait `nf`), each prefetch (`P`: the guess's list, its limit, the candidates) and each read ahead (`A`). The round-5 harness's replay.py reruns the stores' host-tier policies on it (docs/ports/deepseek41-1214.md, Timing round 5) | llm deepseek41 |
| `NS_DS41_BD_DUMP` | unset | a path (with NS_DS41_BREAKDOWN): each decode token's breakdown written there, a JSON line a token (device ns by segment and card, the cards' spans, the wall) - per-token stage times for a replay (a measurement) | llm deepseek41 |
| `NS_DS41_Q6K_MULTI` | 1 | decode's Q6_K products that share an input or a quantized row in one launch (ns_ds41_q6k_multi, the shared wide Q6_K kernel's sums: q_a + kv, o_a's eight groups, the shared gate + up; q_b reads the Q8_1 made with q_a's norm): the same numbers; B65's Q6_K layers ~230 launches a token fewer, steady decode -0.8 ms a token; 0: a quantization and a launch each | llm deepseek41 |
| `NS_DS41_SPLIT_READ` | 0.4 | with NS_DS41_REPLICA and O_DIRECT: the share of every expert slab read from the copy, the rest from the main file at the same time (a 4 KiB boundary between): an expert's three slabs become six reads over both drives; steady decode -3.0 ms a token (3K document); decode's reads only (a prompt's queue collapses the QLC copy: pp -8%); 0: whole slabs, each from one drive by NS_DS41_REPLICA_SHARE | llm deepseek41 |
| `NS_DS41_COPY_SPLIT` | 0 | decode's copies up of an expert in two parts, gate + up first: the arriving experts' gate + up products start while the downs copy (measured: the device's copy wait 7.0 -> 5.6 ms, end to end within noise) | llm deepseek41 |
| `NS_DS41_PIPE_UP` | 1 | decode's misses copied up as early as each allows: the pinned tier's before the drive reads are waited for, the staged reads started at once (the reads ahead waited for meanwhile), each file expert's copy queued as soon as its own read is in, the slots fixed up front in the misses' order - the same experts and numbers (1214 exact doc3k steady 50.1 -> 49.3 ms a token, long32k 55.0 -> 53.9, copy wait B70 4.16 -> 3.61 ms; `-fast` unchanged); 0: every swap after the layer's last read, as before | llm deepseek41 |
| `NS_DS41_GUESS_EARLY` | 0 | the next layer's guess work (prefetch copies, file reads ahead) right after a layer's products are queued instead of after its combine (measured: no gain) | llm deepseek41 |
| `NS_DS41_CRIT_MAIN` | 0 | decode's staged file reads (the ones a layer waits on) from the main drive only (measured: +0.9 ms a token, slower) | llm deepseek41 |
| `NS_DS41_DRAFT_STOP` | 0 | with the DSpark drafter (NS_DS41_MTP=1): drafts after the first stop at the first whose top-1 probability is under NS_DS41_DRAFT_P (0.88) or where the running product of 0.25 + 0.75 p falls under NS_DS41_DRAFT_PROD (0.70); the depth adapts (up after full accepts in a row, down after rejections) from NS_DS41_DRAFT_DEPTH0 (2) up to NS_DS41_DRAFTS | llm deepseek41 |
| `NS_DS41_DRAFT_P` | 0.88 | NS_DS41_DRAFT_STOP's top-1 probability bar | llm deepseek41 |
| `NS_DS41_DRAFT_PROD` | 0.70 | NS_DS41_DRAFT_STOP's running product bar | llm deepseek41 |
| `NS_DS41_DRAFT_DEPTH0` | 2 | NS_DS41_DRAFT_STOP's starting depth | llm deepseek41 |
| `NS_DS41_ECHO` | 1 | copy drafts: the decoder indexes its conversation (the server's prompt and committed tokens: a bigram index, 4 bytes a token) and each step builds the echo's chain of guesses (each of the latest 64 earlier places of the last pair votes for the token after it by the square of its match's length, up to 32 back); the planner verifies [token, chain] in one pass of up to 8 rows instead of a plain step (or the towers' drafts on the -draft card, which then make none) when its expected tokens a millisecond beat the conversation's measured rate by 40% (15% once the echo has been right 16 times in the conversation and as often as it claimed) - each guess's chance by its match length and share, scaled by the echo's record in the conversation (every step's chain against the committed tokens); a pass's time a measured shape (a row ~0.55 of a one-row pass) times the conversation's measured one-row time (its copy steps' own once measured); the first guess at least 0.8 likely; a chain at most 3 guesses + 2 for each right one so far. Verify rows are one-token rows (NS_DS41_ROW_EXACT), each guess kept when the token drawn for its row is the guess: the same text. Off with the margin gate, DRY, the Looped adapter and cold experts left out (the -fast card: which experts are left out follows the passes' order); not at a prompt read's stops (NS_SERVE_ADMIT_MS) or in pair rounds. 0 off (--opt-echo) | llm deepseek41 |
| `NS_DS41_ECHO_ROWS` | 8 | with NS_DS41_ECHO: the most rows a copy chain's verify pass has (2..8, the decode path's widest) | llm deepseek41 |
| `NS_DS41_ECHO_FIX` | unset | N: every copy chain of at least N - 1 guesses verified at N rows, the planner bypassed (a timing aid) | llm deepseek41 |
| `NS_DS41_STEPLOG` | unset | FILE: a line a decode step with copy drafts on (position, plain / towers / copy, rows, tokens kept, ms, the echo's trust) | llm deepseek41 |
| `NS_DS41_MTP_NODRAFT` | 0 | debug: with NS_DS41_MTP=1 the towers load (and decode routes on the host, as verify passes do) but nothing is drafted - the reference a drafting run's text is compared with | llm deepseek41 |
| `NS_DS41_COUNT_FROM` | 32 | the decode step the launch count starts at | llm deepseek41 |
| `NS_DS41_STD_RPS` | 2 | rows a sub-group's decode product of an Unsloth-form expert works at once (1, 2 or 4; their loads issued together) | llm deepseek41 |
| `NS_DS41_ODIRECT` | 0 | 1: the experts are read from the model's files with O_DIRECT (an aligned span into a thread's own buffer, the wanted bytes copied out) - one cold read is faster, but decode loses the page cache's hits (13.6 -> 12.7 tok/s) | llm deepseek41 |
| `NS_DS41_READ_BENCH` | none | `llm kernels` on an Unsloth-form file times the experts' file reads instead (one expert at a time, buffered and O_DIRECT, then 4 / 16 / 32 in flight) | llm deepseek41 |
| `NS_DS41_MMV_BENCH` | none | `llm kernels` on an Unsloth-form file times the decode products instead: layers 0 and 20's dense ones (the file's type on the shared mmvq, and as q4_K; hot in the GPU's cache, so small matrices read high) and each expert type's six-expert launch over 48 different experts (float32 against split Q8) | llm deepseek41 |
| `NS_DS41_GEMM_BENCH` | none | `llm kernels` on an Unsloth-form file times a prompt's expert products at N1,N2,.. tokens per layer type (the fp16 expansion + oneMKL GEMMs against ns_ds41_std_gemm from the blocks, 8 experts in turn) and their agreement; nothing else runs | llm deepseek41 |
| `NS_DS41_COLD_SKIP` | 0 | decode leaves out a routed expert held by neither VRAM nor host memory (nor being read ahead) whose share of the layer's routing weight is under this (an approximation: measure `generate --score`) | llm deepseek41 |
| `NS_SCORE_ROWS` | 8 | `generate --score`: rows (1-8) fed a pass (1: as decode runs them) | llm |
| `NS_SCORE_TAP_PASS` | off | `generate --score` with `NS_TAP_SAVE=DIR`: the named steps of scoring pass N (1 = the first decode-width row) go to DIR, the prompt's pass not (a measurement: two paths' folders compared offline) | llm |
| `NS_SCORE_PREFILL` | off | `generate --score`: K1,K2,.. - row K again as the last row of a prompt pass (the prompt and the text's first K tokens fed at once), printed against the decode-width row: top-1, margin, max logit difference (a measurement: prefill against decode) | llm |
| `NS_SCORE_PREFILL_TAP` | off | with `NS_SCORE_PREFILL`: DIR/K<k>/ gets that prompt pass's named steps | llm |
| `NS_DS41_COLD_RENORM` | 0 | with `NS_DS41_COLD_SKIP`, the experts kept have their weights scaled by (all / kept) | llm deepseek41 |
| `NS_DS41_COLD_SKIP_AHEAD` | 1 | with `NS_DS41_COLD_SKIP`, also leave out an expert whose read ahead is on its way (0: wait for those) | llm deepseek41 |
| `NS_DS41_AHEAD_SKIP_BAR` | 0.75 | with `NS_DS41_COLD_SKIP`, decode reads a file expert ahead only when its guessed share of the routing weight is at least this many times the skip bar (those below would be left out when picked); 0: every guess | llm deepseek41 |
| `NS_DS41_STD_OA` | 0 | 1: decode's grouped o_a (a Q8_0 / Q6_K one) in one launch of the std kernel (alone faster, end to end no gain) | llm deepseek41 |
| `NS_DS41_STD_KU` | 1 | blocks a sub-group's decode product of an Unsloth-form expert decodes before multiplying (1, 2 or 4; their loads in flight together) | llm deepseek41 |
| `NS_DS41_DENSE_Q4K` | 0 | 1: attention's and the shared expert's Q8_0 weights are requantized to q4_K when loaded (Q6_K ones too, and the XQ file's F16 Engram projection; half the bytes a decode token reads, the fused q4_K kernels apply; an approximation, a few seconds more at load) | llm deepseek41 |
| `NS_DS41_DENSE_Q4K_ROLES` | qa,qb,kv,oa,ob,shgate,shup,shdown | which Q8_0 weights `NS_DS41_DENSE_Q4K` requantizes (a comma list; a Q6_K one of the eight always: its shared product is slow). All eight are fastest in decode (GPU time a token 35.0 ms against 37.4 with only oa,ob; keeping qa,qb,kv,ob in Q8_0: the B70's dense products 6.5 -> 7.8 ms) - though measured alone, even cold from VRAM, Q8_0 looked as fast for qa, kv, qb and ob | llm deepseek41 |
| `NS_DS41_DRY` | 0 | DRY against repeated runs (llama.cpp's sampler, in this engine): a token that would extend a run of this turn's generated tokens already seen earlier loses this x `NS_DS41_DRY_BASE`^(run - `NS_DS41_DRY_ALLOWED`) of its logit; runs stop at tokens with a newline, `:`, `"` or `*`, which are never penalized; the prompt's tokens never count (0: off) | llm deepseek41 |
| `NS_DS41_DRY_BASE` | 1.75 | with `NS_DS41_DRY`, how fast the penalty grows with the run's length | llm deepseek41 |
| `NS_DS41_DRY_ALLOWED` | 2 | with `NS_DS41_DRY`, the shortest run penalized | llm deepseek41 |
| `NS_DS41_ENGRAM_SHARED` | 0 | 1: the Engram's Q5_K / Q6_K rows through the shared dequant kernels instead of the silo's std ones (a measurement switch) | llm deepseek41 |
| `NS_DS41_FILL_LENT` | 0 | 1: the big prompt arena's slots, lent to the expert stores while no prompt pass needs them, filled at load with the profile's next experts (else empty until decode's misses fill them). With `NS_DS41_TAKE_PART` a short prompt keeps most of them: the IQ2_XXS cards set it (2026-12-05 round 2: g3k decode reads at 16K chunks 4,411 -> 4,113) | llm deepseek41 |
| `NS_DS41_LEND_SPREAD` | 1 | the big prompt arena lent to every expert store by its VRAM bytes (0: all of it to the largest store - at 16K chunks one group of layers then held twice the VRAM experts a layer of the others) | llm deepseek41 |
| `NS_DS41_STD_Q8` | 1 | decode's Unsloth-form expert products against the activations quantized to int8 (split Q8 layout, dp4a: `mmvq.cpp`, the deepseek4 silo's scheme with IQ1_S, IQ2_XS and Q2_K added); expert products ~11% less GPU time, perplexity unchanged (3.4457 / 4.0464 against 3.4454 / 4.0367); 0: `std.cpp`'s float32 kernel | llm deepseek41 |
| `NS_DS41_SKIP_HOST` | 0 | 1 (a measurement - wrong output): `NS_DS41_COLD_SKIP` also leaves out experts only the pinned host tier holds, so decode never waits for a swap: the ceiling of free misses | llm deepseek41 |
| `NS_DS41_LEND_RESERVE` | 1 | decode's expert stores also take the VRAM the prompt passes' reserve leaves free (what is free at decode's first step less `NS_DS41_FREE_GIB`, the sessions' held-back caches and 1 GiB; ~5.6-6.1 GiB a card at a 16384-token chunk, ~1,200 more experts over two cards), filled at once from the pinned host tier; given back (its experts moved down, the buffer freed) before a pass that needs the big arena, lent again after. Swaps a 256-token decode: exact 8,061 -> 5,149, fast 3,691 -> 2,176; perplexity unchanged (3.4434 / 4.0182). 0: only the big arena is lent | llm deepseek41 |
| `NS_DS41_TAKE_PART` | 1 | a prompt pass takes back only the lent slots under the part of the big arena it needs (t MiB + 256 MiB) and only the passes'-reserve buffers the free memory is short by (largest store first); 0: all of both, every pass over the small arena | llm deepseek41 |
| `NS_DS41_FILE_AHEAD_FAR` | 0 | decode's file reads further ahead: the routers of this many layers after the next run on a layer's input, and up to `NS_DS41_FILE_AHEAD_FAR_TOP` (3) of each one's best `NS_DS41_FILE_AHEAD_FAR_RANK` (8) that only the file holds read ahead. Measured worse (2: tg 10.3 against 18.3 tok/s, 32K more reads in 512 tokens; the one-layer reads ahead are already 5% used: 672 of 13,207) | llm deepseek41 |
| `NS_DS41_FILE_AHEAD_FAR_TOP` | 3 | see `NS_DS41_FILE_AHEAD_FAR` | llm deepseek41 |
| `NS_DS41_FILE_AHEAD_FAR_RANK` | 8 | see `NS_DS41_FILE_AHEAD_FAR` | llm deepseek41 |
| `NS_DS41_MMVQ_GROUPS` | 1024 | work-groups of a `NS_DS41_STD_Q8` launch (each fills its grid table once; 256 and 4096 measured slower) | llm deepseek41 |
| `NS_DS41_MMVQ_ROWS` | 2 | rows a sub-group of a `NS_DS41_STD_Q8` launch works at once (1, 2 or 4; 4 measured slower) | llm deepseek41 |
| `NS_DS41_PROMPT_PREFETCH` | 1 | a prompt pass starts reading the next layer's file experts while it computes this one | llm deepseek41 |
| `NS_DS41_COLD_SKIP_PROMPT` | 0 | a prompt pass leaves out a file-only expert that gets at most `NS_DS41_COLD_SKIP_PROMPT_MAX` tokens, all with a routing-weight share under this (an approximation: measure the perplexity after such a prompt) | llm deepseek41 |
| `NS_DS41_COLD_SKIP_PROMPT_MAX` | 4 | the most tokens such an expert may get | llm deepseek41 |
| `NS_DS41_STANDIN` | unset | expert stand-ins (docs/ports/deepseek41-1214.md, Stand-ins): a file of rank-k affine sketches of every routed expert (`nextsycl llm standins-fit`); an expert cold skip would leave out (neither VRAM nor host memory, under the share bar) gets its sketch in its row instead of zeros, weighed like the real one. Unset: none of it runs (every card's numbers as before). An approximation, like cold skip: measure with `llm audit`. Turns off copy drafts and the server's pair rounds and prompt stops, as cold skip does | llm deepseek41 |
| `NS_DS41_STANDIN_DECODE` / `_PROMPT` | 1 / 1 | with stand-ins: in decode passes (up to 8 rows) / in prompt passes | llm deepseek41 |
| `NS_DS41_STANDIN_SKIP` | `NS_DS41_COLD_SKIP` when set, else 0.2 | with stand-ins: decode's share bar - a file expert (or one still being read ahead, unless `NS_DS41_COLD_SKIP_AHEAD=0`) under it for every row is stood in; above 1, every such expert | llm deepseek41 |
| `NS_DS41_STANDIN_SKIP_PROMPT` / `_PROMPT_MAX` | `NS_DS41_COLD_SKIP_PROMPT` when set, else 0.3 / `NS_DS41_COLD_SKIP_PROMPT_MAX` | with stand-ins: a prompt pass's share bar and the most tokens a stood-in expert may get | llm deepseek41 |
| `NS_DS41_STANDIN_PRIO` | 0 | with stand-ins: 1 = the share is w^2 * left (the sketch's error) normalized over the token's experts (LocalMaxxer's priority); 0 = w over the token's weight sum (cold skip's) | llm deepseek41 |
| `NS_DS41_STANDIN_ANCHOR` | 0 | with stand-ins: 1 = anchor tokens (positions 0-1, and from layer 2 a state whose cosine with the first position's is over 0.25) and vital experts (typical output at least 8x the layer's median) are always the real ones | llm deepseek41 |
| `NS_DS41_STANDIN_PUFF` / `_PUFF_PROMPT` | 1 / 1 | with stand-ins: the scale of a stand-in's row in decode / in prompt passes (LocalMaxxer used 0.4 in decode) | llm deepseek41 |
| `NS_DS41_STANDIN_KEEP` | 0 | with stand-ins: a host-tier expert under this share is stood in too (no copy up); 0 never | llm deepseek41 |
| `NS_DS41_STANDIN_WARM` | 0 | with stand-ins: decode reads up to N of a layer's stood-in file experts in the background (after the layer's own misses), and an expert whose read finished is the real one next time | llm deepseek41 |
| `NS_DS41_STANDIN_RANKS` | the file's | with stand-ins: the first K ranks of the file only (its ranks are nested) | llm deepseek41 |
| `NS_DS41_STANDIN_MAX_LEFT` | 1 | with stand-ins: an expert whose sketch misses this much of its output or more (its held-out `left` at the ranks used) is left out (zero) instead of stood in | llm deepseek41 |
| `NS_DS41_STI_CAPTURE` | unset | a folder: every exact layer pass's FFN inputs, routing and each routed expert's output rows appended there (L<nn>.bin, bf16), the data `llm standins-fit` reads; a reset session starts the next text. Slow (a sync and read-back a layer) and large (~2.8 MB a token) | llm deepseek41 |
| `NS_DS41_PROMPT_PREFETCH_MIN` | 4096 | the fewest tokens in a pass for that prefetch (below, the early reads only contend with the layer's own: XQ 2,561 tokens 15.8 -> 19.2 s with it; 9,901 tokens fast 28.3 -> 24.1 s)  The 1214 cards set 2048 (2026-12-15 round 3, with NS_DS41_PROMPT_REFILL: doc3k pp 293 -> 306 at 1024, n = 5 each; the code prompt, 1,634 tokens, lost 16% when its next layer was read whole: 201 -> 168 at 512) | llm deepseek41 |
| `NS_DS41_READERS` | 16 | the read-ahead's reader threads (a job a slab of an expert in ggml's row types) | llm deepseek41 |
| `NS_DS41_REPLICA` | unset | a folder holding copies of the model's files (the same names and sizes; any of them) on another drive: the experts' file reads split between each file and its copy (each expert always from the same one), so both drives read at once | llm deepseek41 |
| `NS_DS41_REPLICA_SHARE` | 40 | percent of the experts read from the `NS_DS41_REPLICA` copies (40: a 4.8 GB/s drive beside a 7.3 GB/s one) | llm deepseek41 |
| `NS_DS41_PROMPT_READERS` | 32 | the reader pool's threads at least this many (a prompt pass's file-only experts, a job a slab: 32 reads in flight keep the drive busier than 16) | llm deepseek41 |
| `NS_DS41_PROMPT_ODIRECT` | 1 | a prompt pass's expert reads O_DIRECT (0: through the page cache, which a long prompt's tens of GB churned beside the pinned memory - reclaim stalled the reads for seconds) | llm deepseek41 |
| `NS_DS41_MTP_GREEDY` | 0 | 1, with `NS_DS41_MTP=1`: every token its row's argmax, a draft kept when it is the argmax, whatever the request's temperature (the load fails without the towers); `--temp 0` does the same without it | llm deepseek41 |
| `NS_DS41_SUBST` | unset | KEEP, with `NS_DS41_MTP=1`: in a verify pass's rows after the first, the KEEP best routed experts stand and any other held by neither VRAM nor host memory is replaced by the next ranked resident expert, at the missing one's weight (an approximation; the first row is never touched; the load fails without the towers) | llm deepseek41 |
| `NS_DS41_GATE` | 0 | the margin gate: a decode token whose top-two logit gap is under this (`inf`: every token) is recomputed with its layers' routed experts from `NS_DS41_GATE_EXPERTS`, the rest of the model as loaded, and the sampler reads the corrected logits (at any temperature); the load fails when the second set is missing or of another geometry. docs/reviews/promethevs.md has its agreement at each gate | llm deepseek41 |
| `NS_DS41_GATE_EXPERTS` | none | the margin gate's second GGUF set (its first shard) | llm deepseek41 |
| `NS_DS41_GATE_SELF` | 0 | 1 (a check): the gate's recomputations read the model's own experts from their store instead of the second set: with the model itself as `NS_DS41_GATE_EXPERTS`, the same rows to the bit as the second-set path | llm deepseek41 |
| `NS_DS41_GATE_NEAR` | 0 | with `NS_DS41_GATE`: an overturn by less than this many logits keeps the cheap word, unless that word has a digit or an operator (0: off) | llm deepseek41 |
| `NS_DS41_DRAFTER` | none | the DSpark drafter file (Unsloth's `dspark-*.gguf`, or `llm requant-draft`'s Q2_K `lowbit-dspark-*.gguf`) of an Unsloth-form model, with `NS_DS41_MTP=1`; else `dspark-*.gguf` in the model's folder or its parent's. Set, it must name a readable file when drafts are on and the model has no towers of its own: missing, a dangling link, not a file or unreadable is a load error naming it | llm deepseek41 |
| `NS_DS41_STD_DIR` | none | `llm kernels` on an Unsloth-form file writes each expert type's raw bytes and its GPU expansion here, and compares with `<tag>.ref.f32` (ggml's own dequantize_row_*) when there | llm deepseek41 |
| `NS_DS41_SPARE` | 8 | decode's empty VRAM slots kept a store: an expert swapped in takes one (its copy up waits for no copy down), the least recently used are moved down afterwards (0: a swap moves its victim down first) | llm deepseek41 |
| `NS_DS41_ROW_EXACT` | 1 | rows of several decode tokens (DSpark verify passes, batches, `--score`) computed as one-token passes compute them: the std form's routed experts an entry a column on the split-Q8 products (an expert two rows share multiplied twice), the router and the next layer's guess a row at a time on the one-token kernel, and host-routed rows' sqrt(softplus) on the GPU (route1's expression, ns_ds41_sqrt_softplus) - spec-check 0 difference, drafting gives the served text; 0: an expert's rows as columns of the float32 kernel, the host's libm (verify rows differed by up to 1e-1 of the logits) | llm deepseek41 |
| `NS_DS41_PICK_TAP` | 0 | 1 (a measurement): each layer's routed expert ids and weights, a row's pairs after another's, go to the tap as ffn_picks-<l> (ids as float; the GPU routing's ascending, the host's in pick order); arithmetic untouched | llm deepseek41 |
| `NS_DS41_DEQ_V` | 2 | a prompt pass's fp16 expansion of the Unsloth form's experts: 2 a fixed number of work-groups (the type's grid into local memory once a work-group), 32-bit indices, 16-byte stores; 1 the first form (a work-group a 4 KB of output). The same values | llm deepseek41 |
| `NS_DS41_DEQ_PER` | 8 | with `NS_DS41_DEQ_V=2`, groups of 8 values a work-item (32 measured the same) | llm deepseek41 |
| `NS_DS41_BOUND_NODEQ` | 0 | 1, a measurement (wrong output): a prompt pass's Unsloth-form experts are not expanded before their GEMMs - nor wait for their staged copies, so it bounds the expansion and the prompt's copy waits together | llm deepseek41 |
| `NS_DS41_QSIM` | on | 0: the model's low-precision simulations (fp8 window keys and attention output, fp4 compressed and indexer keys) left out - a check against a reference without them | llm deepseek41 |
| `NS_DS41_VQ_V` | measured | 0..5: the VQ decode products' kernel variant (0 a sub-group a row on the float32 codebook, 1 a lane a row on the bytes, 2 a lane a row on fp16, 3 a sub-group a row on fp16, 4 a lane a row two bytes at once, 5 by lookup table: each 8 values of x against every codebook entry in local memory) instead of the fastest of them timed at load | llm deepseek41 |
| `NS_DS41_LUT_RUNS` | 32 | Experiment: the runs of 64-column units a row is split into by the VQ lookup-table variant (a work-group a run; their partials added after) | llm deepseek41 |
| `NS_DS41_PROMPT_MMV` | 0 | a prompt pass's experts with at most this many of its tokens multiplied by the decode kernels (8 tokens an entry) instead of the XMX product from the indices (vq_gemm, faster at every count measured) | llm deepseek41 |
| `NS_DS41_PROMPT_MMV_V` | 3 | the decode kernels' variant (NS_DS41_VQ_V's numbers) for those experts | llm deepseek41 |
| `NS_DS41_PROMPT_RING` | 24 | a prompt pass's VRAM staging slots (a slot an expert, from each GPU's expert memory) for the experts in host memory or only in the file: copied up on the copy lane, half the ring a wave, while the others are multiplied (0: host-memory experts read in place, the file's swapped in) | llm deepseek41 |
| `NS_DS41_PROMPT_FILE_SLOTS` | 320 | a prompt pass's pinned slots (each GPU, two halves for two layers) for the experts only the file holds: read on the reader pool while the GPU multiplies the others (0: a wave at a time on the host thread) | llm deepseek41 |
| `NS_DS41_PROMPT_REFILL` | 1 | a prompt pass's file experts past its pinned slots (a 1214 layer has ~200-240 against a half's 160) read on the reader pool into the slots the layer's waves gave up (their copies up done) instead of on the pass's thread a wave at a time; the waves in the order their experts are ready (host memory, the file's being read, the rest). Each expert's rows are its own: the same numbers. 1214 p8k pp 474 (off, one run) against ~575 (with NS_DS41_PROMPT_PRIO); 0: as before | llm deepseek41 |
| `NS_DS41_PROMPT_PRIO` | 1 | the reader pool's jobs for a later layer (the next layer's prompt reads, NS_DS41_PROMPT_AHEAD2's, a part's first layer's) queued behind the running layer's own and decode's (without it NS_DS41_PROMPT_REFILL's reads waited behind the next layer's 160: p8k pp 485 against ~575); 0: one queue in order | llm deepseek41 |
| `NS_DS41_PROMPT_FILES_FIRST` | 0 | with NS_DS41_PROMPT_REFILL, the waves of the file's experts already being read before those in host memory (measured the same: p8k pp 578) | llm deepseek41 |
| `NS_DS41_PROMPT_AHEAD2` | 1 | with NS_DS41_PROMPT_REFILL, once a layer's own reads are all started, the slots its waves give up take the reads of the layer after next (the same half of the slots), so the drives keep reading through the next layer's attention: 1214 long32k pp 765 -> 788 (n = 4 each), p8k within the noise (589 against 580, n = 6); 0: off | llm deepseek41 |
| `NS_DS41_PROMPT_EARLY` | 0 | 1: a part's first layer's file experts read before it runs - at a one-chunk prompt's start (the second GPU's first layer while the first GPU works) and during a part's last layer when another chunk follows. Measured no gain (p8k pp 580 on against 596 off, long32k 788 / 785): the second GPU's reads meet the first's and the Engram's at the start | llm deepseek41 |
| `NS_DS41_DEQ_REPEAT` | 1 | a measurement: a prompt pass's fp16 expansion of each Unsloth-form expert run N times (the same values) - how much of the prompt's time follows the expansion (2: 1214 p8k pp 590 -> 549, long32k 764 -> 735) | llm deepseek41 |
| `NS_DS41_STD_GEMM` | 0 | a prompt pass's Unsloth-form experts of at most this many tokens multiplied on XMX straight from their blocks (ns_ds41_std_gemm, std.cpp: a lane decodes 16 values of its row into a packed B tile, no fp16 expansion) - faster than the expansion + oneMKL only for an expert of up to ~64 tokens on the B70 (40 tokens -16..-37%), slower on the B65's layers and past 64 tokens (decoded again for every 64 tokens); the sums' order is not oneMKL's, so the exact card's text changes (port doc, Speed round 3: prompt passes) | llm deepseek41 |
| `NS_DS41_CHECK_PLACES` | 0 | 1: after every expert-store ensure / prefetch, check that each expert's place names it as its owner and back (VRAM and host slots), and that no host slot is both free and owned; an error names the first break (a test switch: a pass over the store each layer) | llm deepseek41 |
| `NS_DS41_ATTN_CHECK` | unset | `llm kernels MODEL --gpu N`: only the split attention's check - 8 rows at 64 and 72 heads over 4,096 cells (64 splits) against the same rows of a 9-row call | llm deepseek41 |
| `NS_DS41_PIPE_LOG` | 0 | 1: each prompt chunk's time on each GPU of the two-GPU pipeline (and the second's wait for the first), on stderr; 2: and each layer's attention and experts apart (a GPU sync between them) | llm deepseek41 |
| `NS_DS41_WAVE_TRACE` | 0 | 1: a prompt pass's waves' blocking waits for a file read in the report - their time and count, of it the time another read of the layer (not copied up yet) was done, the time the GPU had run dry (needs NS_PROFILE=gpu: a stamp queued at each wait's start), both at once; and the waits for a pinned slot's last copy (a measurement; no sync added) | llm deepseek41 |
| `NS_DS41_PLACE` | expert | Experiment: `layer` fills VRAM, then pinned memory, with the experts in layer order (the last layers of a GPU then live in the file alone) instead of every layer the same share | llm deepseek41 |
| `NS_DS41_VQ_LUT` | 1 | 0: the VQ lookup-table variant left out of the decode products' timing at load | llm deepseek41 |
| `NS_DS41_IDX_XMX` | 1 | 0: the indexer's scores in the scalar kernel instead of on XMX (deepseek4's form for 32 heads; the queries rounded to fp16) | kernels:llm deepseek41 |
| `NS_DS41_IDX_CAND` | 1 | the index sources after the candidate source score only each row's candidate blocks (2,048 blocks of 8 keys) on XMX, then pick among them; 0: every key scored, those outside the blocks masked | llm deepseek41 |
| `NS_DS41_VQ_GEMM_MAX` | 100000 | a prompt pass's experts past NS_DS41_PROMPT_MMV tokens and up to this many multiplied on XMX straight from their indices; more expanded to fp16 for a GEMM (0: all expanded) | llm deepseek41 |
| `NS_DS41_VQ_GEMM_V` | 5 | Experiment: the prompt's XMX expert product's form - 0 its B tiles through local memory, 1 decoded straight into the tiles' registers (8 K slices a work-group), 2 / 3 the same with 4 K slices, 4 / 5 as 2 / 3 and past 32 tokens 8 token tiles a sub-group, 6 / 7 two or four row tiles a sub-group (4 K slices), 8 / 9 two with 8 / 16 K slices | kernels:llm deepseek41 |
| `NS_DS41_GEMM_TEST_N` | 40 | `llm kernels`: the tokens of its vq_gemm check (1..64) | llm deepseek41 |
| `NS_DS41_VQ_BENCH` | 0,1 | `llm kernels`: the VQ decode variants it times | llm deepseek41 |
| `NS_DS41_MMVQ_GRF` | 0 | Experiment: 1: every split-Q8 expert product on the large register file (grf_size 256; the XQ file's mixed one always is) | kernels:llm deepseek41 |
| `NS_DS41_Q4K_CACHE` | none (cli service: /cache/q4k) | a directory: the q4_K blocks `NS_DS41_DENSE_Q4K` requantizes are kept there and read back at the next load (XQ fast load 42.3 -> ~17 s; ~4.7 GiB for XQ) | llm deepseek41 |
| `NS_DS41_Q4K_R` | 4 | Experiment: rows a sub-group of decode's q4_K products (1, 2 or 4) | kernels:llm deepseek41 |
| `NS_DS41_Q4K_COLS` | 2 | decode's q4_K products decode each weight once for all of a pass's columns from this many columns (a verify pass; the same arithmetic a column as the one-column kernel, so verify rows stay bit-identical); 1 one column too, 0 never | kernels:llm deepseek41 |
| `NS_DS41_Q4K_MAGIC` | 0 | Experiment: 1: decode's q4_K products turn the nibbles into floats by their bits (1 + q/16, no conversion; the sums rounded differently) | kernels:llm deepseek41 |
| `NS_DS41_Q4K_XMX` | 1 | decode's q4_K products (the `-fast` card's dense matrices, `NS_DS41_DENSE_Q4K`) on XMX: an ESIMD thread a tile of 16 rows, the nibbles in by transposed 2D loads as DPAS's packed fp16 B operand (1024 + q), x to half (rel. error ~3e-4 against float32's ~2e-7); a column's sums the same for any column count. 0: the float32 kernels (`-fast` doc3k steady 35.84 -> 33.55 ms; docs/ports/deepseek41-1214.md, Speed round 3) | kernels:llm deepseek41 |
| `NS_DS41_Q4K_XMX_S` | 0 (by shape) | Experiment: threads a tile of the XMX q4_K products splits its blocks over (1..32; 0: three for five blocks or fewer, else about `NS_DS41_Q4K_XMX_TT` threads, a thread at least five blocks) | kernels:llm deepseek41 |
| `NS_DS41_Q4K_XMX_TT` | 640 | Experiment: the threads the XMX q4_K products' split aims for | kernels:llm deepseek41 |
| `NS_DS41_VQ_RPG` | 8 | Experiment: sub-groups a work-group of the VQ decode products | kernels:llm deepseek41 |
| `NS_DS41_VQ_RPS` | 1 | Experiment: rows a sub-group of the VQ decode products takes in turn | kernels:llm deepseek41 |
| `NS_DS41_Q4K` | on | 0: decode's q4_K products through the shared Q8_1 quantization and product (o_a a launch a group) instead of this engine's float32 kernel | llm deepseek41 |
| `NS_DS41_DENSE_F16_MIN` | 64 | dense products of at least this many rows in fp16 on XMX | llm deepseek41 |
| `NS_DS41_ATTN_XMX` | on | 0: attention on the vector units instead of XMX (deepseek4's kernels, copied) | kernels:llm deepseek41 |
| `NS_DS41_ATTN_SPLIT` | on | 0: decode rows' attention in one work-group a head group instead of split over the cells | kernels:llm deepseek41 |
| `NS_DS41_ATTN_KB` | 32 | Experiment: cells a decode attention split takes | kernels:llm deepseek41 |
| `NS_DS41_ATTN_G` | 8 from 64 rows, else 2 | Experiment: groups of 8 heads an attention work-group takes | kernels:llm deepseek41 |

| `NS_DS41_PAIR_SERVE` | 0 | 1 (set on the exact 1214 card only): the chat server decodes two requests pipelined over the two cards (speed round 9, docs/ports/deepseek41-1214.md) - when two decode and nothing else waits for the engine, a round of `step_pair` (one card runs one request's token while the other finishes the other's) instead of a batch pass of both; a request alone, a prompt being read, a LogProbChain request, a third waiting all keep the old paths. Refused (the old paths) with the margin gate, DRY, the towers, the Looped adapter, the vision sidecar, `NS_DS41_COLD_SKIP` or `NS_DS41_DENSE_Q4K` (the -fast card), and after the free-VRAM guard tripped (`NS_DS41_FREE_GIB`, at least 1.5 GiB a card, read at each round's start and every 32 tokens: the round pauses and pairs stay off for the process) | llm deepseek41 |
| `NS_DS41_PAIR_FAIL_AT` | unset | a test hook: the server's pair rounds' Nth pass on the second card (from 0, counted over the process) fails as a GPU error would - that request gets the error, the other goes on | llm deepseek41 |

The two-conversation pilot itself (speed round 8) is also reached by its own command, `nextsycl llm pair-check` (docs/checking.md),
which needs no variable; `generate` and the solo path never run it.

### museglimmer

Muse Glimmer 30B (`llm/museglimmer`, its kernels `kernels/llm/museglimmer`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_MG_CHUNK` | 2048 rows when they fit beside the weights and a session, else 1024 or 512 | a prompt pass's rows (at least 16) (--opt-chunk) | llm museglimmer |
| `NS_MG_KV_EXACT` | none | the full-attention layers (comma-separated layer numbers, of 3 7 .. 51) whose caches stay exact halves under NS_KV_QUANT (`none`: none) (--opt-kv-exact) | llm museglimmer |
| `NS_MG_KV_CENTER` | unset (not centred) | under NS_KV_QUANT, the full-attention layers' keys less their calibrated means before they are quantized: a float32 file [full layers][kv heads][128] from `tooling/kv-center.py` (exact for the attention, which has no sink) (--opt-kv-center) | llm museglimmer |
| `NS_MG_DRAFT` | the smallest dflash-*.gguf beside the model, else a Basalt pack's own | the DFlash drafter's GGUF, or `pack`: the drafter a Basalt pack holds (--opt-draft) | llm museglimmer |
| `NS_MG_DRAFTS` | 15 (the drafter's block less one) | tokens drafted a step (0: none) (--opt-drafts) | llm museglimmer |
| `NS_MG_TREE` | 16 | draft trees: a step verifies up to N drafted nodes (2..32) built from DFlash2's selector lattice in one tree-attention pass, verified exactly; 0 or 1: the drafts' one line as before (--opt-tree; docs/ports/muse-glimmer-1.5.md "Draft trees") | llm museglimmer |
| `NS_MG_ECHO` | off | 1: the draft trees' echo - the conversation's earlier continuations of the last tokens (a match of 3+) as fixed children (--opt-echo) | llm museglimmer |
| `NS_MG_ECHO_BASE` | 0.7 | the echo child's weight against the selector: 1 - B^(match length - 1), times its share of the votes (--opt-echo-base) | llm museglimmer |
| `NS_MG_TREE_FLOOR` | 0.02 | a draft tree grows past 16 nodes only for nodes reached with at least this chance (--opt-tree-floor) | llm museglimmer |
| `NS_MG_TREE_ACCEPT` | pq | at a temperature: pq keeps a node's drawn child with min(1, p/q) and draws the residual otherwise; match draws the token as plain sampling and follows a child it names (the line's old rule) (--opt-tree-accept) | llm museglimmer |
| `NS_MG_SEL_SCALE` | off | Experiment: 1 puts the target's logit multiplier and cap on the DFlash2 selector's logits first (Sneo's shortlist; halves the accepted length here) (--opt-sel-scale) | llm museglimmer |
| `NS_MG_WIDE` | one | a draft tree's 17..32 rows in the silo's products: one (default: one work-group takes all the rows, the weights read and decoded once), interleave (one launch, neighbouring work-groups each 16 rows, sharing the weights through the cache), split (two products of 16); the same sums every way (--opt-wide) | kernels:llm museglimmer (silo) |
| `NS_MG_KQ_FRAG` | 2 | the silo's K-quant (Q4_K, Q6_K) decode products: 1, 2 each lane's weight row decoded in its registers straight to the DPAS (kfrag; 1: one set of sub-groups, 16 rows, a work-group; 2: two sets from 2 tokens on), 0 the weights through a tile in local memory as before (kmmvq); every value gives the same sums bit for bit (`llm kernels` checks) | kernels:llm museglimmer (silo) |
| `NS_MG_ECHO_MIX` | blend | the echo's token in a draft tree: blend (into the selector's chances, which are scaled by 1 - w; matches of 3+) or max (at the larger of its own chance - 0.3, 0.5, 0.65, 0.8, 0.9 by its match's length 2, 3, 4-5, 6-11, 12+, times its share of the votes - and the selector's; matches of 2+) (--opt-echo-mix) | llm museglimmer |
| `NS_MG_ECHO_DEEP` | 12 | the echo's deep tree: each tree step first grows a 32-node tree with the echo (the max rule, every child fixed); when at least K of its nodes lie past the drafter's 15 rows (a long copy of the context, which only the echo reaches) that tree is verified, else the usual one; 0: off (--opt-echo-deep) | llm museglimmer |
| `NS_MG_TREE_LINE` | 1 | 0: a draft tree's nodes in the order they grew; default its line of first children first (node k at depth k: the silo's tree attention stages such blocks once, and a step keeping a prefix of the line moves no rows); the same logits either way | llm museglimmer |
| `NS_MG_FUSE` | 1 | 0: a decode or verify pass's small kernels apart, as before 2026-12-25; default the silo's joined kernels (fuse.cpp: q / k norms, rotations and the caches' store in one launch from the stacked product in place, the gate and SwiGLU quantized from there, the post norm in registers); the same bits (`llm kernels` checks) | kernels:llm museglimmer (silo) |
| `NS_MG_TOP16` | 1 | 0: the drafter's 16 candidates a row by the shared radix select (a work-group a row) and pick, as before 2026-12-25; default the silo's ns_mg_top16 (the same candidates in the same order, `llm kernels` checks) | kernels:llm museglimmer (silo) |
| `NS_MG_ATTN_TREE` | fast | a draft tree's attention in the silo: fast (round 4: a long pass's splits before the one holding p0 on attn_flash with the tree's per-row tail compiled out - a kernel holding that code runs ~40% slower even where it never takes it - the rest on the tree kernel; fewer than 8 such splits one launch) or ref (the kernel of before round 4, ns_mg_attn_tree_ref); the same bits (`llm kernels` checks) | kernels:llm museglimmer (silo) |
| `NS_MG_KERNELS` | all | `llm kernels` on a Muse Glimmer file: only these parts, comma-separated - products (the decode products' table and checks, 1 .. 64 columns), top16, fuse (the joined kernels, the post norm timed), attn (the tree attention against its reference, timed) | llm museglimmer |
| `NS_MG_ATTN_CHECK` | 300,5100,21755,65000 | `llm kernels`: the full layer's prompt lengths the tree attention is checked and timed at | llm museglimmer |
| `NS_MG_STEPLOG` | off | Debug: FILE - a line a draft step appended (position, tree size and depth, tokens kept, the root's echo match, the parts' wall times, the committed tokens) | llm museglimmer |
| `NS_MG_KQ_REF_K` | 16384 | Experiment: Q4_K matrices with rows of at least this many inputs (ffn_down's 19968) keep the reference product (kmmvq) up to 16 tokens, where it reads faster there; 0: the register-decoded product for every matrix; the same sums either way | kernels:llm museglimmer (silo) |
| `NS_MG_PLAN` | soft | who prices a draft tree's children: soft (the selector's softmax with the echo mixed in) or net (Sneo's fitted planner, 15 inputs, 32 hidden, 4 outputs; its floors by default) (--opt-plan) | llm museglimmer |
| `NS_MG_TREE_GROW` | unset (with NS_MG_PLAN=net: 0.01,0.03,0.05) | A,B,C: a draft tree grows past 8, 16 and 24 nodes only for a next node worth more than these; cost: grown to NS_MG_TREE nodes and cut where it keeps the most tokens a millisecond by the measured pass costs; off: the NS_MG_TREE_FLOOR rule (--opt-tree-grow) | llm museglimmer |
| `NS_MG_DRAFT_Q8` | off | Experiment: 1 requantizes every drafter matrix to the silo's Q8 at load, as before 2026-12-03 (default: Q4_K / Q6_K kept in their own blocks, Q8_0 packed) | llm museglimmer |
| `NS_MG_DRAFT_FC_WHOLE` | off | Experiment: 1 sizes the half buffer for the drafter's whole fc, as before 2026-12-03 (default: the target's largest matrix, the fc widened a slice of rows at a time) | llm museglimmer |
| `NS_MG_XMX_SHAPE` | 7 | Experiment: the silo's XMX decode products' shape (tiles of 8 rows a sub-group, sub-groups a work-group, blocks an iteration) - 7: 1, 4, 2; 0: 2, 4, 1; 1: 4, 4, 1; 2: 2, 8, 1; 3: 1, 8, 1; 4: 2, 4, 2; 5: 1, 8, 2; 6: 2, 8, 2; 8: 1, 4, 4; 9: 1, 2, 4; 10: 1, 8, 4; 11: 2, 2, 2 (`llm kernels` times them) | kernels:llm museglimmer (silo) |
| `NS_MG_KQ_SHAPE` | 0 | Experiment: the silo's K-quant (Q4_K, Q6_K) decode products' shape (tiles of 16 rows a sub-group, sub-groups a work-group, groups of 64 a step) - 0: by the width (16, 13 or 8 sub-groups splitting a row's groups evenly, 2 a step); 1: 1, 8, 2; 2: 1, 4, 2; 3: 1, 8, 4; 4: 2, 8, 2; 5: 1, 16, 2; 6: 1, 13, 2; 7: 1, 13, 4 (`llm kernels` times them) | kernels:llm museglimmer (silo) |
| `NS_MG_VISION` | the mmproj*.gguf beside the model | Muse Glimmer 1.5's vision tower (its mmproj GGUF); 0: no pictures | llm museglimmer |
| `NS_MG_IMAGE_TOKENS` | 1024 | the most positions a picture takes (4 to 4096; larger pictures are scaled down to fit; transformers allows 4096) | llm museglimmer |
| `NS_MG_VISION_DUMP` | off | Debug: PREFIX - the tower's stream after the embedding and some blocks, the shuffled rows and the picture's rows as raw float32 (`PREFIX.NAME.f32`) | llm museglimmer |
| `NS_MG_VISION_F32` | off | Debug: 1 runs the vision tower's matrices and products in float32 (a check of the half path; slower) | llm museglimmer |
| `NS_MGN` | 1 | A Basalt pack of Muse Glimmer 1.5 (`.basalt`, docs/ports/muse-glimmer-1.5-nvfp4.md): its products from its own silo, kernels/llm/museglimmernvfp4; 0 (also `NS_SILO=0`): the plain path - every matrix expanded to half and multiplied by the shared GEMM, slow, the check (`--opt-nvfp4-silo`) | llm museglimmer (a pack) |
| `NS_MGN_A8` | 1 | With `NS_MGN`: a prompt pass's products (more than 32 rows) W8A8 - the folded weights and the activations rounded to int8, a scale every 256 inputs of a row; 0: exact half weights and half activations in the shared GEMM (`--opt-nvfp4-a8`) | llm museglimmer (a pack) |
| `NS_MGN_ATTN` | 1 | With `NS_MGN`: a prompt pass's attention (more than 32 rows, half or tq8 caches) by the pack's silo - the keys and values unpacked a segment of 16K at a time into the matrix unit's operand order, 16 rows of a head a thread with their queries and sums in registers; 0: the museglimmer silo's (`--opt-nvfp4-attn`) | llm museglimmer (a pack) |
| `NS_MGN_ATTN_P0` | 40000 | The longest prompt `nextsycl llm kernels PACK` (Muse Glimmer's) checks and times the prompt attention after | llm kernels |
| `NS_MGN_CHECK` | 1 | 0: `nextsycl llm kernels PACK` (Muse Glimmer's) runs its timings without its checks | llm kernels |
| `NS_MGN_HASH` | unset | Set: `nextsycl llm kernels PACK` prints a hash of each checked matrix's float32 values, which reference/museglimmernvfp4/decode.py computes from the file on its own | llm kernels |
| `NS_MGN_LAYERS` | 4 | The layers `nextsycl llm kernels PACK` loads and times its products over (more: colder caches) | llm kernels |
| `NS_MGN_SPLITS` | 0 | `nextsycl llm kernels PACK` times the few-row products at these splits of a group's inputs over threads (comma-separated; 0: the silo's own choice) | llm kernels |
| `NS_MGN_TIMES` | 1 | 0: `nextsycl llm kernels PACK` checks only, no timings | llm kernels |
| `NS_MG_PROFILE` | off | Debug: 1 times every kernel (the queue drained before and after each) and lists them after the run | llm museglimmer |
| `NS_INK2_CHUNK` | 2048 rows when they fit beside the weights and a session, else 1024 or 512 | a prompt pass's rows (more than 16) (--opt-chunk) | llm inkling2 |
| `NS_INK2_KV_EXACT` | 5 | the full-attention slots (comma-separated, of 5 11 17 23 29 35 41 47) whose caches stay exact halves under NS_KV_QUANT; `none`: every one quantized (docs/ports/inkling2.md "KV quantization": slot 5 alone moved the distributions as much as all eight) (--opt-kv-exact) | llm inkling2 |
| `NS_GLM_KV_LAYERS` | unset (every MLA layer as NS_KV_QUANT says) | per-layer latent widths over NS_KV_QUANT: `LAYER=off` or `LAYER=tq<N>`, comma-separated (MLA layers 3 7 .. 43, the MTP block 45; `off`: that layer keeps NS_KV's exact rows) - for the per-layer sensitivity runs (docs/kv-quant.md "Phase 2b: GLM") (--opt-kv-layers) | llm glm5next |
| `NS_INK2_FUSED` | on (with the silo) | Experiment: 0 runs decode rows through the silo's products only, each small step its own launch as for a prompt (A/B of the fused decode steps) | llm inkling2 |
| `NS_INK2_PROFILE` | off | Debug: 1 times every kernel (the queue drained before and after each) and lists them after the run; gpu (with NS_PROFILE=gpu) its device time from timestamps, no drains | llm inkling2 |
| `NS_INK2_DEQ_REF` | unset | Debug: a directory of ggml's dequantized rows (`reference/inkling2/deq-ref.cpp`, `<tensor>.f32`): `llm kernels` checks the expansions against them bit for bit | llm inkling2 |
| `NS_INK2_DRAFT` | the smallest `dspark-*.gguf` beside the model | the DSpark drafter's GGUF (Unsloth's `dspark-Inkling-2-Mini-Q8_0.gguf`); loaded when drafts are asked for (`--no-mtp` / LoadOptions.draft off: not) | llm inkling2 |
| `NS_INK2_DRAFTS` | 5 | tokens drafted a step (at most the drafter's block less one: 7; 0: no drafter) | llm inkling2 |
| `NS_INK2_DRAFT_PMIN` | 0.8 | a draft (and those after it) dropped when the drafter gives it less than this probability (fewer rows to verify) | llm inkling2 |
| `NS_INK2_DRAFT_LAZY` | 1 | a decode pass leaves its drafter features in the session; the next drafter pass feeds them first (0: every pass feeds the drafter's caches; docs/ports/inkling2.md round 5) | llm inkling2 |
| `NS_INK2_ECHO` | 1 (0 for a file with a BF16 head: the UD-Q8_K_XL card) | Copy drafts in the inkling2 engine (on by default for UD-Q4_K_XL; off by default for UD-Q8_K_XL, whose copy steps lost on code and the 11K question: 1 turns them on there): the decoder indexes its conversation (a bigram index, 4 bytes a token) and each step builds the echo's chain of guesses (the latest 64 earlier places of the last pair vote by the square of their match's length); the planner verifies [token, chain] in one decode pass of up to 16 rows instead of the DSpark drafter's step (no drafter pass then: its features wait in the session) or a plain step when its expected tokens a millisecond beat the conversation's measured rate (the drafter's steps with their drafter passes) by 40% (15% once the echo has been right 16 times and as often as it claimed and the conversation's copy steps have yielded at least 0.8 of what was expected of them; each guess's chance by its match and the echo's record, the guesses past a step's first token scaled by the copy steps' yield - tokens committed over expected; a pass's time the larger of a measured shape times the measured one-row time and the conversation's steps fitted as a + b (rows - 1): a long context makes each row dearer; where the fit's b / a passes 0.3 every margin grows by 2 x the excess); the first guess at least 0.8 likely, a chain at most 3 guesses + 2 for each guess right since the echo's last wrong one; every guess checked against the vocabulary. The same greedy text (spec-check --rows 2..16: 0 rows differ); at a temperature a copy guess is kept when the sampler's draw is the guess. 0 off (--opt-echo) | llm inkling2 |
| `NS_INK2_ECHO_XCHECK` | 1 | with NS_INK2_ECHO: a planned copy chain is checked against the DSpark drafter's drafts first (the drafter's pass runs anyway): where the drafter, sure of its drafts, parts from the chain within them, the drafter's step goes instead of the copy step (a long sure-looking match that breaks off costs a wide pass, and at a long context every row reads the whole context); 0: the planner's chain as it is (off with NS_INK2_ECHO_FIX) | llm inkling2 |
| `NS_INK2_ECHO_ROWS` | 16 | with NS_INK2_ECHO: the most rows a copy chain's verify pass has (2..16: a decode pass's) (--opt-echo-rows) | llm inkling2 |
| `NS_INK2_ECHO_FIX` | unset | N: every copy chain of at least N - 1 guesses verified at N rows, the planner bypassed (a timing aid) | llm inkling2 |
| `NS_INK2_STEPLOG` | unset | FILE: a line a decode step (position, plain / draft / copy, rows, tokens kept, ms, the echo's trust) - the copy planner's measurements | llm inkling2 |
| `NS_INK2_DRAFT_BACKOFF` | 0 | after N drafter passes in a row that drafted nothing, the next 1, 3, 7, 15 steps go without one (0: a drafter pass every step; 2 lost on code and long documents) | llm inkling2 |
| `NS_INK2_EXPERT_UNION` | on | 0: a decode pass of several rows (a verify) reads an expert the rows share once a row instead of once (A/B) | llm inkling2 |
| `NS_INK2_UNION` | off | Debug: 1 reads a pass's chosen experts back each layer application (a sync each) and reports the distinct experts a pass by its rows | llm inkling2 |

### ricursive

Ripple-65B (`llm/ricursive`, its kernels `kernels/llm/ricursive`).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_RC_CHUNK` | 2048 rows when they fit beside the weights and a session, else 1024 or 512 | a prompt pass's rows (at least 16); a sliding-window layer's ring is a window and a chunk (--opt-chunk) | llm ricursive |
| `NS_RC_HOST` | 0 | Layers the ricursive engine keeps in pinned host memory on the last GPU though VRAM has room (a measurement of streaming; layers that fit no GPU go there anyway) (--opt-host-layers) | llm ricursive |
| `NS_RC_STREAM` | direct | How a ricursive host layer is read: direct (the products read the pinned memory in place over PCIe) or copy (the layer copied to a staging buffer in VRAM first) (--opt-stream) | llm ricursive |
| `NS_RC_HOST_SPARE_GIB` | 8 | Host memory the ricursive engine keeps free whatever it pins for streamed layers (--opt-host-spare-gib) | llm ricursive |
| `NS_RC_LAYERS` | all | Load only the first N layers of the ricursive model, the head after them (a reference check on a truncated model) (--opt-layers) | llm ricursive |
| `NS_RC_DUMP` | unset | A directory the ricursive engine writes every tapped tensor of a pass to (embd, l_out-N, result_norm) as float32, for reference/ricursive-65b/compare.py (--opt-dump) | llm ricursive |
| `NS_RC_FLASH` | 1 | The ricursive engine's attention on XMX from its silo (0: the shared kernel, a parity A/B) (--opt-flash) | llm ricursive |
| `NS_RC_MMVQ` | 1 | 0: the ricursive engine multiplies every one-row pass (the head excepted) through the half GEMM instead of the Q8_1 decode products (a precision A/B; slow) (--opt-mmvq) | llm ricursive |
| `NS_RC_PROFILE` | 0 | 1: the ricursive engine syncs the GPU after each operation and prints the time by operation every 32 one-row passes (a profile; it slows the run) (--opt-profile) | llm ricursive |
| `NS_RC_NGRAM` | 3 | Prompt-lookup drafts of the ricursive engine: up to K (0..7) tokens that followed the last 3 earlier in the conversation, verified with the pending token in one pass; exact (a draft is kept only when the sampled token is it); 0 = off (--opt-ngram) | llm ricursive |
| `NS_RC_Q6K` | unset | Set: the ricursive silo's Q6_K decode product instead of the shared kernel's (~3% faster tg; same text on real prompts, but its sums add in another order, so near ties can flip) | kernels:ricursive silo |
| `NS_RC_MMVQ_GROUPS` | 512 | Experiment: work-groups of the ricursive silo's matrix-vector kernels with a lookup table | kernels:ricursive silo |
| `NS_RC_MMVQ_ROWS` | 0 (each type's own) | Experiment: rows a sub-group (1, 2 or 4) for every 256-block type of the ricursive silo's matrix-vector kernels | kernels:ricursive silo |

### ling3

Ling-3.1-flash (`llm/ling3`, its kernels `kernels/llm/ling3`; docs/ports/ling3.md).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_L3_CHUNK` | the largest the cards hold, at most 4096 | The ling3 engine's prompt pass rows: every pass reads the experts that are off the cards about once, so a wider pass reads less per token; the plan takes 4096, 2048, 1024 or 512 (its arena and pass held beside the layers and the floor); 8192 reads 8K / 38K prompts 5% / 22% faster on hardac1 but costs tg 4-7% (--opt-chunk) | llm ling3 |
| `NS_L3_SPLIT` | 40% of the layers | With two GPUs, the layers on the first (the one that computes less unless NS_L3_ORDER=asis) (--opt-split) | llm ling3 |
| `NS_L3_ORDER` | by speed | `asis`: the ling3 engine's cards in the order given, not the slower first | llm ling3 |
| `NS_L3_VRAM_GIB` | what is free after the arena, the sessions' states and the spare | VRAM a card may fill with the ling3 engine's kept experts (--opt-vram-gib) | llm ling3 |
| `NS_L3_PIN_GIB` | MemAvailable less 16 GiB, at most 40 | Pinned host memory, in all, for more of the ling3 engine's kept experts (--opt-pin-gib) | llm ling3 |
| `NS_L3_SPARE_GIB` | 1.9 (at least 1.6) | VRAM a card keeps free beside the ling3 engine's layers, arena and states | llm ling3 |
| `NS_L3_CACHE_GIB` | MemAvailable less the margin | The ling3 engine's warm tier: experts read through the page cache at load, at most this (--opt-cache-gib) | llm ling3 |
| `NS_L3_CACHE_MARGIN_GIB` | 8 | MemAvailable the ling3 warm tier leaves | llm ling3 |
| `NS_L3_CACHE_DROP` | 1 | 0: the ling3 engine leaves what earlier runs left of the model's files in the page cache at load (by default it drops it first) | llm ling3 |
| `NS_L3_DIRECT` | by the expert | 1: every ling3 expert read O_DIRECT; 0: all through the page cache; default the warm tier cached, the rest O_DIRECT (--opt-direct) | llm ling3 |
| `NS_L3_SPLITREAD` | 4 | Pieces a ling3 expert matrix is read in at once, each its own request to the drive | llm ling3 |
| `NS_L3_DYNAMIC` | 1 | 0: the ling3 experts stay where the load put them; by default decode keeps each layer's most recently used in VRAM and the next in pinned memory (--opt-dynamic) | llm ling3 |
| `NS_L3_FREE` | 2 | VRAM places a ling3 layer keeps empty for experts coming in (decode) | llm ling3 |
| `NS_L3_LANE` | 1 | The copy lane (0, 1, 2 = alternating) the ling3 engine copies pinned and file-read experts into VRAM on | llm ling3 |
| `NS_L3_EXTRA` | 1 | 0: the ling3 prompt arena stays while decoding (by default its VRAM becomes empty expert places between prompts) | llm ling3 |
| `NS_L3_GROUPS` | 1 | 0: the ling3 router picks the best 8 of all 512 experts, not from the best 4 of 8 groups as the file says and llama.cpp runs it (--opt-groups) | llm ling3 |
| `NS_L3_AHEAD` | 8 | Decode: the ling3 engine guesses the next layer's routing on the card (its norm and router on this layer's residual, read back with this layer's router) and starts reading its best K guessed experts that are in the file; 0 = none, at most 12 (--opt-ahead; 8 measured the fastest: tg +3-7% on prose / code / 2K docs, 4 and 12 less) | llm ling3 |
| `NS_L3_MLA_FUSED_MAX` | 8192 | The context up to which a ling3 decode pass's MLA runs as deepseek2's one-launch kernel (past it the GEMMs) | llm ling3 |
| `NS_L3_FUSED` | 1 | 0: the ling3 decode experts run as the shared kernels' three products each, not the silo's fused gate+up and down launches (a parity A/B) | llm ling3 |
| `NS_L3_ARENA_GIB` | the plan's (~0.19 GiB + 576 KiB a prompt row) | Debug: the ling3 engine's prompt arena, GiB, in place of the plan's (to measure what a pass takes: the run's profile lines give the arena's most used and the requests past it) | llm ling3 |
| `NS_L3_PIPE` | 1 | 0: a long ling3 prompt on two cards goes chunk after chunk, not the two cards on neighbouring chunks at once | llm ling3 |
| `NS_L3_PROFILE_PROMPTS` | 0 | 1: the ling3 prompt passes count toward the expert profile (NS_EXPERT_PROFILE) too, not only decode's requests | llm ling3 |
| `NS_L3_FORCE` | unset | Debug: a reference dump directory; each ling3 layer's output of a wide pass replaced by the dump's `l_out-N` (exactness per layer) | llm ling3 |
| `NS_L3_DRAFT` | unset | Ling-3.3's DSpark drafter (`dspark-Ling-3.3-flash-Q4_K_M.gguf`) for the ling3 engine, on the last card (3.7 GiB of VRAM from the trunk's experts; it loses at the card's settings: docs/ports/ling33-dspark.md): decode steps verify [token, drafts] in one pass and keep the drafts while they match, the same text as without; loaded when drafts are asked for (`--no-mtp` / LoadOptions.draft off: not); needs the ling3 silo (docs/ports/ling33-dspark.md) (--opt-draft) | llm ling3 |
| `NS_L3_DRAFTS` | 4 | With the ling3 drafter: drafts a step at most (up to its block of 5; a verify pass is one row more, and the engine keeps the KDA states after each row of a pass that wide; 0: the drafter loaded and fed but no drafts, its standing cost) (--opt-drafts) | llm ling3 |
| `NS_L3_DRAFT_PMIN` | 0.7 | With the ling3 drafter: its confidence head's bar - a draft predicted under it, and those after it, are not drafted (0: always NS_L3_DRAFTS) (--opt-draft-pmin) | llm ling3 |
| `NS_L3_ECHO` | 0 | 1: copy drafts for the ling3 engine (the echo: a chain of guesses that follows an earlier copy of the text in the conversation, glm5next's index and planner with ling3's measured pass shape), verified through the drafter's passes when the planner expects more tokens a millisecond than the other path (the drafter's steps, or plain decode); the same text either way; with drafts asked for (docs/ports/ling33-dspark.md) (--opt-echo) | llm ling3 |
| `NS_L3_ECHO_ROWS` | 5 | With ling3 copy drafts: a copy chain's verify pass at most (2-8 rows; the engine keeps the KDA states after each row of a pass that wide) (--opt-echo-rows) | llm ling3 |
| `NS_L3_DRAFT_LOG` | unset | Debug: a file the ling3 drafter and copy drafts append a line a step to (copy or drafter step, the verify pass's rows, the drafts kept, its milliseconds, the next drafts' confidences) | llm ling3 |
| `NS_L3_DRAFT_SHADOW` | 0 | Debug: 1 with the ling3 drafter and NS_L3_DRAFT_LOG: decode plainly, the drafter run after every step and its whole block of drafts and confidences logged (acceptance at every depth without verify passes) | llm ling3 |
| `NS_L3_FILE` | unset | The ling3 model's first shard: `cargo test -p nextsycl-llm-ling3` checks it against the description and prints the types by role | llm ling3 (test) |
| `NS_L3_VISION` | an `mmproj*.gguf` beside the model | Ling-3.3's vision tower (Xylolabs' `mmproj-Ling-3.3-flash-F16.gguf`, `clip.projector_type ling3vl`: pictures in chat); 0: none. Only files with M-RoPE sections (3.3) read pictures; the card sets it to its `vision` file | llm ling3 |
| `NS_L3_VISION_IDLE_S` | 300 | The ling3 vision tower's weights (0.84 GiB: half matrices, float32 vectors) are held in pinned host memory from the first picture until this many seconds pass with none; 0: not held (each picture reads them from the file). The tower runs on the first card in the prompt arena, its weights a layer at a time: no VRAM of its own; a picture's rows are kept with it (8 pictures), so a turn the prompt cache does not hold needs no tower | llm ling3 |
| `NS_L3_VISION_RAM_GIB` | 9 | The MemAvailable the ling3 vision tower's held weights leave: they are held only when this much stays available beside them, and given back (the watcher, every 2 s) when it falls below - the pictures then read the weights from the file | llm ling3 |
| `NS_L3_IMAGE_TOKENS` | 4096 (the file's image_max_pixels) | The most prompt positions a ling3 picture takes (a position: a merged 2 x 2 unit of 16-pixel patches, 1,024 pixels; larger pictures are scaled down to fit); also bounded by the prompt arena the tower runs in | llm ling3 |
| `NS_L3_VISION_DUMP` | unset | PREFIX: a ling3 picture's patches, the stream after the embedding, after blocks 0, 13 and 26, after the merger's norm, and its rows as raw float32 (PREFIX.patches.f32, .embed.f32, .blk0.f32, .blk13.f32, .blk26.f32, .merger_norm.f32, .rows.f32; against reference/ling3/l3-vis-ref.sh's tower dumps) | llm ling3 |
| `NS_L3_TOWER_CHECK` | unset | DIR: `nextsycl llm kernels <shard 1> --gpu N` runs every DIR/*.png through the ling3 vision tower on that card alone (no trunk), writes DIR/NAME.rows.f32 with the plan and the encode time, compares with DIR/NAME.ref.f32 when there (each row's cosine), then checks the picture rotation kernels against the text ones | llm ling3 (test) |

### mistrallarge4

Mistral-Large-4 (`llm/mistrallarge4`, its kernels `kernels/llm/mistrallarge4`, its silo `kernels/llm/mistrallarge4/silo`;
docs/ports/mistral-large-4.md). Not run on a GPU yet: every default below is ling3's measured one or an estimate.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_ML4_CHUNK` | the largest the cards hold, at most 8192 | The mistrallarge4 engine's prompt pass rows (8192, 4096, 2048, 1024 or 512; any number taken, e.g. 16384 - +40% pp at 8K, none at 36K, 1.2 GiB VRAM left: its arena and pass beside the layers and the floor) (--opt-chunk) | llm mistrallarge4 |
| `NS_ML4_ARENA_GIB` | the plan's (256 MiB + 576 KiB a prompt row, measured) | The mistrallarge4 prompt arena, GiB, in place of the plan's estimate (the run's profile lines give its most used) | llm mistrallarge4 |
| `NS_ML4_SPLIT` | 40% of the layers | With two GPUs, the layers on the first (the one that computes less unless NS_ML4_ORDER=asis), moved down to a layer that owns its indexer and leaves no later layer's kv source (layer 35) on the other card (--opt-split) | llm mistrallarge4 |
| `NS_ML4_ORDER` | by speed | `asis`: the mistrallarge4 engine's cards in the order given, not the slower first | llm mistrallarge4 |
| `NS_ML4_VRAM_GIB` | what is free after the arena, the caches and the spare | VRAM a card may fill with kept experts (--opt-vram-gib) | llm mistrallarge4 |
| `NS_ML4_PIN_GIB` | MemAvailable less 16 GiB, at most 40 | Pinned host memory, in all, for more kept experts; shared by the cards' layers, the last card first, a share it cannot use handed to the card before it (--opt-pin-gib) | llm mistrallarge4 |
| `NS_ML4_SPARE_GIB` | 1.9 (at least 1.6) | VRAM a card keeps free beside the engine's layers, arena and caches | llm mistrallarge4 |
| `NS_ML4_CACHE_GIB` | MemAvailable less the margin | The warm tier: experts read through the page cache at load, at most this (--opt-cache-gib) | llm mistrallarge4 |
| `NS_ML4_CACHE_MARGIN_GIB` | 8 | MemAvailable the warm tier leaves | llm mistrallarge4 |
| `NS_ML4_CACHE_DROP` | 1 | 0: the model files' pages earlier runs left in the page cache stay at load (by default dropped first) | llm mistrallarge4 |
| `NS_ML4_DIRECT` | by the expert | 1: every expert read O_DIRECT; 0: all through the page cache; default the warm tier cached, the rest O_DIRECT (--opt-direct) | llm mistrallarge4 |
| `NS_ML4_SPLITREAD` | 4 | Pieces an expert matrix is read in at once, each its own request to the drive (--opt-splitread) | llm mistrallarge4 |
| `NS_ML4_READERS` | 32 | Threads of the mistrallarge4 reader pool that read expert pieces from the file (--opt-readers) | llm mistrallarge4 |
| `NS_ML4_PIECE_ALIGN` | 0 | Bytes: cut an expert matrix's read pieces at multiples of this in the file (the first starts at the matrix, the last ends at it); 0: equal pieces from the matrix's start (--opt-piece-align) | llm mistrallarge4 |
| `NS_ML4_DYNAMIC` | 1 | 0: the experts stay where the load put them; by default decode keeps each layer's most recently used in VRAM, the next in pinned memory (--opt-dynamic) | llm mistrallarge4 |
| `NS_ML4_FREE` | 2 | VRAM places a layer keeps empty for experts coming in (decode) | llm mistrallarge4 |
| `NS_ML4_LANE` | 1 | The copy lane (0, 1, 2 = alternating) pinned and file-read experts are copied into VRAM on | llm mistrallarge4 |
| `NS_ML4_EXTRA` | 1 | 0: the prompt arena stays while decoding (by default its VRAM becomes empty expert places between prompts) | llm mistrallarge4 |
| `NS_ML4_EXTRA_GIB` | 0 | Decode: up to this much VRAM beyond the prompt arena's becomes empty expert places (spread over the layers), as long as each card keeps 1.75 GiB free (--opt-extra-gib) | llm mistrallarge4 |
| `NS_ML4_ATTEND` | GEMMs | `direct`: mistrallarge4 decode attention in the plain one-kernel form (each head re-reads the cache: ~2.5 ms a layer at 2K positions); by default the prompt path's GEMMs a row at a time | llm mistrallarge4 |
| `NS_ML4_COLD_SKIP` | 0 (never) | APPROXIMATE: mistrallarge4 decode leaves out a routed expert in neither VRAM nor pinned memory whose routing weight (over the 4) is under this - 0.2: tg +19-23%, 98.05% top-1 agreement; 0.3: tg 3.7x, 96.29% | llm mistrallarge4 |
| `NS_ML4_COLD_RENORM` | 0 | 1: with NS_ML4_COLD_SKIP, the kept experts' weights scaled up by the left-out share (worse: 96.68% against 98.05% at 0.2) | llm mistrallarge4 |
| `NS_ML4_COLD_SKIP_PROMPT` | 0 (never) | APPROXIMATE: mistrallarge4 prompt passes leave out a routed expert in neither VRAM nor pinned memory that at most NS_ML4_COLD_SKIP_PROMPT_MAX of the pass's tokens picked, each with a routing weight under this (a short prompt otherwise reads ~65% of every layer's experts) | llm mistrallarge4 |
| `NS_ML4_COLD_SKIP_PROMPT_MAX` | 8 | with NS_ML4_COLD_SKIP_PROMPT: the most tokens of a pass an expert left out may have | llm mistrallarge4 |
| `NS_ML4_AHEAD` | 4 | Decode: the next layer's routing guessed on the card (its norm and router on this layer's residual) and its best K guessed experts that are in the file read ahead as guesses: the reader pool's second queue, NS_ML4_AHEAD_QD pieces deep, wanted reads first; the next layer promotes the ones it wants and drops the rest unread. 0 = none, at most 12. hardac1 prose tg 1.47 -> 1.66 at 4 (2: 1.63, 6: 1.64, 8: 1.61), exact (--opt-ahead) | llm mistrallarge4 |
| `NS_ML4_AHEAD_CONF` | 0 | With NS_ML4_AHEAD: read ahead only guessed experts whose guessed routing weight (over the layer's 4 picks) is at least this (--opt-ahead-conf) | llm mistrallarge4 |
| `NS_ML4_AHEAD_MARGIN` | 0 | With NS_ML4_AHEAD: read ahead only a guessed expert whose weight leads the next guessed pick's by at least this (--opt-ahead-margin) | llm mistrallarge4 |
| `NS_ML4_AHEAD_AUTO` | 0 | With NS_ML4_AHEAD: read-ahead pauses for 16 tokens when under this percent of a window of 128 guessed experts was used by its layer; 0: never (75 cost K 3 conf 0.2 tg 1.61 -> 1.52: it paused needlessly now that unwanted guesses are dropped unread) (--opt-ahead-auto) | llm mistrallarge4 |
| `NS_ML4_AHEAD_SRC` | res | With NS_ML4_AHEAD: `sh`: the guess from this layer's residual plus its shared expert's output (a second router round trip after the shared expert), not the residual alone (--opt-ahead-src) | llm mistrallarge4 |
| `NS_ML4_AHEAD_DEFER` | 0 | With NS_ML4_AHEAD: 1: a layer's guesses wait until its own reads are in (K 2: tg 1.60 against 1.63 at once); 0: queued at once (--opt-ahead-defer) | llm mistrallarge4 |
| `NS_ML4_AHEAD_QD` | 4 | With NS_ML4_AHEAD: guessed pieces in flight at most, in the reader pool's second queue (wanted reads always go first; a guess the layer then wants moves to the front, one it does not want is dropped unread); 0: no limit (--opt-ahead-qd) | llm mistrallarge4 |
| `NS_ML4_AHEAD_DRY` | 0 | Measurement: 1 with NS_ML4_AHEAD makes the guesses (for NS_ML4_AHEAD_LOG) but reads nothing | llm mistrallarge4 |
| `NS_ML4_AHEAD_LOG` | off | Measurement: FILE gets a line per guess / pick of every one-token layer (`res`: the guess from the layer before, `prev`: the previous token's picks, `cur`: this token's picks; layer rank expert weight in-the-file picked) | llm mistrallarge4 |
| `NS_ML4_PIECE_COPY` | 1 | A file-read expert's pieces are copied into VRAM each as it lands, so the copy runs beside the drive and the products wait only for the last piece's copy (hardac1 prose tg 1.37 -> 1.46, exact); 0: the whole expert after its last piece (--opt-piece-copy) | llm mistrallarge4 |
| `NS_ML4_DSA` | 1 | 0: every row attends to all its positions (the indexer's keys are still kept); default: past the file's top_k (2048) positions the indexer's selection, as llama.cpp (--opt-dsa) | llm mistrallarge4 |
| `NS_ML4_FUSE` | 1 | 0: decode's shared expert and layer 0's FFN as the plain launches; default with the silo: gate and up in one launch over one quantized input, SwiGLU with its own quantization (the plain launches' numbers bit for bit) (--opt-fuse) | llm mistrallarge4 |
| `NS_ML4_SILO_ROUTE` | 1 | 0: the router's logits read back and routed on the host; default with the silo: routed on the card, a sub-group a row, the picks read back (--opt-silo-route) | llm mistrallarge4 |
| `NS_ML4_PIPE` | 1 | 0: a long prompt on two cards goes chunk after chunk, not the two cards on neighbouring chunks at once | llm mistrallarge4 |
| `NS_ML4_PROFILE_PROMPTS` | 0 | 1: prompt passes count toward the expert profile (NS_EXPERT_PROFILE) too, not only decode's requests | llm mistrallarge4 |
| `NS_ML4_FORCE` | unset | Debug: a reference dump directory; each layer's output of a wide pass replaced by the dump's `l_out-N` (exactness per layer) | llm mistrallarge4 |
| `NS_ML4_FILE` | unset | The model's first shard: `cargo test -p nextsycl-llm-mistrallarge4` checks it against the description and prints the types by role | llm mistrallarge4 (test) |

### qwen4

Qwen4-35B-A3B (`llm/qwen4`, its kernels `kernels/llm/qwen4`; docs/ports/qwen4-35b-a3b.md).

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `NS_Q4_CHUNK` | 2048 | The qwen4 engine's prompt pass rows (the arena is ~0.3 MB a row + 0.4 GiB; at most 8192) (--opt-chunk) | llm qwen4 |
| `NS_Q4_KV` | auto | Where a qwen4 session's K / V rows live: `dev` (VRAM), `host` (pinned host memory the kernels read in place: QSA reads ~2 K cells a token), `auto` (VRAM when the cache fits beside the weights, the arena and the spare, else host) (--opt-kv) | llm qwen4 |
| `NS_Q4_SPARE_GIB` | 1.9 | VRAM the qwen4 engine keeps free beside the weights, the arena and a device KV cache (never below 1.6: a VRAM spill hangs the box) (--opt-vram-gib) | llm qwen4 |
| `NS_Q4_PLE_PREFETCH` | 1 | 0: a decode pass's engram rows read one after another, not asked for together first (fadvise WILLNEED) | llm qwen4 |
| `NS_Q4_EXACT` | 0 | 1: every qwen4 product in float32 (the weights expanded to float32, no half or 8-bit activation rounding): the parity check's gold path (llama.cpp on the F32-expanded file: cosine 1.000000 on the short prompt), slow | llm qwen4 |
| `NS_Q4_IDX_ROUND` | 1 | The QSA indexer's inputs rounded as llama.cpp's are: the block input to bfloat16 before the BF16 indexer projections, the raw keys to half before pooling (its index cache), so near-tied pools are picked as the reference picks them; 0: float32 | llm qwen4 |
| `NS_Q4_SATTN_PART` | 64 | The qwen4 silo's split decode attention (passes of up to 8 rows): cells a work-group takes of a row's ~2 K selected cells, the parts merged after; 0: the engine's plain kernel (a work-group a key head). The B65 decodes ~5% faster at 128 (another merge order: its long-prompt check differs from token 12, a near tie); the B70 is fastest at 64 | llm qwen4 (silo) |
| `NS_Q4_SILO_EXPERTS` | 1 | 0: a qwen4 decode row's routed experts as 24 shared products launched from the host (the router's ids read back each layer), not the silo's 3 launches that find the experts by the ids on the card | llm qwen4 (silo) |
| `NS_Q4_KV_TIERS` | 1 | A host-resident qwen4 cache keeps its first cells in VRAM where they fit (two tiers, read by the silo's attention); 0: all of it in pinned host memory | llm qwen4 (silo) |
| `NS_Q4_KV_RESERVE_GIB` | 1.0 | VRAM the two-tier cache leaves beside the spare at least (for another session); more when the load's plan (the server's `--ctx` list) still has a session to make that needs more - its states, room for wide verify passes, pooled keys and K / V + 128 MiB - so the server's 32K session beside the 1M one keeps its K / V in VRAM | llm qwen4 (silo) |
| `NS_Q4_GMOE` | 1 | A qwen4 prompt pass's routed experts grouped by expert and run as the silo's XMX tiles (one launch a projection, the weights decoded in local memory); 0: an expansion to half + a half GEMM an expert (256 a layer) | llm qwen4 (silo) |
| `NS_Q4_SILO_ROUTE` | 1 | The qwen4 router (softmax top 8 of 256) as the silo's kernel, a sub-group a row (the same ids and weights bit for bit); 0: the engine's, one work-item a row (~0.25 ms a decode layer) | llm qwen4 (silo) |
| `NS_Q4_XATTN` | 1 | A qwen4 prompt pass's QSA attention on XMX (the silo's: the 8 query heads of a key head as the DPAS rows, Q and P as hi + lo halves); 0: the vector kernel | llm qwen4 (silo) |
| `NS_Q4_XATTN_RB` | 1 | The qwen4 silo's XMX prompt attention a block of 4 consecutive rows a work-group over the union of their selected pools (each cell's K / V read once for the 4 rows, a cell a row did not pick masked; the one-row kernel's result to float rounding); 0: a row a work-group (the B65's long-prompt check parts from it at token 12, a near tie) | llm qwen4 (silo) |
| `NS_Q4_XATTN_RB_ROWS` | 8 | 4 = the older 4-row blocks. 8 (default since 2026-12-06): the qwen4 silo's row-blocked XMX prompt attention takes 8 rows a block (32 sub-groups, the union of 8 rows' pools: 1.4x fewer cell reads a row); B70 pp +7% at 8K / 32K, the long check a little closer to llama.cpp, but the greedy ids part from 4 rows' at token 14 (a near tie) | llm qwen4 (silo) |
| `NS_Q4_PMOE_NT` | 64 | 128: the qwen4 silo's grouped prompt experts take 128 output columns a work-group (8 sub-groups) instead of 64; the same numbers, B70 pp +0-2% | llm qwen4 (silo) |
| `NS_Q4_XATTN_CH` | 32 | Cells a chunk of the qwen4 silo's XMX prompt attention (16, 32 or 64) | llm qwen4 (silo) |
| `NS_Q4_GRAPHS` | 1 | qwen4 decode passes from the first complete pool (`NS_Q4_GRAPHS_FROM`; no drafts, no profile) recorded once as SYCL graphs a session and 4,096 positions, replayed (positions read from the card: the eager pass's numbers bit for bit); 0: kernel by kernel (--opt-graphs) | llm qwen4 (silo) |
| `NS_Q4_MTP` | 0 | 1: the qwen4 file's MTP block (blk.40) loaded; every step from the first pool on (position 3) drafts and verifies the drafts in one pass of drafts + 1 rows (DeltaNet snapshots roll back a rejected draft; the tokens are those without drafts: a verify row reads exactly what a one-row pass at its position reads, below the indexer's first 512 pools too) (--opt-mtp) | llm qwen4 (silo) |
| `NS_Q4_MTP_GRAPHS` | 1 | With `NS_Q4_MTP=1` (or `NS_Q4_DFLASH`) and `NS_Q4_GRAPHS` on: the draft passes (their greedy tokens found on the card) and the verify pass recorded as SYCL graphs a session and 4,096 positions, replayed (the eager passes' numbers bit for bit), from the first complete pool on (`NS_Q4_GRAPHS_FROM`); 0: always kernel by kernel | llm qwen4 (silo) |
| `NS_Q4_MTP_FROM` | 0 | With `NS_Q4_MTP=1`: no drafts before this position (2048 = round 5's start, where the verify rows' selection size was first fixed) | llm qwen4 |
| `NS_Q4_VISION` | an `mmproj*.gguf` beside the model or in its folder's parent | the vision tower's file (Unsloth's mmproj-F16 / BF16 / F32, Qwen3-VL's ViT and merger to the trunk's 2,048: pictures in chat); 0: none (the model reads no pictures); not beside `NS_Q4_DFLASH` (--opt-vision) | llm qwen4 |
| `NS_Q4_IMAGE_TOKENS` | 4096 | The most prompt positions a picture takes (a position: a merged 2 x 2 unit of 16-pixel patches, 1,024 pixels; larger pictures are scaled down to fit, smaller than 64 positions up to 64); also bounded by the prompt arena (the tower runs in it) (--opt-image-tokens) | llm qwen4 |
| `NS_Q4_VISION_IDLE_S` | 300 | The vision tower's weights (0.9 GiB, half) go on the card with the first picture and off it after this many seconds with no picture; 0: off right after each picture's encode (each picture then reads the file and uploads a layer at a time through the prompt arena); they also leave at once when a session is made (the room first) and are not loaded when the card would be left under 1.5 GiB. The picture's rows are kept on the host with the picture (8 pictures), so a turn the prompt cache holds needs no tower | llm qwen4 |
| `NS_Q4_VISION_DUMP` | unset | PREFIX: a picture's patches, the stream after the embedding and after blocks 0, 13 and 26, and its rows written as raw float32 to PREFIX.patches.f32, .embed.f32, .blk0.f32, .blk13.f32, .blk26.f32 and .rows.f32 (a check against llama.cpp's mtmd and a torch run: reference/qwen4/q4-vis-ref.sh, vit-ref.py) | llm qwen4 |
| `NS_Q4_MTP_DRAFTS` | 1 | With `NS_Q4_MTP=1`: drafts a step, 1 to 3 - draft i + 1 from draft i and the drafter's own output streams (llama.cpp's graph_mtp chain), all verified in one pass of drafts + 1 rows, rolled back to the rows kept (the same tokens); `NS_Q4_MTP_STOP` ends a chain early. 4 to 7 are exact since round 11 (a pass of 5+ rows took a kept cell's indexer ring slot; the rollback now puts it back) but never paid | llm qwen4 (silo) |
| `NS_Q4_MTP_STOP` | 0,0.8,0 | `P,Q[,S]`, with `NS_Q4_MTP_DRAFTS` > 1: a guess after the first is verified while the drafter's probability p (the silo argmax's second output) is >= P and the running product of (0.25 + 0.75 p) over the chain is >= Q; the first that fails is dropped and the chain ends; the chain goes on past a guess only when it passes too. The first guess is verified when p >= S (else the step is a one-row pass). `0,0,0` = every guess (before 2026-12-10). The tokens are the same either way (--opt-mtp-stop) | llm qwen4 (silo) |
| `NS_Q4_MTP_VOCAB` | 65536 | With `NS_Q4_MTP=1`: the drafter's head on token ids below N (the BPE ranks) and the control tokens (65,812 of 248,320 rows: two products over the stored head, no copy); 0: the whole head. Only the drafts change (the verify pass's head is whole): the tokens are the same. A session whose tokens fall outside the part (`NS_Q4_MTP_VOCAB_FALLBACK`: Chinese, Russian...) drafts with the whole head. Default since round 7: B70 tg +1-3.5% on English text and code, Chinese and Russian as before (round 6's part without the fallback took a Chinese chat from tg 98 to 81) | llm qwen4 |
| `NS_Q4_MTP_GATE` | 0 | With `NS_Q4_MTP_DRAFTS` > 1 and no `NS_Q4_MTP_STOP`: a draft chain goes on past a guess only when the drafter gave it at least this probability, the guess itself always verified (the round 6 switch; `NS_Q4_MTP_STOP` replaces it) | llm qwen4 (silo) |
| `NS_Q4_MTP_VOCAB_CJK` | 0 | With `NS_Q4_MTP_VOCAB`: the drafter's head part also takes the first L ids of the vocabulary's CJK block (found at load from the tokens: ~95,700 in Qwen4's), a third product over the stored head | llm qwen4 |
| `NS_Q4_MTP_VOCAB_FALLBACK` | 0.1 | With a part head (`NS_Q4_MTP_VOCAB`): a session whose committed tokens (prompt and generated) are more than this fraction outside the part drafts with the whole head (a language the part lacks) | llm qwen4 |
| `NS_Q4_MTP_PIPE` | 1 | With graphed MTP passes: a step's positions written once, the pending token's embedding and engram rows put on the card while the draft runs (the verify pass gathers only the guess's), the fixed buffers' inputs copied without a wait in queue order, and with a greedy sampler each verify row's token found on the card (8 bytes a row read, not 1 MB of logits); 0: each pass writes all its inputs and waits, the logits read | llm qwen4 |
| `NS_Q4_DRAFT_DEBUG` | unset | Set: each qwen4 drafting step's guesses, the drafter's probabilities of all the guesses made (kept or not) and the model's tokens on stderr (a check of a drafter; the calibration of `NS_Q4_MTP_STOP`) | llm qwen4 |
| `NS_Q4_MTP_PROF` | unset | Set: a drafting step's parts timed on the host (draft inputs, draft to its read, verify inputs, verify to the logits' read, sampling, rollback, the whole step), the means in a report line | llm qwen4 |
| `NS_Q4_GRAPHS_FROM` | 0 | qwen4 decode / draft / verify passes are recorded as graphs from this position on (0: from the first complete pool, position 3 - a recorded pass's selection size is the indexer's 512 pools, each row reading its own share: the eager numbers below 2,048 tokens too); 2048 = round 6 | llm qwen4 (silo) |
| `NS_Q4_DFLASH` | unset | A DFlash2 drafter file (RadixArk/Qwen4-35B-A3B-Dflash2 as GGUF, e.g. dzannotti/Qwen4-35B-A3B-DFlash2-GGUF's Q8_0): 7 guesses a step from the pending token and 7 mask tokens, read from the target's streams after layers 19 / 23 / 27 / 31 / 35, verified in one pass of guesses + 1 rows (the tokens are those without drafts); replaces the MTP drafts | llm qwen4 (silo) |
| `NS_Q4_DFLASH_DRAFTS` | 7 | With `NS_Q4_DFLASH`: guesses verified a step (1-7; the block is 8 rows either way) | llm qwen4 |
| `NS_Q4_DFLASH_CAUSAL` | 0 | With `NS_Q4_DFLASH`: 1 = a block row attends to the block's rows up to its own only; 0: to all 8 (Strata's DFlash2) | llm qwen4 |
| `NS_Q4_IDX_TILED` | 1 | A qwen4 prompt pass's indexer pool scores as the silo's blocked kernel (a work-group a tile of 64 rows x 64 pools, the queries and keys staged in local memory; the engine's scores bit for bit, 14x faster at 32K); 0: the engine's kernel (a work-item a row and pool) | llm qwen4 (silo) |
| `NS_Q4_IDX_VERIFY` | unset | Set: each blocked indexer score launch is followed by the engine's kernel and the scores compared bit for bit (a line a launch; a check, slow) | llm qwen4 (silo) |
| `NS_Q4_TOPK` | 1 | The qwen4 indexer's top 512 pools as the silo's kernel (three digits of 11 / 11 / 10 bits, the bins found by a work-group scan, the first digit's keys kept in local memory; the shared kernel's selection exactly); 0: the shared ns_topk | llm qwen4 (silo) |
| `NS_Q4_TOPK_VERIFY` | unset | Set: each silo top-k is followed by the shared kernel and the selections compared (a line a launch; a check, slow) | llm qwen4 (silo) |
| `NS_Q4_SEL_STATS` | unset | Set: each qwen4 prompt pass's indexer selection measured - the distinct pools blocks of 4 / 8 / 16 consecutive rows select together (a line a launch; a measurement for a row-blocked attention) | llm qwen4 |
| `NS_Q4_FUSE` | 1 | qwen4 decode passes (up to 8 rows: decode, MTP verify) through the silo's fused kernels: the Q8_0 products that share an input in one launch, each activation quantized once in the kernel that makes it, the residual update with the next stream norm, the FFN's tail in one kernel, gate + up experts in one launch (~2,300 launches a token -> ~1,300; the plain launches' numbers bit for bit); 0: the plain launches | llm qwen4 (silo) |
| `NS_Q4_KV_STAGE_MIB` | 256 | A two-tier qwen4 session's VRAM stage for a prompt pass's host-tier cells, MiB (taken from the VRAM tier's room: 8 KiB a pool of 4 cells): before each row group's row-blocked attention, the union of the group's picked pools that live in pinned host memory (and its own incomplete pools) is copied there once by a copy-only kernel, and the attention reads those cells from VRAM - the same halves, the same numbers bit for bit (a pool past the stage's room is read from the host as before; 256 MiB = 32,768 pools held every row group's union but one of 6,171 at 484K, and costs the VRAM tier ~12K cells); 0: off, every 8-row block reads its host cells over PCIe | llm qwen4 (silo) |
| `NS_Q4_KV_HOST_COPY` | 1 | A qwen4 prompt pass's rows for a pinned-host K / V tier stored into VRAM first (laid out as the tier) and copied over a key head at a time; the store kernel's 2-byte writes straight into host memory ran at ~0.1 GB/s (4-6 s of every 16 passes past the VRAM tier at 224K). The same halves; 0: the direct store |
| `NS_Q4_PROFILE_SPAN` | 0 | With `NS_Q4_PROFILE=gpu`: prompt passes (> 8 rows) kept apart by position in buckets of N cells, a profile line each (how each part grows along a long prompt) | llm qwen4 |
| `NS_Q4_KV_DEV_CELLS` | all that fit | At most this many cells in the VRAM tier (with NS_Q4_KV=host: the two tiers forced, a check of them on a short prompt) | llm qwen4 (silo) |
| `NS_Q4_PROFILE` | 0 | 1: each part of a qwen4 pass timed with a sync around it (slower); the totals by part in the report lines; `host`: no syncs, a decode pass's host queueing time against its whole time; `gpu` (with `NS_PROFILE=gpu`, the queue's timestamps): each part between device stamps, no syncs, the means a pass by kind (main pass, MTP draft, the MTP block's rows) and rows - the passes run eager | llm qwen4 |
| `NS_Q4_MOE_STATS` | unset | Set: each few-row qwen4 pass's routed experts read back a layer (a sync; no graphs) and counted - row-expert pairs against distinct experts by the pass's rows, in a report line (the measurement for `NS_Q4_MOE_UNION`) | llm qwen4 (silo) |
| `NS_Q4_SATTN_HEADS` | 2 | The qwen4 silo's split decode attention: query heads a sub-group (8, 4, 2, 1). With the key head's 8 in one sub-group (the kernel before 2026-12-10) its queries and sums are 128 floats a lane; 2 spreads them over 4 sub-groups a cell stride. Each head's sums are computed as before (the same bits); B70 8K: a decode row's attention 1.78 -> 0.40 ms, no-MTP tg 72.9 -> 82.3 (--opt-sattn-heads) | llm qwen4 (silo) |
| `NS_Q4_Q6_PAIR` | 1 | The qwen4 silo's decode experts' Q6_K down projection (rows of 512) two rows a sub-group: the one-row kernel left half its lanes idle on 2-block rows; the same sums. 0: one row a sub-group | llm qwen4 (silo) |
| `NS_Q4_MOE_UNION` | 0 | 1: a qwen4 verify pass's routed experts over the union of its rows' experts (a table of the distinct experts made on the card, each expert's weights decoded once for every row that picked it; the per-row kernels' sums bit for bit). Slower: B70 3 drafts tg chat 122.4 -> 111.3, code 164.3 -> 149.8, 8K 141.1 -> 128.2 (a verify pass's routed experts 3.5 -> 5.0 ms at 2 rows: the repeated experts' second reads already hit the cache, and a work-group now does a row's columns one after another) (--opt-moe-union) | llm qwen4 (silo) |
| `NS_Q4N` | 1 | A Basalt pack of Qwen4-35B-A3B (`.basalt`, docs/ports/qwen4-nvfp4.md): its products straight from the stored codes on the matrix unit (its own silo, kernels/llm/qwen4nvfp4); 0 (also `NS_SILO=0`): the plain path - every matrix expanded to half (float32 with `NS_Q4_EXACT=1`) and multiplied by the shared GEMMs, slow, the check (`--opt-nvfp4-silo`) | llm qwen4 (a pack) |
| `NS_Q4N_PHC` | 1 | With `NS_Q4N`: a prompt pass's hyper-connections fused (the residual update, the norm and its conversion one launch; the gates applied where the up product makes them); 0: step by step, as the engine's GGUF path (the check; pp -14 to -24% on the B70) | llm qwen4 (a pack) |
| `NS_Q4N_A8` | 0 | With `NS_Q4N`: 1 = a prompt pass's int8-row products (attention, DeltaNet, shared experts) with int8 activations, a scale every 256 inputs of a row, instead of half ones: pp +4 to 5% on the B70, further from the original on the prompt path (KLD +0.0020 ± 0.0008, top-1 -0.23 ± 0.09 points on 44,413 rows) | llm qwen4 (a pack) |
| `NS_Q4N_HASH` | unset | Set: `nextsycl llm kernels PACK` prints a hash of each checked matrix's float32 values, which reference/qwen4nvfp4/decode.py computes from the file on its own | llm kernels |
| `NS_Q4N_LAYERS` | 4 | The layers `nextsycl llm kernels PACK` loads and times its products over (more: colder caches) | llm kernels |
| `NS_Q4N_TIMES` | 1 | 0: `nextsycl llm kernels PACK` checks only, no timings | llm kernels |
| `NS_Q4_IDX_TILED2` | 1 | A qwen4 prompt pass's blocked indexer scores (`NS_Q4_IDX_TILED`) with the query values in registers, taken by sub-group broadcasts, instead of local memory (B70 224K prompt: the scores 8.2 -> 4.0 s); the same scores bit for bit. 0: the local-memory kernel | llm qwen4 (silo) |
| `NS_Q4_IDX_DEC` | 4 | A qwen4 few-row pass's (decode, MTP verify) indexer pool scores: 4 the silo's kernel that stages its pools' keys in local memory in whole lines and takes the query values from registers by sub-group broadcasts (B70 484K: a decode pass's scores 3.6 -> ~0.65 ms, a 4-row verify pass's 7.0 -> 0.84), 3 the keys staged, 2 several pools a work-item reading the queries from local memory, 1 the one-pool kernel; all the same scores bit for bit (`NS_Q4_IDX_VERIFY` with eager passes compares them) | llm qwen4 (silo) |
| `NS_Q4_IDX_DEC_P` | 0 | Pools a work-item of `NS_Q4_IDX_DEC` 2-4 (1, 2, 4, 8; 0: the kernel's default - 1 for 4, by the rows for 2 and 3; more sums a lane spill) | llm qwen4 (silo) |
| `NS_Q4_TOPK_DEC` | 1 | A qwen4 few-row pass's indexer top-k over many work-groups (the first digit's histogram and the share of keys above / in its bin by many, the last digits over the candidates and the sort into position order by one a row); 0: one work-group a row. The same selection (`NS_Q4_TOPK_VERIFY` compares it) | llm qwen4 (silo) |
| `NS_Q4_TOPK_DEC_MIN` | 8192 | Pools (4 positions each) from which `NS_Q4_TOPK_DEC`'s kernel runs; below, the one work-group kernel (the same selection) | llm qwen4 (silo) |
| `NS_Q4_KV_DCACHE` | 1 | A two-tier qwen4 session's few-row passes (decode, MTP verify) keep each main QSA layer's recently picked host-tier pools in VRAM - a share of the stage's slots each (`NS_Q4_KV_STAGE_MIB`; the stage serves prompt passes, which leave the cache to be cleared) - so only pools new to the layer come over PCIe, by a copy-only kernel; the attention reads a cached pool's cells from its slot: the same halves, bit for bit. 0: every host cell read over PCIe | llm qwen4 (silo) |
| `NS_Q4_PICK_STATS` | unset | Set: each few-row qwen4 pass's indexer picks read back a layer (no graphs): how many rows back the layer last picked each host-tier pool, and how many host pools the last W rows picked (a report line; the measurement behind `NS_Q4_KV_DCACHE`) | llm qwen4 |
| `NS_Q4_ECHO` | 1 | With `NS_Q4_MTP=1` (not with `NS_Q4_DFLASH`): copy drafts - the decoder indexes its conversation (the server's prompt and committed tokens: a bigram index, 4 bytes a token) and each drafting step builds the echo's chain of guesses (each earlier place of the last pair votes for the token after it by the square of its match's length, the latest 64 places); the planner verifies that chain instead of the drafter's when its expected tokens a millisecond (each guess's chance by its match length and share, a pass's time from a cost table scaled by the copy steps' measured ratio) beat the drafter's measured tokens a step / step time by 40% (15% once the echo has been right 16+ times in the conversation and as often as it claimed): the table scaled by the card's measured speed (drafter steps until copy steps are measured; steps that recorded a graph left out), the chances scaled by the echo's record in the conversation (every step's chain against the committed tokens), the first guess at least 0.8 likely, a chain at most 4 guesses + 2 for each right one so far, a size whose verify graph is not yet recorded for these positions charged 30% more. The same tokens either way (draw-and-match at a temperature, as the drafter's). 0 off (--opt-echo) | llm qwen4 |
| `NS_Q4_ECHO_ROWS` | 32 | With `NS_Q4_ECHO`: the most rows a copy chain's verify pass has (2..32; the chain is cut at 2-8, 10, 12, 16, 20, 24 or 32 rows: each size its own recorded graph). Past the drafter's snapshots (4 rows) a pass is "wide": the DeltaNet state before it and its scan inputs kept (a rollback scans the kept rows again), its 8-row launches run 8 rows at a time - each row's logits a one-row pass's (`nextsycl llm spec-check --rows 2..32`) | llm qwen4 |
| `NS_Q4_ECHO_FIX` | unset | N: every copy chain of at least N - 1 guesses verified at N rows (a timing aid for wide passes) | llm qwen4 |
| `NS_Q4_STEPLOG` | unset | FILE: a line a qwen4 drafting step - its position, mtp or copy, the verify pass's rows, the tokens kept, the step's wall time (ms) | llm qwen4 |
| `NS_Q4_WIDE_PROD` | 1 | A qwen4 wide verify pass's products 16 columns a launch in the silo (the shared kernels' rows copied, each column's sums the same statements): 1 the Q6_K ones (the head: B70 16 rows 2.42 -> 2.24 ms), 2 the Q8_0 ones too (no gain on DeltaNet's, a loss on the hyper-connections' 260-row matrices), 0 off (8 columns a launch) | llm qwen4 (silo) |
| `NS_Q4_MOE_UNION_W` | 16 | A qwen4 wide verify pass of at least this many rows takes its routed experts over the union of its rows' experts (entries of up to 16 slots, 4 columns a lane at a time; each slot's outputs the per-slot kernel's bit for bit): B70 16 rows 18.5 -> 18.1 ms, 32 rows 35.4 -> 31.0 (16 columns a lane at once spilled: 29.4 / 45.6). 1: from 9 rows; 0 off | llm qwen4 (silo) |
| `NS_Q4_WIDE_VERIFY` | unset | Set (graphs off): each eager wide qwen4 pass runs its wide products and union experts twice, the second time the 8-column / per-slot kernels', and reports how many outputs differ (a check: 0) | llm qwen4 (silo) |

## Tests and checks

Inputs of the checks and unit tests that need files outside the repository (unset: the test is skipped), and the parity tools.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `KV_GATE_BIN` | /app/nextsycl | tooling/kv-gate.sh: the program the KV-quantization gate runs (docs/kv-quant.md) | tooling/kv-gate.sh |
| `KV_GATE_REUSE` | 0 | tooling/kv-gate.sh: 1 keeps an earlier exact run's dumps and greedy record (out/gate-CARD/) instead of making them again | tooling/kv-gate.sh |
| `KV_GATE_TEXT` | (the docs) | tooling/kv-gate.sh: the held-out text's file prefix in prompts/ (`code-`: the repository's source code, the low-entropy text) | tooling/kv-gate.sh |
| `KV_GATE_LENS` | 4096 32768 131072 | tooling/kv-gate.sh: the context lengths the gate scores 256 held-out tokens after (prompts/p<N>.ids, s<N>.ids) | tooling/kv-gate.sh |
| `KVSIM_CENTER` | unset | crates/kvquant's kvsim example: keys and values less their mean over the first N rows before quantizing (an exact transform for attention; a measurement) | crates/kvquant/examples/kvsim.rs |
| `KVSIM_STEP` | 41 | crates/kvquant's kvsim2 example: every Nth row of the pass attends (the sample of rows the KL and the output error are averaged over; a measurement) | crates/kvquant/examples/kvsim2.rs |
| `NS_L3_REF_LLAMA` | ~/src/llama.cpp-ling | reference/ling3/l3-dump.sh: the llama.cpp checkout the ling3 reference is built in and run from | reference/ling3/l3-dump.sh |
| `NS_L3_REF_MODEL` | the IQ1_M's first shard on hardac1 | reference/ling3/l3-dump.sh: the model file the reference reads | reference/ling3/l3-dump.sh |
| `NS_L3_REF_MEM` | 28g | reference/ling3/l3-dump.sh: the reference container's memory cap | reference/ling3/l3-dump.sh |
| `NS_L3_REF_THREADS` | 16 | reference/ling3/l3-dump.sh: the reference's CPU threads | reference/ling3/l3-dump.sh |
| `NS_NC_REF_LLAMA` | /var/mnt/4TBSSD/nemochonk-work/llama.cpp-nc | reference/nemochonk/nc-dump.sh: the llama.cpp checkout (PR 35025's head) the nemochonk reference is built in and run from | reference/nemochonk/nc-dump.sh |
| `NS_NC_REF_MODEL` | the aimlapi Q4_K_M's first part on hardac1 | reference/nemochonk/nc-dump.sh: the model file the reference reads | reference/nemochonk/nc-dump.sh |
| `NS_NC_FILE` | unset: the test is skipped | the first shard of a NemoChonk GGUF (its vocabulary): with `NS_NC_VISION` and `NS_NC_VISION_PICS`, `the_tower_on_a_gpu` (`cargo test -p nextsycl-llm-nemochonk`) | test nemochonk |
| `NS_NC_VISION_PICS` | unset: the test is skipped | pictures (comma-separated) for `the_tower_on_a_gpu`: the nemochonk vision tower alone on a GPU, each picture's rows made cold and warm (the time to encode) | test nemochonk |
| `NS_NC_VISION_GPU` | 0 | the GPU `the_tower_on_a_gpu` runs on | test nemochonk |
| `NS_NC_VISION_REF` | unset | reference/nemochonk/vis-ref.py's output prefixes of the same pictures (comma-separated, one a picture: OUT_PREFIX.K): `the_tower_on_a_gpu` checks the span against it and prints the pixels' error and the rows' cosine (from its pixels and from ours; whole, and per unit the least and the mean) | test nemochonk |
| `NS_NC_REF_MEM` | 28g | reference/nemochonk/nc-dump.sh: the reference container's memory cap | reference/nemochonk/nc-dump.sh |
| `NS_NC_REF_THREADS` | 16 | reference/nemochonk/nc-dump.sh: the reference's CPU threads | reference/nemochonk/nc-dump.sh |
| `NS_NC_REF_ARGS` | none | reference/nemochonk/nc-dump.sh: more llama.cpp arguments | reference/nemochonk/nc-dump.sh |
| `NS_Q4_REF_LLAMA` | ~/src/llama.cpp-ling | reference/qwen4/q4-dump.sh: the llama.cpp checkout the qwen4 reference is built in | reference/qwen4/q4-dump.sh |
| `NS_Q4_REF_MODEL` | the UD-Q4_K_XL's first shard on hardac1 | reference/qwen4/q4-dump.sh: the model file the reference reads | reference/qwen4/q4-dump.sh |
| `NS_Q4_REF_MEM` | 20g | reference/qwen4/q4-dump.sh: the reference container's memory cap | reference/qwen4/q4-dump.sh |
| `NS_Q4_REF_THREADS` | 16 | reference/qwen4/q4-dump.sh: the reference's CPU threads | reference/qwen4/q4-dump.sh |
| `NS_QIL_LOG` | off | 1: each denoising step's time on stderr | image qwen-image-layered |
| `NS_QIL_INT8` | 0 (the Q8_0 card: all) | the DiT's block matrices in int8 ConvRot (each rotated by the 256 x 256 Hadamard matrix along its inputs and quantized per row at load, the activations per row on the fly: the card's int8 rate): `0` none (as stored: Q8_0 / bf16), `1` / `all` every one, or a comma list of `qkv`, `out`, `mlp` and `txt` (the text stream's too; without it the image stream's only). docs/ports/qwen-image-layered.md, Speed (--opt-int8) | image qwen-image-layered |
| `NS_QIL_SILO_SAGE` | 1 | the joint attention on the engine's silo (`dist/silo/libnextsycl-qwenimagelayered.so`: SageAttention with its own preparation passes over the float32 q / k / v and its own kernel writing bfloat16), when the silo is built; `0`: the shared kernels' attention | image qwen-image-layered |
| `NS_QIL_SAGE_TLA` | 1 | the silo's SageAttention kernel: its own (`libnextsycl-qwenimagelayered-tla.so`, `kernels/image/qwenimagelayered/silo/tla`: ARK's with the scale folded into the exponent, bfloat16 written by the kernel), when built; `0`: ARK's from `libnextsycl-flash.so` and a pass writing bfloat16. Equally close to the shared form; the own one 2.6 % faster a step (docs/ports/qwen-image-layered.md, Speed) | image qwen-image-layered |
| `NS_QIL_SAGE_MIN_S` | 8192 | the shortest joint sequence the silo's attention takes (as the shared kernels' NSD_SAGE_MIN_S: shorter ones keep the shared half attention) | image qwen-image-layered |
| `NS_QIL_SILO_PROFILE` | off | 1: the silo's attention drains the queue after each phase and prints preparation / kernel / result milliseconds every 60 calls | image qwen-image-layered |
| `NS_QIL_CAPTION_PARK` | 1 | auto-caption: the transformer's last blocks are parked in host memory (as many as the captioner needs room for) and copied back after; `0`: the whole transformer freed and loaded again from its file | image qwen-image-layered |
| `QIL_SAVE`, `QIL_AGAINST` | none | qilcheck dit: keep this run's predictions and latents per step in DIR (raw float32); report this run against such a run (int8 against bf16) besides the reference | image qwen-image-layered (qilcheck) |
| `QIL_PROF` | off | qilcheck bench: waits around every op group of the blocks and prints each group's seconds and share (the total is a little over the wall time) | image qwen-image-layered (qilcheck) |
| `QIL_NAN` | off | 1: after every block, report a non-finite value in a stream (blocks 0, 10, 20 .. always) | image qwen-image-layered |
| `QIL_NAN_FROM` | off | N: from block N on, report each op's non-finite count and largest value (the first op that overflows) | image qwen-image-layered |
| `QIL_GGUF` | the Q8_0 file under MODEL_DIR | qilcheck: another transformer GGUF (the Q4_K_M card's) | image qwen-image-layered (qilcheck) |
| `C3_REF` | unset | the cosmos3 engine's ignored host-side test (`cargo test -p nextsycl-video-cosmos3 -- --ignored`): a reference/cosmos3/ref.py run's dump folder (ids, positions, noise compared) | video cosmos3 (test) |
| `C3_TOK` | unset | the same test: Cosmos3-Nano's text_tokenizer/tokenizer.json | video cosmos3 (test) |
| `C3_UNIPC` | unset | the cosmos3 scheduler's ignored test: a JSON of diffusers' UniPCMultistepScheduler on random velocities (its sigmas, inputs and outputs) | video cosmos3 (test) |
| `C3_NEG` / `C3_NEG_PY` | unset | the cosmos3 prompt's ignored test: NVIDIA's negative_prompt.json and Python's json.dumps of it | video cosmos3 (test) |
| `QIL_BENCH` | 640:4:2 | qilcheck bench: SIZE:LAYERS:STEPS of random tokens through the denoiser (s/step); qilcheck gemm: SIZE:LAYERS, block 0's image products at one pass's rows and at both passes' (batched guidance) | image qwen-image-layered (qilcheck) |
| `QIL_DUMP_BLOCK` | off | qilcheck dit: keep block N's streams of the first pass for the block-0 comparison | image qwen-image-layered (qilcheck) |
| `QIL_DUMP_DIR` | none | qilcheck dit: also write the kept block's streams there as raw float32 | image qwen-image-layered (qilcheck) |
| `QIL_PIC`, `QIL_CAPTION_FILE`, `QIL_LAYERS`, `QIL_STEPS`, `QIL_RES`, `QIL_SEED`, `QIL_OUT` | -, none, 4, 50, 640, 7, /w/gen | qilcheck gen: a whole decomposition - the picture, a caption file (none or empty: the model captions), layers, steps, bucket, seed, the output directory | image qwen-image-layered (qilcheck) |
| `QIL_CAPTION_MAX` | 512 | qilcheck caption: the tokens the automatic caption may write (the pipeline's 512; fewer for a quick parity look) | image qwen-image-layered (qilcheck) |
| `QIL_CAPTION_LANG` | en | qilcheck caption: cn for the pipeline's Chinese caption prompt | image qwen-image-layered (qilcheck) |
| `QIL_CAPTION_EXACT` | 0 | qilcheck caption: 1 reads the prompt a row at a time with float32 activations (the written tokens' pass) instead of the bf16 products - the parity check against the float32 reference | image qwen-image-layered (qilcheck) |
| `QIL_CAPTION_CACHE` | off | qilcheck caption: then asks the engine twice for the same picture's caption (the second answered from the cache) | image qwen-image-layered (qilcheck) |
| `NS_CHECK_COND` | the reference's cond_latents.npy | edit-dit check: a raw float32 file of condition latents to use instead | image qwenimage21 (check) |
| `NS_CHECK_EMBEDS` | the reference's embeddings | edit-dit check: a raw float32 file of embeddings to use instead (the engine's own, to see their effect) | image qwenimage21 (check) |
| `NS_GATE_HOST` | this machine | the merge gate's GPU box, over ssh; empty or `local`: this machine, no ssh (a contributor's own card) | tooling/gate.sh |
| `NS_GATE_DIR` | src/nextsycl-gate over ssh, ~/.cache/nextsycl-gate here | the gate's build copy on that box (its own nextsycl.conf: NS_IMAGE, a registry of its own, no NS_STUDIO_MODES) - never the production checkout | tooling/gate.sh |
| `NS_GATE_LOCK` | ~/src/gpu-lock.sh (here: `none` when it is not there) | the GPU lock script the gate sources there (gpu_lock CARD WAIT MAX_HOLD / gpu_unlock); `none`: no lock | tooling/gate.sh |
| `NS_GATE_GPUS` | each engine's `gpus` (hardac1's) | the GPU indexes the gate runs on, a comma list (a contributor's box: its own) | tooling/gate.sh |
| `NS_GATE_PATHS` | - | FROM=TO[,FROM=TO]: the baselines' model paths (`run`, `mounts`: hardac1's) where they are on this box | tooling/gate.sh |
| `NS_GATE_RECORD` | 0 | 1: write the measured values into tooling/gate-baselines.json instead of comparing - under each card's id, with what it reports and the box | tooling/gate.sh |
| `NS_CHECK_LATENTS` | the reference's last latents_N.npy | vae check (HunyuanImage 2.1): a .npy of latents [h * w, 64] to decode instead | image hunyuanimage21 (check) |
| `NS_CHECK_NOISE` | the reference's noise.npy | edit-dit check: a raw float32 noise file to use instead | image qwenimage21 (check) |
| `NS_CHECK_PICTURE` | edit-pre check fails | edit-pre check: the original picture (PNG) resized and compared with the reference's | image qwenimage21 (check) |
| `NS_CHECK_PROMPT` | no ids compared | edit-te check: an edit prompt whose token ids are compared with the reference's | image qwenimage21 (check) |
| `NS_CHECK_SAVE` | off | llm check: DIR gets this engine's tensors too (<name>.f32), beside the reference's | cli (llm check) |
| `NS_CHECK_SAVE_DECODE` | unset | llm check: DIR for the last token's own pass's tensors (against the whole prompt's last rows, NS_CHECK_SAVE) | cli (llm check) |
| `NS_CHECK_SAVE_ONLY` | all | llm check with NS_CHECK_SAVE: only the tensors whose names contain one of these (comma list, e.g. `ffn_moe_logits`) | cli (llm check) |
| `NS_TAP_SAVE` | off | llm generate: DIR gets every named step of the prompt's pass (<name>.f32, the last chunk's) - two runs' folders compared offline | cli (llm generate) |
| `NS_DUMP_DIR` | ns-dump | Directory llama-ns-dump writes its float32 tensors and index.tsv to | reference/llama-dump (ns-dump.cpp, llama.cpp parity tool) |
| `NS_DUMP_RE` | the GLM layer outputs (inp_embd, attn_norm-N, l_out-N, result_output, ...) | Regex of the llama.cpp graph tensor names llama-ns-dump writes | reference/llama-dump (ns-dump.cpp, llama.cpp parity tool) |
| `NS_DUMP_PROMPT` | unset (-p) | a file whose bytes are the prompt as they are (-p and -f drop a trailing newline) | reference/llama-dump (ns-mtmd-dump.cpp, llama.cpp mtmd parity tool) |
| `NS_DUMP_GEN` | 48 | greedy tokens llama-ns-mtmd-dump generates after the prompt (next.txt) | reference/llama-dump (ns-mtmd-dump.cpp, llama.cpp mtmd parity tool) |
| `NS_DEQ_ROWS` | 4096 | rows of each tensor deq-ref writes (ggml's dequantize_row_* output, for `llm kernels` with NS_INK2_DEQ_REF) | reference/inkling2 (deq-ref.cpp, ggml parity tool) |
| `NS_MM3_CHECK_STEPS` | 3 | chunks check: flow steps a window | audio minimaxmusic3 (check) |
| `NS_TEST_H3_TOKENIZER` | test skipped | the H3 tokenizer's directory (vocab.json, merges.txt, tokenizer_config.json) for its reference-match test | video h3 (cargo test) |
| `NS_TEST_STARVECTOR_TOKENIZER` | test skipped | StarVector's tokenizer.json, for its prompt / stop tokens and decoding test | image starvector (cargo test) |
| `NS_UP_PROFILE` | unset | N: the upscalers time each layer alone (a wait before and after) and print a table against the card's peaks every N pictures (a clip's frames) | image upscale |
| `NS_UP_SYNC` | unset | 1: the upscalers wait for the card after every tile, as before (by default the tiles' work queues back to back) | image upscale |
| `NS_UP_TILE` | 200 | Real-ESRGAN's tile when a request names none; 0: the whole picture as one tile (faster for animevideov3, but further from realesrgan-ncnn-vulkan's output, whose tiles are 200) | image upscale |
| `NS_UP_CHAIN` | 1 | 0: Real-ESRGAN's dense blocks concatenate by copying (by default the convolutions write into one buffer of the block's channels, with the silo) | image upscale |
| `NS_UP_DUMP` | unset | Debug: a directory: the upscalers write each layer's output there as raw halves (its blob, layer and shape in the name), and the tile's input - for comparing with a reference layer by layer | image upscale |
| `NS_TEST_WHISPER_CONFIG` | test skipped | whisper-large-v3-turbo's config.json for its sizes' test | audio whisper (cargo test) |
| `NS_TEST_WHISPER_GENERATION` | test skipped | whisper-large-v3-turbo's generation_config.json (with NS_TEST_WHISPER_TOKENIZER) for the vocabulary, rules and alignment tests | audio whisper (cargo test) |
| `NS_TEST_WHISPER_REF` | test skipped | a folder of reference/whisper/ref.py dumps (short/, long/, song/): the mel, greedy-rule, alignment and placement tests against openai-whisper | audio whisper (cargo test) |
| `CHROME` | ~/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome | the browser reference/haru/page_test.mjs drives headless (the wfe Conversation page with a fake microphone; not checked: JavaScript) | reference/haru (page_test.mjs) |
| `NS_TEST_WHISPER_TOKENIZER` | test skipped | whisper-large-v3-turbo's tokenizer.json for the byte-level tokenizer test and the vocabulary tests | tests (crates/tok), audio whisper (cargo test) |
| `NS_TEST_QWEN_TOKENIZER` | test skipped | a Qwen3-VL tokenizer.json for the tokenizer test (with NS_TEST_QWEN_TOKENS) | tests (crates/tok) |
| `NS_TEST_QWEN_TOKENS` | test skipped | the reference pipeline's tokens.json the tokenizer test compares against | tests (crates/tok) |
| `NS_X_INT8` | - | fixture: an option table's variable in the --opt-NAME unit tests (never read by an engine) | tests (crates/core options) |
| `NS_X_SIGMAS` | - | fixture: an option table's variable in the --opt-NAME unit tests (never read by an engine) | tests (crates/core options) |
| `NS_X_DRAFTS`, `NS_X_PLACE`, `NS_X_CHUNK` | - | fixtures: an option table's variables in the silo variant settings unit tests (never read by an engine) | tests (crates/core options) |

## Build

Read by `build.sh`, `kernels/build.sh`, `wfe/build.sh` and the scripts beside them; `NS_VERSION` also at compile time.

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `AOT` | bmg-g31 | the GPU the kernels are compiled ahead for (empty: SPIR-V, JIT at first use) | build (kernels/build.sh) |
| `DNNL` | /opt/onednn | oneDNN's install (headers, libdnnl) for the diffusion, image, video and audio kernels | build (kernels/build.sh) |
| `JOBS` | 8 | compiles run at a time | build (kernels/build.sh) |
| `LINK_ANYWAY` | off | set: link the libraries even when a source failed to compile | build (kernels/build.sh) |
| `NODE` | node on PATH, else ~/.local/bin/node | the node that runs the vendored TypeScript compiler | build (wfe/build.sh) |
| `NS_ARK` | /opt/ark/auto_round_kernel | ARK's checkout for the flash-attention library (skipped without its headers) | build (kernels/build.sh) |
| `NS_SHOT_PICTURES` | none | two pictures, comma-separated: shoot.py also shoots an edit (not checked: Python) | docs/screenshots/shoot.py |
| `NS_SYCL_TLA` | /opt/sycl-tla | sycl-tla's headers for the flash-attention library | build (kernels/build.sh) |
| `NS_VERSION` | ./version.sh (yy.mmdd.###); "dev" if cargo built without it | the version compiled in (read at compile time, option_env!) | build (build.sh), cli, serve |
| `NS_WFE` | http://localhost:8086 | the running server `wfe/build.sh --check` smoke-tests (not checked: JavaScript) | build (wfe/check.mjs) |
| `ONLY` | every source | compile only these kernel sources, space-separated | build (kernels/build.sh) |

## System variables read

| Variable | Default | What it does | Read by |
|---|---|---|---|
| `ONEAPI_DEVICE_SELECTOR` | level_zero:* when the program re-runs a command in the image | which devices the SYCL runtime offers (oneAPI's own variable) | cli, the oneAPI runtime |
| `HOME` | /tmp | the base of the default paths (~/.config/nextsycl.conf, the registry, the output and cache directories) | cli, serve, models |
| `USER` | empty | whose processes `restart` looks for (pgrep -u) | serve |
| `XDG_RUNTIME_DIR` | /tmp | the base of the socket directory (nextsycl/) and the front door's run logs (nextsycl-serve/) | cli, serve |
