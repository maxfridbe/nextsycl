# One page per audio model (wfe/kit)

User rule 2026-12-11: one page with all the bells and whistles of the particular model - no one-size-fits-all testing page -
and only that model's outputs in its history. Audio engines differ (some read `[sigh]`, some take a voice description, some
clone from a transcript), so each arch gets its own app; `wfe/audio` stays as the fallback for an arch without one yet.

Pilots: `wfe/qwen3tts` (three checkpoints, one page, the loaded one's own controls) and `wfe/minimaxmusic3` (lyrics with
their structure tags). Copy the shape of one of them.

## How a page is picked

`glue/serve/src/audio.rs` `page_app(arch, converts)`: a match on the engine's arch (the string its `AudioEngine::arch()` returns,
the `arch:` of its model cards) -> the app directory under `dist/wfe`; anything else is `"audio"`. The page is served at `/` of
the audio server (and under `/open/<id>/` of the front door). The test `the_page_follows_the_model` pins the table and checks it
against the cards' arch lines.

The history is the model's own: every WAV carries its settings as JSON in `ICMT` (`model`, `seed`, ...); `earlier(dir, model)`
keeps those whose `model` is the one this server runs (`made_by`). Older files without a model are nobody's.

## The kit (wfe/kit, imported as `../../../kit/...` from `src/components/`, `../../kit/...` from `src/`)

Pure, model-agnostic snabbdom TSX. It is compiled by `wfe/build.sh` (type-checked on its own, `tsc -p kit/tsconfig.json`), served
as `/ui/kit/*.js`, embedded into the binary with the rest of `dist/wfe`, and `kit/kit.css` is appended to the `style.css` of every
app whose sources import the kit. Its logic is tested by `kit/test/kit.test.mjs` (`./build.sh --test`).

| file | what |
|---|---|
| `jsx.ts` | the factory and the one global `JSX` declaration; a page's `src/jsx.ts` is `export { jsx, Fragment } from "../../kit/jsx.js"` |
| `page.ts` | `Page<Form>`: the state every audio page has (info, progress, gpu, history, voices, result, busy, status, error, panels), polling, `generate(body, step)` (streams speech to a Web Audio player when the engine streams), `cancel`, history, saved voices (`saveVoice`, `deleteVoice`), form persistence (`set`, `saveForm`, `transient` fields), panels |
| `boot.ts` | `boot(page, App)`: patch function, pollers, first reads |
| `api.ts` | `AudioRoutes` (the methods of the page's generated client the kit calls), `here()`, `Player`, `generateStreamed` |
| `types.ts` | the server's shapes: `Info`, `Speech`, `Defaults`, `Progress`, `Gpu`, `Song`, `SavedVoice`, `StepError` |
| `Panel.tsx` | `Panel` (collapsible, state in the page) and `Section` (collapsible sub-section) |
| `Status.tsx` | `Top` (title + `GpuPill`), `Stats` + `usualCards`, `ProgressBar` (+ `PhaseSpec`: the model's own phases and words), `ErrorBox` (names the failing step) |
| `TagText.tsx` | `TagText`: a text box with a clickable tag palette (`TagSpec {tag, hint, line}`; click inserts at the caret, `line: true` on a line of its own); `TagPalette`, `insertTag`, `Labelled` |
| `Fields.tsx` | `NumberField` (range, clamped, nullable), `SliderField`, `SelectField`, `SeedField`, `ChipSelect`, `OptionFields` (the engine's own `info.options`), `GoRow` (Go + Cancel) |
| `Voices.tsx` | `VoicePresets` (built-in voices), `SavedVoices` (the library, with delete and a preview), `RefAudio` (file or record-from-microphone, made into a WAV in the page) |
| `History.tsx` | `History`, `SoundCard`: player, meta, download, "use again", optional "save voice...", the text toggle |
| `Isolate.tsx` | `IsolateSettings` (what `info.isolator` says the checkpoint has: a streaming model's look-ahead chips, an offline model's chunk and crossfade, the answer's rate, the background file), `IsolateResult` (before / voice / background players with downloads) - lifted from `wfe/audio`'s Isolate panel; the page owns the values and `request.ts` |
| `converse.ts`, `Converse.tsx`, `realtime.ts` | a live full-duplex conversation, lifted from `wfe/audio`'s converse: `Conversation` (a class a page makes: microphone to `internal_api/v1/realtime`, answers played, lockstep jitter buffer, barge-in, transcript lines, `say(text)`), `StartBar` + `Transcript` (the views), and the pure protocol in `realtime.ts` (`SessionCfg`, `sessionUpdate`, `textTurn`, `filledCard`, `performedTags`) which a page's `request.ts` fills from its form |
| `options.ts`, `tags.ts`, `wav.ts`, `fmt.ts`, `store.ts` | the pure parts: `chosenOptions`, `insertAtCursor`, `encodeWav`/`MicRecorder`, formatting, localStorage with try/catch |

## Adding a page for an engine (checklist)

1. **Read the engine, not the generic page.** `audio/<engine>/src/lib.rs`: `speech()` (what `info.speech` will say), `options()`
   (only `At::Request`/`At::Both` ones reach `info.options`), `lyrics()`, `defaults()` (steps 0 = no flow stage: no steps/cfg
   fields), `streams()`; the request parsing in `glue/serve/src/audio.rs` (`instructions` = a song's description or a speech
   voice/style, `input` = lyrics or text, `ref_audio`, `ref_text`, `voice`, `voices`, `language`, `seconds`, `seed`); the model
   cards `model-cards/audio/*.yml` (`speech:`, `annotations:` = the inline tags the model reads, each with what it does and how
   it was tested) and `model-cards/guides/<engine>.md`. Show every option the engine supports and nothing it does not (a page
   that shows a field the engine ignores is a bug; so is a missing one).
2. **Which checkpoint is loaded** comes from `info.speech` / `info.options`, never from the card id (see `qwen3tts/src/request.ts`
   `modeOf`). One arch, one page; the cards of an arch show their own mode.
3. `wfe/<app>/`: copy `qwen3tts/` (`index.html` with the script path and title, `style.css` = `audio/style.css`, `tsconfig.json`,
   `src/jsx.ts`, `src/gen/routes.ts` = `audio/src/gen/routes.ts`). Write:
   - `src/request.ts`: `Form`, `emptyForm`, `canGo`, `body(info, form, voices)` - **pure** (no DOM, no kit JSX imports: only `kit/types`,
     `kit/options`, `kit/tags`), so a node test can run it;
   - `src/state.ts`: `export const page = new Page<Form>("nsXXX", routes(), emptyForm(), { transient: [...], closed: ["advanced"] })`,
     `go()` = `page.generate(body(...), "<what it does>")`, `reuse(song)`;
   - `src/components/App.tsx`: the view from kit components. The tag palette is **per model**: pass `tags` from the card's
     `annotations:` (`TagSpec[]`); none when the model reads no tags. Put each phase the engine reports in `ProgressBar`'s `PhaseSpec[]`;
   - `src/main.ts`: `boot(page, App)` (`boot(page, App, false)` for a model without saved voices);
   - `test/request.test.mjs`: the request rules (what is sent for each mode, what is never sent).
4. **History filter**: nothing to do per page (the server filters by model); the page just renders `page.history`. If a new kind of
   output file is written, it must carry `model` in its ICMT JSON.
5. **Register**:
   - `glue/serve/src/audio.rs` `page_app`: `(false, "<arch>") => "<app>"`, and the arch in `the_page_follows_the_model` (+ the card in its card loop);
   - `wfe/build.sh`: the app in the default list (`every_wfe_page_is_built...` in `cli/nextsycl/tests/architecture.rs` fails otherwise);
   - `glue/serve/src/home/mod.rs` `route_tables`: `"wfe/<app>/src/gen/routes.ts"` in the audio server's page list (the committed client must equal
     what `nextsycl gen-api` writes: the same file as `wfe/audio/src/gen/routes.ts`);
   - `wfe/check.mjs`: a branch that renders `App()` from a made-up state and asserts the words that must be there and those that must not
     (the smoke test needs a running audio server of that model, or a stand-in: it fetches `/`, `/api/info`, `/api/gpu`).
6. **Verify**: `cd wfe && node vendor/typescript/tsc.js -p <app>/tsconfig.json --noEmit` for the app and for `audio`; `./build.sh --test`;
   `ssh hardac1 '~/src/nstest.sh DIR NAME'` for clippy + cargo test.

## The engines still on the generic page (phase 2), by arch

From the code and the cards (`speech:` capabilities; options = request-level `EngineOption`s; tags = the card's `annotations:`).

| arch | cards | takes |
|---|---|---|
| `acestep` | acestep-1.5, acestep-1.5-base | a song: description + lyrics; options bpm, key, time-signature, language, task (text2music/cover/repaint/edit), track (lego), source-lyrics, edit-n-*, cover-strength, cover-noise (recording in for cover/repaint/edit) |
| `auk` | auk, auk-int8 | speech: design + clone; no options, no tags |
| `breeze-tts-2` | breeze-tts-2, breeze-tts-2-q4 | speech: design + clone + direction + transcript; tags `(laugh) (sigh) (cough) (clears throat)...` (see card); options temperature, top-k |
| `dotstts` | dots-tts, dots-tts-mf, -mf-1step, -mf-2steps | speech: clone + transcript; options eos, speaker-scale; no tags |
| `fireredtts3` | fireredtts3 | speech: clone + transcript; options stop, cross-fade-ms, split |
| `gepard` | gepard | speech: 42 preset voices + clone; streams; options temperature, top-k, stop, repetition-penalty, cfg-frames, split, gap-ms, stream-first, stream-every |
| `libra-tts` | libra-tts | speech: voices (cloning off by decision); tags `<laugh> <chuckle> <giggle> <snicker>...` (card, unverified) |
| `ming3` | ming3-tts, ming3-tts-int8 | speech: voices + design + clone + instructions; tags `[Breathing] [Cough] [Sigh] [Laughter]...`; options task, emotion, speed, pitch, volume, dialect, split, trim |
| `omnivoice` | omnivoice | speech: clone + design + direction + transcript; tags `[laughter] [sigh] [confirmation-en] [question-en|ah|oh|ei|yi]...`; options t-shift, layer-penalty, denoise, postprocess |
| `s2-pro` | s2-pro | speech: clone + direction + transcript; tags free-form `[whisper] [laughing] [pause] [excited tone]` and `<|speaker:N|>`; options temperature, top-p, top-k |
| `vibevoice` | vibevoice-1.5b | multi-speaker scripts `Speaker 1: ...` (up to 4), each a saved voice; clone without transcript |
| `voxcpm2` | voxcpm2, voxcpm2-int8 | speech: design + clone; load-time options only |
| `voxtral-tts` | voxtral-4b-tts | speech: preset voices + enrolled saved voices (experimental enrolment through the front door) |
| `yue2` | yue2-3b-q8 | a song from lyrics: options cot, abc, sing-lead, instrumental, score-tokens, score-only (+ the score it returns) |
| `zonos3` | zonos3-mini | speech: voices + clone + edit (`/internal_api/audio/edit`); tags `[pause 0.25|0.5|1|2] [start] [ipa ...] [steer ID=DOSE]...`; options speaker-mode, controls, speaking-rate, loudness, fmax, decoder, temperature, top-k, top-p, repetition-penalty, normalize, laci |
| `cosyvoice3` / `seedvc` | cosyvoice3-vc, seed-vc-sing | converters: already have `cosyvoice3vc` / `seedvcsing` |

Done (2026-12-12), the engines that are not plain generators: `wfe/whisper` (speech to text: language, transcribe / translate,
word times, prompt, spoken stretches, the engine's options; the transcript as text, timed lines and words, .txt / .srt / .vtt / .json;
the server keeps no transcripts, so "this session" lives in the page), `wfe/voiceisolator` (`audio.isolate`: the checkpoint's own
look-ahead or chunk and crossfade, rate, background, options; before / after players; its own history), `wfe/haru` (lockstep
conversation: the required saved voice, the character card, language, temperature, seed, its options less the offline-only
`stereo`) and `wfe/sophonrealtime` (turn-taking conversation: voice, language, instructions, longest pause, answer length,
temperature, seed, options, a typed turn; the sound-tag legend only where `info.speech.events` lists tags, so the -tags card).
Not offered by the Sophon page: `tools` (functions the page would have to run). The generic `wfe/audio` page keeps its own copies of
Isolate / Converse (it still serves an arch without a page).
