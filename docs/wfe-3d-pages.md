# One page per 3D model (wfe/kit3d)

User rule 2026-12-11: one page with all of the particular model's features and nothing else - no one-size-fits-all testing page -
and only that model's outputs in its history; a model tuned differently shows its own controls. The 3D models differ more than
the audio ones (a picture in or a mesh in, textures or splats or a skeleton or a motion out), so each arch gets its own app;
`wfe/model3d` stays as the fallback for an arch without one. The shape is the audio split's (docs/wfe-audio-pages.md).

## How a page is picked

`glue/serve/src/model3d.rs` `page_app(arch)`: a match on the engine's arch (what `Model3dEngine::arch()` returns, the `arch:` of
its model cards) -> the app directory under `dist/wfe`; anything else is `"model3d"`. The arch is read once when the server is made
(the engine is locked for a whole request; the page must not wait for it), and an app that is not in the build falls back to
`model3d`. The page is served at `/` of the 3D server (and under `/open/<id>/` of the front door). The test
`the_page_follows_the_model` pins the table, checks it against every card's `arch:` line, checks every named app exists and that no
3D card is left without a page.

| app | arch | cards | takes |
|---|---|---|---|
| `trellis2` | `trellis2` | trellis2, trellis2-512 | one picture; textured or shape only, shape resolution (512, and 1024 when the card has the cascade's flows), triangles, texture size, steps, guidance, seed, background cut; options `max-tokens`, `remesh`, `bake-push` |
| `pixal3d` | `pixal3d` | pixal3d | as TRELLIS.2 (the same engine) plus the picture's field of view (`fov`: the camera the mesh is aligned to; a main control, not an advanced one; or MoGe-2's estimate, `fov: auto`), NAF (`naf`), the 1536 cascade beside 1024, and with the card's multi-view flows a mode: one picture, a turnaround sheet (`multiview: N`, its panels) or several views with their sides (`multiview: views`), `azimuths`. Not grouped with `trellis2`: a different input contract |
| `hunyuan3d` | `hunyuan3d-2.1`, `hunyuan3d-2mini` | hunyuan3d-2.1, hunyuan3d-2mini-turbo | one picture: grid resolution, triangles, steps, guidance, seed, background cut; options `tokens`, `decode`, `chunk`; with the paint model loaded (`abilities.texture`: 2.1) also textured, texture size, `paint-steps`, and a "paint a mesh" mode (a mesh given, painted from the picture). The two archs take identical inputs (2mini-turbo is the same page without the texture parts, which the model's own abilities switch off) |
| `hunyuan3dpaint` | `hunyuan3d-2.1-paint` | hunyuan3d-2.1-paint | a mesh and a picture; seed, texture size, the triangles the mesh is cut to first, `paint-steps`. It makes no shape: no steps, guidance, resolution, background cut |
| `budget3d` | `budget3d-idol` | budget3d-idol, budget3d-idol-turbo | one picture to 3D Gaussian splats (a PLY, shown from the camera the picture was seen from): `budget` (a slider), `gaussians`, `mode`, `crop-margin`, steps, seed, background cut; guidance only on a card that has some (the turbo card's default is 0: unguided). No triangles, texture or resolution |
| `direct3d` | `direct3d-v3` | direct3d-v3, direct3d-v3-1.1, direct3d-v3-1.1-qwen | RGB, optional mesh and aligned guide, VecShape cells and sampling, stage resolution and guidance, optional 1.1 texture and research editor |
| `hi3d` | `hi3d` | hi3d-1.0, hi3d-1.0-512 | a coarse mesh and a picture of the same object; resolution (512; 1024 and 1536 when the card has its 1024 transformer), steps a pass, triangles, seed, background cut, `euler`. No guidance, no texture |
| `rignet` | `rignet` | rignet | a mesh; seed; options `faces` (triangles before rigging), `bandwidth`, `threshold` |
| `unirig` | `unirig` | unirig | a mesh; seed; option `beams` |
| `skintokens` | `skintokens` | skintokens | a mesh; seed; options `beams`, `skin-end`. Not grouped with `unirig`: it has a second option and a different skin output |
| `animateanymesh` | `animateanymesh` | animateanymesh | any mesh and the motion in words; seed, frames (the 16 the VAE makes, resampled to 2 - 240), fps, steps, guidance; option `traj` |
| `unimate` | `unimate` | unimate | a rigged mesh and the motion in words; seed, frames (60, resampled to 2 - 600), fps, guidance; options `facing`, `names`. No steps (the model has none). Non-commercial weights |

Every page shows only what its model reads: a field the model ignores is a bug, so is a missing one. The pure `request.ts` of
each app says which (`USE`: the common fields; `SPECS`: the engine's own options), and its node test pins what is sent and what is
never sent. An option shows only when the loaded engine lists it in `/internal_api/info` (`visibleOptions`), with the engine's own
help as its tooltip.

## History is the model's own

Every result carries its settings as JSON beside it (`<name>.json`, with `model`). `GET /internal_api/history` answers
`{data, meshes}`: `data` are the results this server's model made (`earlier_of(dir, model)`; the filter runs before the 200 cut, and
older files that say no model are nobody's), `meshes` is every mesh in the shared output directory whoever made it
(`meshes_in(dir)`): a mesh-in page (a rigger, painter, refiner or animator) picks its input from it, since the output directory
is shared by every 3D model and a rigger's own results are of no use to itself. The test `the_history_is_this_models_own`
covers both. UniMate's picker lists the rigged ones only.

## The kit (wfe/kit3d, imported as `../../../kit3d/...` from `src/components/`, `../../kit3d/...` from `src/`)

Compiled by `wfe/build.sh` (type-checked on its own: `tsc -p kit3d/tsconfig.json`), served as `/ui/kit3d/*.js`, and `kit3d/kit3d.css`
(the H3 base the 3D pages always had, plus the form, viewer and history rules) is appended to the `style.css` of every app whose
sources import it - so an app's own `style.css` is one comment. It builds on `wfe/kit` (Panel, Section, the fields, ProgressBar,
Top, ErrorBox, More, the store).

| file | what |
|---|---|
| `page3d.ts` | `Page3d<Form>`: the state every 3D page has (info, progress, gpu, history, meshes, shown, stats, viewer toggles, busy, status, error, panels), polling, `run("generate" \| "rig", body, step, say)`, cancel, form persistence (`set`, `setOption`, `transient` fields: a picture or a mesh is too big to keep), panels |
| `boot.ts` | `boot(page, App)` |
| `request.ts` | the pure part: `makeBody` / `rigBody` (the fields `Use` names, the engine's options `OptSpec[]`), `optionBody`, `visibleOptions`, `pictureFields`, `meshFields`, `missing`, `nextSide`, `resolutionsUpTo` |
| `Shell.tsx` | `Shell`: title and GPU pill, metric strip, error that names its step, the Create panel (the page's controls go in it, with the Go and Cancel row), progress, the viewer, "Made by <model>" (`History3d`: kit `More`, 12 at a time, show more / show all), `phase()` for the model's own phases |
| `Inputs.tsx` | `Pictures` (one, or several views with their sides), `MeshPick` (a file or a mesh in the directory, optionally filtered), `Options` (the engine's options as number / choice / flag / range fields), `Check` |
| `Stage.tsx` | the WebGL viewer (kept across repaints) with its toggles (wire, flat, bones for a rigged result, play for an animated one, download) |
| `viewer.ts`, `splat.ts` | the GLB and Gaussian-splat renderers, moved from `wfe/model3d` (which now imports them) |
| `routes.ts` | the generated client of the 3D server (`nextsycl gen-api`; registered in `glue/serve/src/home/mod.rs` `route_tables`, as `wfe/model3d/src/gen/routes.ts` is) |
| `api.ts`, `types.ts`, `fmt.ts`, `jsx.ts` | the routes the kit calls, the server's shapes, formatting, the JSX factory |

## Adding a page for an arch (checklist)

1. **Read the engine, not the generic page.** `model3d/<engine>/src/lib.rs`: `abilities()`, `defaults()` (a 0 is a field the model
   does not have: UniMate's steps, Budget3D-turbo's guidance), `OPTIONS` (only `At::Request` / `At::Both` reach `info.options`),
   the request fields it reads (`req.steps`, `req.extra.get(..)`), its progress phases; the cards `model-cards/model3d/*.yml`;
   `model-cards/guides/<engine>.md`; `glue/serve/src/model3d.rs` `run_request` for what the server refuses.
2. `wfe/<app>/`: copy a close one (`unirig` for a mesh-in rigger, `trellis2` for a picture-in generator). Write `src/request.ts`
   (`Form`, `emptyForm`, `USE`, `SPECS`, `body`, `problem`: pure), `src/state.ts` (`new Page3d<Form>("nsXXX", routes(), ...)`, `go`),
   `src/components/App.tsx` (`<Shell ...>` and the model's controls), `test/request.test.mjs`.
3. Register: `glue/serve/src/model3d.rs` `page_app` and the card in `the_page_follows_the_model`; `wfe/build.sh`'s app list
   (`every_wfe_page_is_built...` in `cli/nextsycl/tests/architecture.rs` fails otherwise); the app in `wfe/check.mjs`' `THREED` and its
   cases in `modelCheck3d` (present and absent words).
4. Verify: `cd wfe && node vendor/typescript/tsc.js -p <app>/tsconfig.json --noEmit`; `./build.sh --test`; `ssh hardac1 '~/src/nstest.sh DIR NAME'`.

## Not known from the code (unverified)

- No 3D card carries `controls` or `trained_resolution` (the door's `/open/<id>/internal_api/trained` answers null for both), so the
  pages take their limits from the engines' own errors and defaults; when a 3D card gains them, the pages can read them like the image pages do.
- Direct3D generates the starting mesh with VecShape when omitted. The editor selector appears only on
  the Qwen card. A supplied guide and a generated guide are mutually exclusive. Texture-only mode
  requires an existing mesh. See [Direct3D-V3](direct3d/README.md) for input conventions.
- Hi3D's "make the coarse mesh first when none is given" (`model3d.refine`) is the front door's job; this server needs the mesh, so the
  Hi3D page asks for one (a file, or one made here by any model).
- `frames` / `fps` on UniMate and AnimateAnyMesh: the engines resample the clip to `frames` and stamp `fps`; no run checked that a
  non-default clip looks right.
- The pages were rendered headlessly (check.mjs) and their requests tested; none was driven in a browser against a loaded model.
