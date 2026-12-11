# Blobs: raw binary transfers by id (`/rpc/blob.*`)

Pictures, recordings, meshes and the files methods make travel as raw bytes, addressed by an id. No base64, no JSON
wrapper. Four methods, named like every other `/rpc` method and **all `POST`** (no GET, HEAD, PUT or DELETE anywhere under
`/rpc`; no path variable, no Range header, no query string). Two of them are not JSON, because a file is not an envelope:
`blob.upload` takes raw bytes, `blob.download` answers raw bytes. Every call needs `Authorization: Bearer <token>`.
Code: glue/serve/src/home/blob.rs (the two raw ones) and methods.rs (`blob.stat`, `blob.delete`, declared like the rest, so
they are in `/openapi.yml` and the generated clients). The document at `GET /openapi.yml` lists all four under the tag `blob`.

## The id

The id is the **XXH3-128 hash of the file's exact bytes**, 32 lowercase hex digits (`3a0e...`), as stored: nothing is
converted before hashing (a WAV stays the WAV that was sent; an MP3 stays an MP3).

- The same bytes are one blob. A second upload writes nothing and answers the same id with `new: false`.
- A client can hash its file itself and call `blob.stat`: `exists: true` means the store has it, skip the upload.
- It is not a secret and not a cryptographic digest (every route is behind the token). `xxhash` libraries exist for every
  language (`xxh128sum`, Python `xxhash.xxh3_128_hexdigest`, Rust `xxhash-rust`, ...).
- Because one id is every caller's copy, `blob.delete` removes it for all callers.

## Methods

| Method | Body in | Answer |
|---|---|---|
| `POST /rpc/blob.upload` | the file's raw bytes | HTTP 200, header `X-Blob-Id`, the envelope with the blob's record |
| `POST /rpc/blob.download` | JSON `{"id", "offset"?, "length"?}` | HTTP 200, the raw bytes, headers say what they are |
| `POST /rpc/blob.stat` | JSON `{"id"}` | the envelope: `exists`, `type`, `size`, `name`, `created` |
| `POST /rpc/blob.delete` | JSON `{"id"}` | the envelope: `{"deleted": ["<id>"]}` |

Method names are case-insensitive like every method. Any other verb on these paths, and the old paths `/rpc/blob` and
`/rpc/blob/<id>`, answer as any non-POST or unknown `/rpc` call does (the envelope: `invalid_request` 400 for a verb other
than POST, `not_found` 404 for an unknown method). Errors of all four are **the usual `/rpc` envelope**, HTTP 200,
`{"ok": false, "error": {code, message, retryable, status, method}}` with `error.status` the number (400, 401, 404, 415).

### blob.upload

```
POST /rpc/blob.upload
Authorization: Bearer <token>
Content-Type: image/png                (the media type; application/octet-stream or none: sniffed from the bytes)
X-Blob-Name: hero.png                  (optional: a file name for people; the last path part, 120 characters)

<the raw bytes>
```

Answer HTTP 200, header `X-Blob-Id: <id>`, and the envelope:

```json
{"ok": true, "result": {"id": "3a0e...", "type": "image/png", "size": 1048576, "name": "hero.png", "created": 1796000000,
                        "ref": "blob:3a0e...", "new": true}}
```

`new` is false when the store already had the bytes. Types: `image/png`, `image/jpeg`, `image/webp`, `audio/wav`,
`audio/mpeg`, `audio/flac`, `audio/ogg`, `audio/mp4`, `model/gltf-binary` (GLB), `model/obj`, `video/mp4` (aliases like
`image/jpg`, `audio/x-wav`, `audio/mp3` are folded). The bytes are checked as the type says: a picture must decode (at most
40 MP), a recording must decode, a mesh must read, an MP4 must have its `ftyp` box. A `Content-Type` that disagrees with
the bytes' signature is refused. The body is at most 256 MiB.

Errors (the envelope, no `X-Blob-Id` header):

| `error.status` | `error.code` | When |
|---|---|---|
| 400 | `invalid_request` | empty body; bytes that are not what `Content-Type` says or do not decode |
| 401 | `unauthorized` | no or a wrong token |
| 415 | `unsupported_media_type` | a type a blob cannot be, or no type and bytes that are none |

A body over 256 MiB is refused before the method is reached, in the same envelope (`request_too_large`).

### blob.download

```
POST /rpc/blob.download
Authorization: Bearer <token>
Content-Type: application/json

{"id": "3a0e...", "offset": 0, "length": 1048576}
```

`offset` (default 0) and `length` (default: to the end of the file) replace the HTTP Range header; a `length` past the end
is cut to the end; an `offset` at or past the end of the file, a `length` under 1, or an id that is not 32 hex digits is
`invalid_params` 400. Success is HTTP 200 and the raw bytes, with headers:

| Header | Value |
|---|---|
| `Content-Type` | the file's type (`audio/wav`, `video/mp4`, ...) |
| `Content-Length` | the bytes sent (the part's, with offset / length) |
| `X-Blob-Id` | the id |
| `X-Blob-Size` | the whole file's size |
| `X-Blob-Offset` | the offset of the first byte sent |
| `X-Blob-Name` | the name, when it is ASCII |

To read a file in parts, ask again from `offset + Content-Length` until it reaches `X-Blob-Size`. The file is streamed from
disk, not read whole. A file registered from a method's answer can be fetched as soon as the answer says it is made.

A failure is the envelope as JSON: `Content-Type: application/json`, **no `X-Blob-Id` header**, HTTP 200 (`not_found` 404 for
an id the store does not have, `unauthorized` 401, `invalid_params` 400). A client tells success by the `X-Blob-Id` header
(or any non-JSON `Content-Type`: a blob is never a JSON type).

### blob.stat

`{"id"}` answers `{"ok": true, "result": {"id", "exists": true, "type", "size", "name", "created"}}`, or with
`exists: false` and `type`, `size`, `name`, `created` null when the store has no such blob (not an error: this is the
question a client asks before uploading). An id that is not 32 hex digits is `invalid_params` 400.

### blob.delete

`{"id"}` answers `{"ok": true, "result": {"deleted": ["<id>"]}}`, `not_found` 404 when there is none. A blob that is a
made file (below) deletes that file. `system.files.delete {"kind": "blob", "name": "<id>"}` does the same
(`system.files.stat` and `system.files.get` take `kind: blob` too).

## Using a blob in a request

Every request field that takes a picture, a recording or a mesh as base64 / a `data:` URL / `upload:<name>` takes
**`blob:<id>`**, or the bare 32-hex id (unambiguous: no picture, recording or mesh is 24 bytes of base64). The fields:
`image`, `init_image`, `images[]` (image.generate, image.edit, image.ocr, image.upscale, image.vectorize, image.svg,
image.remove_background, image.layers, image.describe, model3d.generate / refine); `ref_audio`, `ref_audios[]`, `speakers[]` (a string, or
an object's `ref_audio`), `audio`, `source`, `target`, `sample` (audio.speak, audio.transcribe, audio.edit, audio.isolate,
audio.styletransfer, audio.generate, audio.voices.add); `mesh` (model3d.rig, model3d.tool, model3d.refine); a view
`{"image": "blob:<id>", "side": ...}` in model3d.generate's `images[]`. (The list is `upload_fields` in
glue/serve/src/home/api.rs: one table for uploads and blobs.)

```
curl -s $D/rpc/blob.upload -H "Authorization: Bearer $T" -H 'Content-Type: audio/wav' --data-binary @take1.wav -i   # -> X-Blob-Id: 91c4...
curl -s $D/rpc/audio.styletransfer -H "Authorization: Bearer $T" -d '{"source": "blob:91c4...", "voice": "narrator", "response_format": "blob"}'
curl -s $D/rpc/blob.download -H "Authorization: Bearer $T" -d '{"id": "7d20..."}' -o converted.wav
```

A reference to an id the store does not have is `404 not_found` (`error.field` names the field, enveloped as every method
error); one of the wrong family (a recording in `image`) is `400 invalid_params`.

### Video fields

The video methods take `blob:<id>` (or the bare id) in every field that names a picture, clip or sound of the clips
directory, with the family the field takes (a recording where pictures go is `400`, an unknown id `404`, `error.message`
starting with the field, `ref_images[1]: ...`):

| method | field | takes |
|---|---|---|
| video.generate | `first_frame`, `last_frame`, `exposure_ref`, `regen`, `control_mask` | picture or clip |
| video.generate | `first_audio`, `soundtrack` | recording or clip |
| video.generate | `guide_clip` (`"<id>[:frames[:at]]"`, several comma-separated, next to `prev:22:0`) | picture or clip |
| video.generate | `ref_images[]` | picture |
| video.generate | `ref_videos[]`, `control_video`, `control_source`, `regen2k` | clip (MP4) |
| video.generate | `ref_audios[]` | recording |
| video.roll | `first_frame` | picture or clip |
| video.control | `file` | clip |

The studio names its inputs by files of the clips directory (`NS_VIDEO_OUT`), as `video.upload` leaves them. A blob there is
put in that directory once as `ref_blob_<id>.<ext>` (a hard link where the store and the clips share a disk, else a copy)
and the field becomes that name: the same blob is the same file, and a clip made from it records the name. Not taken yet:
`video.upscale`'s `file`/`video`, `source` (a clip's latents), `video.upload`'s `data`.

## Inside: no bytes on the hop to a kind's server

The front door and the audio / image / model3d servers run on one host. A field that names a blob, an upload
(`upload:<name>`) or carries a picture / recording inline (a `data:` URL, or base64 over 255 characters) goes on to the
server as `nsfile:<absolute path>` - the blob's own file, the upload's file, or (inline bytes) a file kept under
`<NS_BLOB_OUT>/spool/<hash>.bin` (not a blob: no id, not listed; files over a week old are swept). The server reads the file
itself; no copy of the bytes is held in the front door's JSON, the job record or the socket (a 10 MB WAV was 13 MB of base64
made, copied, written, parsed and decoded again). The form is internal:

- a caller who sends `nsfile:` anywhere in a body (also spelled with `\u` escapes) is refused `400 invalid_request`;
- a server reads a path only inside its roots - the blob store and the kinds' output directories (`NS_MEDIA_ROOTS`, set by
  the launcher, which mounts them read-only into the container beside the server's own output directory), checked after
  resolving `..` and symlinks;
- `crate::media::bytes` (glue/serve/src/media.rs) is the one reader: a file inside the roots, else base64 as before, so a
  server's direct API keeps taking base64 and `data:` URLs.

Servers started before this change have no such mounts: restart them with the front door (`nextsycl audio|image|model3d
serve`).

## Answers: every made file has an id

Every method that makes a file (image.*, audio.*, model3d.* answers' `data[]`; image.layers: one item, one blob, a layer) puts the file's blob id in each item that
links one: `data[].id`. `POST /rpc/blob.download {id}` is the file. The file is registered where it is (nothing copied) under the hash
of its bytes, so the same output is always the same id.

`response_format`: `"blob"` asks for ids and no inline bytes. `"url"` (the default) and `"b64_json"` (and isolate's /
styletransfer's `"wav"`) work as before but are **deprecated**: `data[].url` (the `/v1/.../files/...` links) and
`data[].b64_json` stay for now and will go; `data[].id` is there in every format. No /rpc answer carries base64 unless
`response_format` asks for `b64_json` or `wav` (tests/architecture.rs `no_rpc_answer_carries_base64_unless_asked`).

Video answers (video.generate, video.status, video.wait, video.control ...) have no `data[]`: each finished clip's file link
gets `file_id` beside it - in the answer's `file`, and in `running_clips[]` / `ended_clips[]`. `POST /rpc/blob.download {id, offset, length}` is the MP4,
read in parts (offset and length) for a player to seek. A clip is registered where it is (the clips directory, nothing copied) on the
first answer that links it; the hash is streamed and remembered by (path, size, modified time), so polling video.status costs a
stat per clip. Listings (`clips[]` of video.timeline / projects) stay links: asking them would hash every clip. Deleting the
blob deletes the clip, as for every made file.

Not yet carrying ids: a model3d item's settings JSON / preview picture beside the mesh (only the linked file has an id), and
the clips of a listing.

## Retention

No new garbage collector. An uploaded blob is kept until it is deleted (`blob.delete` or `system.files.delete`),
as `<kind>.upload` files were. A made file's blob lives as long as the file: the output directories' own cleanup (or
`system.files.delete`) removes the file, and the blob then answers 404 (its record goes at the next lookup). The store is
the directory `NS_BLOB_OUT` (default `~/.local/share/nextsycl/blobs`): `<id>.bin` and `<id>.json` for an upload, `<id>.json`
alone (naming the file) for a made file.

## `<kind>.upload` and `upload:<name>` (deprecated)

`image.upload` / `audio.upload` / `model3d.upload {name, data: <base64>}` and `upload:<name>` keep working for now. New
callers use `POST /rpc/blob.upload` and `blob:<id>`.

## Deprecated routes: `/rpc/blob` and `/rpc/blob/<id>`

The first blob routes (41a5677d, live 2026-12-07) still answer, as a facade over the same store, so clients written
against them keep working while they move to the methods. They are not in `/openapi.yml`; nothing new is added to them.

| Old route | Use instead | Differences kept |
|---|---|---|
| `POST` or `PUT /rpc/blob` (raw bytes) | `POST /rpc/blob.upload` | 201 Created when new (200 when kept already), `Location: /rpc/blob/<id>` |
| `GET /rpc/blob/<id>`, `HEAD` | `POST /rpc/blob.download {id, offset?, length?}` | HTTP `Range` (206 Partial Content, 416), `Accept-Ranges` |
| `DELETE /rpc/blob/<id>` | `POST /rpc/blob.delete {id}` | - |

They answer with real HTTP statuses (401, 404, 405, 415 ...; the error body is still the `/rpc` envelope), and every
answer carries:

```
Deprecation: true
Link: </rpc/blob.download>; rel="successor-version"
Warning: 299 - "deprecated route: use POST /rpc/blob.download"
```

The id, the store, the checks on an upload and the answer body are those of the methods: a blob kept by one is read,
stat'ed and deleted by the other. Code: `glue/serve/src/home/blob_legacy.rs` (the only file allowed to name these
paths; `tests/architecture.rs`). **R2, the removal step**: when the platform calls only the methods, the file and its
route in `api.rs` go, and these tests flip back to expecting 404.
