# Blobs: raw binary transfers by id (`/rpc/blob`)

Pictures, recordings, meshes and the files methods make travel as raw bytes, addressed by an id. No base64, no JSON
wrapper. This is the one non-JSON route under `/rpc` (the only other standard the door speaks beyond the envelope is
OpenAI's `/v1`); it keeps real HTTP statuses, because a file is not an envelope. Every call needs
`Authorization: Bearer <token>`. Code: glue/serve/src/home/blob.rs. The document at `GET /openapi.yml` lists the routes
under the tag `blob`.

## The id

The id is the **XXH3-128 hash of the file's exact bytes**, 32 lowercase hex digits (`3a0e...`), as stored: nothing is
converted before hashing (a WAV stays the WAV that was sent; an MP3 stays an MP3).

- The same bytes are one blob. A second upload answers **200** with the same id and writes nothing (the first is **201**).
- A client can hash its file itself and `HEAD /rpc/blob/<id>`: 200 means the store has it, skip the upload.
- It is not a secret and not a cryptographic digest (every route is behind the token). `xxhash` libraries exist for every
  language (`xxh128sum`, Python `xxhash.xxh3_128_hexdigest`, Rust `xxhash-rust`, ...).
- Because one id is every caller's copy, `DELETE` removes it for all callers.

## Routes

| Route | What |
|---|---|
| `POST /rpc/blob` (also `PUT`) | keep the body's bytes |
| `GET /rpc/blob/<id>` | the bytes |
| `HEAD /rpc/blob/<id>` | the headers only (200: the store has it) |
| `DELETE /rpc/blob/<id>` | delete it |

### Upload

```
POST /rpc/blob
Authorization: Bearer <token>
Content-Type: image/png                (the media type; application/octet-stream or none: sniffed from the bytes)
X-Blob-Name: hero.png                  (optional: a file name for people; the last path part, 120 characters)

<the raw bytes>
```

Answer `201 Created` (`200 OK` when the store already had the bytes), headers `X-Blob-Id: <id>` and
`Location: /rpc/blob/<id>`, and a small JSON body for convenience:

```json
{"ok": true, "result": {"id": "3a0e...", "type": "image/png", "size": 1048576, "name": "hero.png", "created": 1796000000,
                        "ref": "blob:3a0e...", "new": true}}
```

Types: `image/png`, `image/jpeg`, `image/webp`, `audio/wav`, `audio/mpeg`, `audio/flac`, `audio/ogg`, `audio/mp4`,
`model/gltf-binary` (GLB), `model/obj`, `video/mp4` (aliases like `image/jpg`, `audio/x-wav`, `audio/mp3` are folded).
The bytes are checked as the type says: a picture must decode (at most 40 MP), a recording must decode, a mesh must
read, an MP4 must have its `ftyp` box. A `Content-Type` that disagrees with the bytes' signature is refused. The body is
at most 256 MiB.

Errors (HTTP status, and the `/rpc` envelope `{"ok": false, "error": {code, message, retryable, status, method}}` as the body):

| Status | `error.code` | When |
|---|---|---|
| 400 | `invalid_request` | empty body; bytes that are not what `Content-Type` says or do not decode |
| 401 | `unauthorized` | no or a wrong token (`WWW-Authenticate: Bearer`) |
| 404 | `not_found` | GET / HEAD / DELETE of an id the store does not have |
| 405 | `method_not_allowed` | another verb (`Allow:` says which) |
| 415 | `unsupported_media_type` | a type a blob cannot be, or no type and bytes that are none |

A body over 256 MiB is refused before the route is reached, in the usual envelope (`request_too_large`, HTTP 200).

### Download

`GET /rpc/blob/<id>` answers the bytes: `Content-Type` (the blob's type), `Content-Length`, `X-Blob-Id`, `X-Blob-Name`
(when the name is ASCII), `Accept-Ranges: bytes`. `Range: bytes=a-b` (`a-`, `-n`) answers `206` with `Content-Range`
(one range; a range past the end is `416` with `Content-Range: bytes */<size>`). The file is streamed from disk, not
read whole. A file registered from a method's answer can be fetched as soon as the answer says it is made.

### Delete

`DELETE /rpc/blob/<id>` answers `{"ok": true, "result": {"deleted": ["<id>"]}}` (200), 404 when there is none. A blob that is a
made file (below) deletes that file. `system.files.delete {"kind": "blob", "name": "<id>"}` does the same
(`system.files.stat` and `system.files.get` take `kind: blob` too).

## Using a blob in a request

Every request field that takes a picture, a recording or a mesh as base64 / a `data:` URL / `upload:<name>` takes
**`blob:<id>`**, or the bare 32-hex id (unambiguous: no picture, recording or mesh is 24 bytes of base64). The fields:
`image`, `init_image`, `images[]` (image.generate, image.edit, image.ocr, image.upscale, image.vectorize, image.svg,
image.remove_background, image.describe, model3d.generate / refine); `ref_audio`, `ref_audios[]`, `speakers[]` (a string, or
an object's `ref_audio`), `audio`, `source`, `target`, `sample` (audio.speak, audio.transcribe, audio.edit, audio.isolate,
audio.styletransfer, audio.generate, audio.voices.add); `mesh` (model3d.rig, model3d.tool, model3d.refine); a view
`{"image": "blob:<id>", "side": ...}` in model3d.generate's `images[]`. (The list is `upload_fields` in
glue/serve/src/home/api.rs: one table for uploads and blobs.)

```
curl -s $D/rpc/blob -H "Authorization: Bearer $T" -H 'Content-Type: audio/wav' --data-binary @take1.wav -i   # -> X-Blob-Id: 91c4...
curl -s $D/rpc/audio.styletransfer -H "Authorization: Bearer $T" -d '{"source": "blob:91c4...", "voice": "narrator", "response_format": "blob"}'
curl -s $D/rpc/blob/7d20... -H "Authorization: Bearer $T" -o converted.wav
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

Every method that makes a file (image.*, audio.*, model3d.* answers' `data[]`) puts the file's blob id in each item that
links one: `data[].id`. `GET /rpc/blob/<id>` is the file. The file is registered where it is (nothing copied) under the hash
of its bytes, so the same output is always the same id.

`response_format`: `"blob"` asks for ids and no inline bytes. `"url"` (the default) and `"b64_json"` (and isolate's /
styletransfer's `"wav"`) work as before but are **deprecated**: `data[].url` (the `/v1/.../files/...` links) and
`data[].b64_json` stay for now and will go; `data[].id` is there in every format. No /rpc answer carries base64 unless
`response_format` asks for `b64_json` or `wav` (tests/architecture.rs `no_rpc_answer_carries_base64_unless_asked`).

Video answers (video.generate, video.status, video.wait, video.control ...) have no `data[]`: each finished clip's file link
gets `file_id` beside it - in the answer's `file`, and in `running_clips[]` / `ended_clips[]`. `GET /rpc/blob/<id>` is the MP4,
with byte ranges (206) for a player to seek. A clip is registered where it is (the clips directory, nothing copied) on the
first answer that links it; the hash is streamed and remembered by (path, size, modified time), so polling video.status costs a
stat per clip. Listings (`clips[]` of video.timeline / projects) stay links: asking them would hash every clip. Deleting the
blob deletes the clip, as for every made file.

Not yet carrying ids: a model3d item's settings JSON / preview picture beside the mesh (only the linked file has an id), and
the clips of a listing.

## Retention

No new garbage collector. An uploaded blob is kept until it is deleted (`DELETE /rpc/blob/<id>` or `system.files.delete`),
as `<kind>.upload` files were. A made file's blob lives as long as the file: the output directories' own cleanup (or
`system.files.delete`) removes the file, and the blob then answers 404 (its record goes at the next lookup). The store is
the directory `NS_BLOB_OUT` (default `~/.local/share/nextsycl/blobs`): `<id>.bin` and `<id>.json` for an upload, `<id>.json`
alone (naming the file) for a made file.

## `<kind>.upload` and `upload:<name>` (deprecated)

`image.upload` / `audio.upload` / `model3d.upload {name, data: <base64>}` and `upload:<name>` keep working for now. New
callers use `POST /rpc/blob` and `blob:<id>`.
