//! What the OpenAPI document says beyond the method table: the answers' shapes (`result` of the envelope) and the
//! errors each method can give, as JSON Schema text read once per document.

use serde_json::{json, Value};

/// A queue item: a video.generate body as the studio checked it (defaults filled in, files reduced to their names)
const ITEM: &str = r#"{"type": "object", "description": "the request as checked: every video.generate key, defaults filled in (absent ones null)",
  "properties": {"prompt": {"type": "string"}, "label": {"type": "string"}, "title": {"type": "string", "nullable": true, "description": "the name for people; never matched on"}, "project": {"type": "string"}, "batch": {"type": "string"},
    "clip": {"type": "integer", "nullable": true, "description": "the clip's place in its project's timeline (1 and up); absent: read from the label's NN/MM, else the reentrant_id's #N"},
    "seconds": {"type": "number"}, "steps": {"type": "integer"}, "seed": {"type": "integer"}, "width": {"type": "integer"}, "height": {"type": "integer"},
    "engine": {"type": "string"}, "priority": {"type": "integer"}, "te": {"type": "string"}, "chain_mode": {"type": "string"},
    "first_frame": {"type": "string", "nullable": true}, "last_frame": {"type": "string", "nullable": true}, "camera": {"type": "string", "nullable": true}},
  "additionalProperties": true}"#;

/// The running or last clip's record: the item, the anchors resolved to files, the engine's job
const JOB: &str = r#"{"type": "object", "description": "the queue item (every video.generate key) plus what starting it settled; anchors (first_frame ...) now name the files they resolved to",
  "properties": {"name": {"type": "string", "description": "the clip: h3_YYYYMMDD_HHMMSS; its file <name>.mp4 (GET /v1/video/files/<name>.mp4) once done"},
    "id": {"type": "string", "description": "the engine's job id"}, "started": {"type": "number", "description": "unix seconds"},
    "label": {"type": "string"}, "project": {"type": "string"}, "seconds": {"type": "number"}, "frames": {"type": "integer"}, "engine": {"type": "string"},
    "reentrant_id": {"type": "string", "nullable": true},
    "energy_wh": {"type": "number", "nullable": true, "description": "while it runs: so far (updated with each status)"}},
  "additionalProperties": true}"#;

const QUEUE_ITEM: &str = r#"{"type": "object", "properties": {"label": {"type": "string"}, "title": {"type": "string", "nullable": true}, "seconds": {"type": "number"}, "steps": {"type": "integer"},
  "engine": {"type": "string"}, "size": {"type": "string", "description": "WxH"}, "chain": {"type": "boolean", "description": "starts on a first_frame"},
  "project": {"type": "string"}, "batch": {"type": "string"}, "held": {"type": "boolean", "description": "paused (queue, project or batch): not run until resumed"}}}"#;

const PROJECT: &str = r#"{"type": "object", "properties": {"project": {"type": "string"}, "clips": {"type": "integer"}, "video_s": {"type": "number"},
  "paused": {"type": "boolean"}, "first_index": {"type": "integer", "description": "its first clip's place in the queue (0-based)"},
  "batches": {"type": "array", "items": {"type": "object", "properties": {"batch": {"type": "string"}, "clips": {"type": "integer"}, "video_s": {"type": "number"}, "paused": {"type": "boolean"}}}}}}"#;

/// image.generate / image.edit (and /v1/images/*): OpenAI's images answer, with ours
/// image.upscale / video.upscale's answer
const UPSCALED: &str = r#"{"type": "object", "properties": {"created": {"type": "integer"},
  "data": {"type": "array", "items": {"type": "object", "properties": {"url": {"type": "string", "description": "the PNG (image.upscale) or MP4 (video.upscale): GET it with the token"},
    "b64_json": {"type": "string", "description": "response_format b64_json: the file"}, "width": {"type": "integer"}, "height": {"type": "integer"},
    "variant": {"type": "string"}, "scale": {"type": "integer", "description": "the factor made (waifu2x 4x and up: its 2x model again each time)"},
    "noise": {"type": "integer", "nullable": true}, "frames": {"type": "integer", "description": "video.upscale: frames made"}, "fps": {"type": "string"}}}},
  "run": {"type": "object", "properties": {"seconds": {"type": "number"}, "tiles": {"type": "integer"}, "frames": {"type": "integer"}, "wh": {"type": "number", "nullable": true}}}}}"#;

/// image.vectorize's answer
const VECTORIZED: &str = r#"{"type": "object", "properties": {"created": {"type": "integer"},
  "data": {"type": "array", "items": {"type": "object", "properties": {"svg": {"type": "string", "description": "the SVG: complete and well-formed (from <svg to </svg>). When max_length stopped the model it is what it had written, cut back to its last whole element or attribute and closed"},
    "closed": {"type": "boolean", "description": "svg ends with </svg> and parses as XML (true unless even the closed text did not parse)"},
    "truncated": {"type": "boolean", "description": "max_length stopped the model before it wrote </svg>: the picture may be unfinished (raise max_length to give it room)"},
    "valid": {"type": "boolean", "description": "svg parses as XML with an <svg> root (checked by the server on every answer)"},
    "parse_error": {"type": "string", "nullable": true, "description": "why svg does not parse (the parser's message, line and column); null when valid"},
    "repaired": {"type": "boolean", "description": "the engine changed the model's text (cut, closed, added the SVG namespace)"},
    "max_length": {"type": "integer", "description": "the sequence length the request was held to (the one asked for, else derived from the picture)"}, "tokens": {"type": "integer"}}}},
  "run": {"type": "object", "properties": {"seconds": {"type": "number"}, "prompt_seconds": {"type": "number"}, "tokens": {"type": "integer"}, "tok_s": {"type": "number"}, "wh": {"type": "number", "nullable": true}}}}}"#;

/// image.remove_background's answer (nextcuda's shape: the platform reads both)
const CUT_OUT: &str = r#"{"type": "object", "properties": {"created": {"type": "integer"},
  "data": {"type": "array", "items": {"type": "object", "properties": {"url": {"type": "string", "description": "response_format url: the RGBA PNG (/v1/images/files/<name>.png) - GET it with the token"},
    "b64_json": {"type": "string", "description": "the RGBA PNG as base64 (the default): the picture's own colours, the mask as straight alpha (not premultiplied)"},
    "mask_url": {"type": "string", "description": "mask: true, url: the 8-bit grey mask PNG (/v1/images/files/<name>-mask.png)"}, "mask_b64_json": {"type": "string", "description": "mask: true: the mask PNG as base64"},
    "width": {"type": "integer", "description": "the picture's own size"}, "height": {"type": "integer"}, "model": {"type": "string", "description": "the model that made it"}}}},
  "nextsycl": {"type": "object", "properties": {"seconds": {"type": "number"}}}}}"#;

/// image.layers's answer (docs/api/image-layers.md): the layers as RGBA PNG files, each a blob
const LAYERS: &str = r#"{"type": "object", "properties": {"created": {"type": "integer"},
  "data": {"type": "array", "description": "the layers, the bottom one first (the background is item 0): `layers` items", "items": {"type": "object", "properties": {
    "index": {"type": "integer", "description": "0-based place in the stack"},
    "id": {"type": "string", "description": "the layer's blob id: POST /rpc/blob.download {id} is the RGBA PNG (straight alpha); also what image / blob:<id> take to decompose the layer again"},
    "width": {"type": "integer", "description": "the working size (the picture scaled to the resolution's bucket, its aspect kept)"}, "height": {"type": "integer"},
    "url": {"type": "string", "description": "response_format blob / url: the server's link /v1/images/files/<name>.png (deprecated: use id)"},
    "b64_json": {"type": "string", "description": "response_format b64_json: the PNG as base64 (deprecated)"}}}},
  "caption": {"type": "string", "description": "what the layers were made under: the request's prompt, or the one the model's text encoder wrote"},
  "captioned": {"type": "boolean", "description": "true: the model wrote the caption (the request gave none)"},
  "layers": {"type": "integer", "description": "the layers made (data has one item each)"},
  "width": {"type": "integer"}, "height": {"type": "integer"}, "steps": {"type": "integer"}, "cfg": {"type": "number"}, "resolution": {"type": "integer"}, "seed": {"type": "integer"}, "model": {"type": "string"},
  "run": {"type": "object", "description": "how it ran (the image server's own route calls this nextsycl; /rpc names it run)", "properties": {"seconds": {"type": "number", "description": "the run, the caption included"},
    "wh": {"type": "number", "nullable": true, "description": "the card's energy"}, "steps": {"type": "integer"}, "seed": {"type": "integer"}}}}}"#;

/// image.describe's answer (docs/api/image-describe.md: the same shape on nextcuda)
const DESCRIBED: &str = r#"{"type": "object", "properties": {
  "prompt": {"type": "string", "description": "the prompt that would draw the picture, written the target's way"},
  "negative_prompt": {"type": "string", "nullable": true, "description": "include_negative and a target that reads one; else null"},
  "target": {"type": "string", "description": "the prompt family it was written for: natural, qwen-image, z-image, h3, hunyuanimage, moss-image, ming-image, tags"},
  "target_model": {"type": "string", "nullable": true, "description": "the image model the target named, when it named one"},
  "model": {"type": "string", "description": "what read the picture: the chat model's id, or (describer native) the image model and its text encoder - \"qwen-image-2.1-q8 text encoder (Qwen3-VL-8B-Instruct)\""},
  "describer": {"type": "string", "description": "the request's describer: best, native, or the describer's id it named (describer or model)"},
  "describer_model": {"type": "string", "description": "the id of the describer that ran (a chat model's, or a native describer's: image.describers)"},
  "memory_mb": {"type": "integer", "nullable": true, "description": "the describer's memory on its card, MB: measured on this box once it has run, else its model card's figure"},
  "detail": {"type": "string"}, "language": {"type": "string"}, "words": {"type": "integer", "description": "the prompt's words (tags: its tags)"},
  "width": {"type": "integer", "description": "the picture as sent"}, "height": {"type": "integer"},
  "seen": {"type": "object", "description": "the size it was shown at (max_pixels)", "properties": {"width": {"type": "integer"}, "height": {"type": "integer"}}},
  "suggested_size": {"type": "object", "description": "a canvas for the target at the picture's aspect (its best area, sides its multiple)", "properties": {"width": {"type": "integer"}, "height": {"type": "integer"}, "size": {"type": "string", "description": "WxH, as image.generate's size"}}},
  "tokens": {"type": "object", "properties": {"prompt": {"type": "integer", "description": "the describer's prompt: instruction and picture"}, "reused": {"type": "integer", "description": "of those, from the prompt cache (the instruction)"}, "generated": {"type": "integer"}}},
  "timings": {"type": "object", "properties": {"pp_tok_s": {"type": "number", "nullable": true, "description": "prompt processing (the vision tower included), tokens a second"},
    "tg_tok_s": {"type": "number", "nullable": true, "description": "token generation, tokens a second"}, "prompt_seconds": {"type": "number", "nullable": true}, "generate_seconds": {"type": "number", "nullable": true},
    "seconds": {"type": "number", "description": "the whole describe: the swap to the describer when it was not loaded, the reading, the writing"}}},
  "finish": {"type": "string", "description": "stop, or length (max_tokens reached)"}, "energy_wh": {"type": "number", "nullable": true},
  "notes": {"type": "array", "items": {"type": "string"}, "description": "what was not done as asked (a negative the target does not read ...)"},
  "rsvp_granted_s": {"type": "number"}}}"#;

const PICTURES: &str = r#"{"type": "object", "properties": {"created": {"type": "integer"},
  "data": {"type": "array", "items": {"type": "object", "properties": {"url": {"type": "string", "description": "response_format url (the default here): GET it with the token"},
    "b64_json": {"type": "string", "description": "response_format b64_json: the PNG"}, "revised_prompt": {"type": "string"}, "seed": {"type": "integer"},
    "width": {"type": "integer"}, "height": {"type": "integer"}}}},
  "run": {"type": "object", "description": "how it was made (the /v1 routes call this nextsycl; /rpc names it run)", "properties": {"seconds": {"type": "number"}, "steps": {"type": "integer"}, "seed": {"type": "integer", "description": "the first picture's; the n-th is seed + n"},
    "loras": {"type": "array", "items": {"type": "string"}}, "wh": {"type": "number", "nullable": true, "description": "the card's energy, watt-hours"}}}}}"#;

/// A sound made (audio.history's rows; audio.generate's data[])
const SOUND_ITEM: &str = r#"{"type": "object", "properties": {"url": {"type": "string", "description": "the WAV: GET it with the token"},
    "seconds": {"type": "number", "description": "its length"}, "prompt": {"type": "string"}, "lyrics": {"type": "string"},
    "model": {"type": "string"}, "seed": {"type": "integer"}, "steps": {"type": "integer"}, "cfg": {"type": "number"}, "took": {"type": "number", "description": "seconds it took"},
    "wh": {"type": "number", "nullable": true}, "created": {"type": "integer"},
    "voice": {"type": "string", "nullable": true, "description": "speech"}, "language": {"type": "string", "nullable": true}, "instructions": {"type": "string", "nullable": true},
    "cloned": {"type": "boolean", "description": "speech: spoken in a recording's voice"}}}"#;

/// One mesh made (model3d.generate / model3d.rig; model3d.history's items)
const MESH_ITEM: &str = r#"{"type": "object", "properties": {
    "url": {"type": "string", "description": "the GLB (glTF binary): GET it with the token"}, "picture": {"type": "string", "description": "generate: the picture it was made from (PNG)"},
    "model": {"type": "string"}, "arch": {"type": "string"}, "card": {"type": "string", "description": "the GPU that made it (the same request and seed give another shape on another card)"},
    "seed": {"type": "integer"}, "steps": {"type": "integer"}, "cfg": {"type": "number"}, "resolution": {"type": "integer"},
    "faces": {"type": "integer", "description": "the triangle budget asked"}, "triangles": {"type": "integer", "description": "what it has"}, "texture": {"type": "boolean"}, "textured": {"type": "boolean"},
    "rigged": {"type": "integer", "nullable": true, "description": "rig: its joints"}, "animated": {"type": "integer", "nullable": true, "description": "animate: its frames"},
    "prompt": {"type": "string", "nullable": true}, "views": {"type": "array", "items": {"type": "string", "nullable": true}}, "bytes": {"type": "integer"},
    "took": {"type": "number"}, "wh": {"type": "number", "nullable": true}, "created": {"type": "integer"}}}"#;

/// model3d.generate / model3d.rig (and /v1/model3d/... with response_format url)
fn meshes() -> String {
    format!(r#"{{"type": "object", "properties": {{"created": {{"type": "integer"}}, "data": {{"type": "array", "items": {MESH_ITEM}}},
  "run": {{"type": "object", "description": "how it was made (the /v1 routes call this nextsycl)", "properties": {{"took": {{"type": "number"}}, "seed": {{"type": "integer"}}, "wh": {{"type": "number", "nullable": true}}, "triangles": {{"type": "integer"}}}}}}}}}}"#)
}

/// audio.transcribe (and /v1/audio/transcriptions)
fn transcript() -> String {
    let timed = r#"{"type": "object", "properties": {"start": {"type": "number", "description": "seconds from the recording's start"}, "end": {"type": "number"}, "text": {"type": "string"},
    "probability": {"type": "number", "description": "words: the model's mean probability of the word's tokens"}}}"#;
    format!(r#"{{"type": "object", "properties": {{"model": {{"type": "string"}}, "text": {{"type": "string", "description": "the whole transcript"}},
  "language": {{"type": "string", "description": "the language written down (a code: en), detected or as asked"}}, "duration": {{"type": "number", "description": "seconds of recording"}},
  "segments": {{"type": "array", "items": {timed}, "description": "stretches timed by the model's timestamp tokens"}},
  "words": {{"type": "array", "items": {timed}, "description": "each word timed by the alignment heads' attention (empty with words: false)"}},
  "spoken": {{"type": "array", "items": {{"type": "object", "properties": {{"start": {{"type": "number"}}, "end": {{"type": "number"}}}}}}, "description": "with gap_s: the stretches that have words in them, seconds from the recording's start; what lies between them is silent or instrumental"}},
  "created": {{"type": "integer"}}, "run": {{"type": "object", "properties": {{"took": {{"type": "number"}}, "wh": {{"type": "number", "nullable": true}}, "seconds": {{"type": "number"}}}}}}}}}}"#)
}

/// audio.isolate's answer: the voice and the background (float WAVs), how long it took
fn isolated() -> String {
    r#"{"type": "object", "properties": {"created": {"type": "integer"}, "data": {"type": "array", "description": "the voice, then the background (unless background: false)", "items": {"type": "object", "properties": {
    "url": {"type": "string", "description": "the WAV (32-bit float, mono, the recording's rate and length): system.files.get {kind: audio, name: its last part}"},
    "role": {"type": "string", "enum": ["voice", "background"]}, "seconds": {"type": "number"}, "rate": {"type": "integer"}, "format": {"type": "string"}}}},
  "run": {"type": "object", "description": "how it ran (the audio server's own route calls this nextsycl; /rpc names it run)", "properties": {"took": {"type": "number"}, "seconds": {"type": "number", "description": "seconds of recording"}, "rate": {"type": "integer"},
    "lookahead_ms": {"type": "integer", "nullable": true, "description": "a streaming model's look-ahead"}, "realtime_factor": {"type": "number", "description": "seconds of recording a second of work"}}}}}"#.to_string()
}

/// audio.styletransfer's answer: the converted recording (a float WAV), how long it took
fn converted() -> String {
    format!(r#"{{"type": "object", "properties": {{"created": {{"type": "integer"}}, "data": {{"type": "array", "items": {SOUND_ITEM}}},
  "run": {{"type": "object", "description": "how it ran (the audio server's own route calls this nextsycl; /rpc names it run)", "properties": {{"took": {{"type": "number"}}, "seconds": {{"type": "number", "description": "seconds of source"}},
    "rate": {{"type": "integer"}}, "seed": {{"type": "integer"}}, "realtime_factor": {{"type": "number", "description": "seconds of source a second of work"}}}}}}}}}}"#)
}

/// audio.edit's answer: the edited recording (as a sound) and its regions
fn edited() -> String {
    format!(r#"{{"type": "object", "properties": {{"created": {{"type": "integer"}}, "data": {{"type": "array", "items": {SOUND_ITEM}}},
  "regions": {{"type": "array", "description": "each region said anew", "items": {{"type": "object", "properties": {{"original": {{"type": "array", "items": {{"type": "number"}}, "description": "seconds in the recording sent"}},
    "edited": {{"type": "array", "items": {{"type": "number"}}, "description": "seconds in the answer"}}, "old_words": {{"type": "string", "description": "the recording's words the region held"}}}}}}}},
  "run": {{"type": "object", "properties": {{"took": {{"type": "number"}}, "seconds": {{"type": "number"}}, "seed": {{"type": "integer"}}}}}}}}}}"#)
}

/// audio.generate / audio.speak (and /v1/audio/speech with response_format url)
fn sound() -> String {
    format!(r#"{{"type": "object", "properties": {{"created": {{"type": "integer"}}, "data": {{"type": "array", "items": {SOUND_ITEM}}},
  "run": {{"type": "object", "description": "how it was made (the /v1 routes call this nextsycl; /rpc names it run)", "properties": {{"took": {{"type": "number"}}, "seconds": {{"type": "number"}}, "seed": {{"type": "integer"}}, "steps": {{"type": "integer"}},
    "cfg": {{"type": "number"}}, "wh": {{"type": "number", "nullable": true}}}}}}}}}}"#)
}

/// An image, audio or 3D job (jobs.rs): <kind>.status's answer, and generate's with wait: false
const JOB_VIEW: &str = r#"{"type": "object", "required": ["id", "label", "state"], "properties": {
  "id": {"type": "string"}, "kind": {"type": "string", "enum": ["image", "audio", "model3d"]}, "method": {"type": "string"},
  "label": {"type": "string", "description": "the request's label, else the id"}, "title": {"type": "string", "description": "the request's name for people, when it gave one"}, "reentrant_id": {"type": "string", "nullable": true},
  "state": {"type": "string", "enum": ["queued", "running", "done", "failed", "cancelled"], "description": "queued: not being made yet (stage says why); running: being made (progress)"},
  "stage": {"type": "string", "enum": ["queued", "held", "starting", "waiting", "loading", "running", "done", "failed", "cancelled"], "description": "where it is: queued (in the kind's queue behind others), held (paused: queue.resume), starting (being handed to its server), waiting (for room on a card, a server to finish another model's or another job's work), loading (its model), running, then how it ended"},
  "waiting_for": {"type": "string", "nullable": true, "description": "not running yet: what it waits for, in words - the jobs ahead, the model loading on GPU n, the room on a card (free and needed, and who holds the rest), the job its server finishes first"},
  "position": {"type": "integer", "description": "queued: its place in the queue (1: next; held ones count)"}, "held": {"type": "boolean", "description": "queued: held by itself, its project, batch or the queue"},
  "priority": {"type": "integer"}, "project": {"type": "string", "nullable": true}, "batch": {"type": "string", "nullable": true},
  "created": {"type": "number"}, "started": {"type": "number", "nullable": true}, "ended": {"type": "number", "nullable": true}, "seconds": {"type": "number", "description": "ended: started to ended"},
  "progress": {"type": "object", "description": "running: the server's progress (step at / of, picture, phase, seconds)", "additionalProperties": true},
  "result": {"type": "object", "description": "done: the answer generate gives with wait (data[].url ...)", "additionalProperties": true},
  "error": {"type": "object", "description": "failed or cancelled: the /rpc error object (code, message, retryable, status, method, field)", "properties": {"status": {"type": "integer"}, "code": {"type": "string"}, "message": {"type": "string"}, "retryable": {"type": "boolean", "description": "the same call may succeed later unchanged (no_room, unavailable, timeout); false: change the request (invalid_params, not_found, conflict, cancelled)"},
    "method": {"type": "string", "nullable": true}, "field": {"type": "string", "nullable": true}}},
  "restarted": {"type": "boolean", "description": "the front door restarted while it was unfinished: run again from the start"},
  "reentered": {"type": "boolean", "description": "generate: its reentrant_id named this job, nothing new was started"}}}"#;

/// <kind>.jobs
const JOB_LIST: &str = r#"{"type": "object", "properties": {"running": {"type": "array", "items": {"type": "object"}}, "queued": {"type": "array", "items": {"type": "object"}, "description": "in run order"},
  "recent": {"type": "array", "items": {"type": "object"}, "description": "the last ended (limit, 20 by default), newest first"},
  "at_once": {"type": "integer", "description": "jobs of the kind made at once (its servers: one a card)"},
  "paused": {"type": "object", "description": "what queue.pause holds: all, projects, batches", "properties": {"all": {"type": "boolean"}, "projects": {"type": "array", "items": {"type": "string"}}, "batches": {"type": "array", "items": {"type": "string"}}}}},
  "description": "each item as <kind>.status {label} answers"}"#;

/// A chat request as llm.requests lists it
const CHAT_REQUEST: &str = r#"{"type": "object", "properties": {"id": {}, "model": {"type": "string"}, "state": {"type": "string"}, "via": {"type": "string"},
  "started": {"type": "number"}, "ended": {"type": "number", "nullable": true}, "finish": {"type": "string", "nullable": true},
  "prompt_tokens": {"type": "integer"}, "reused": {"type": "integer", "description": "prompt tokens taken from the cache"}, "read": {"type": "integer"},
  "read_tok_s": {"type": "number"}, "read_seconds": {"type": "number"}, "generated": {"type": "integer"}, "max_tokens": {"type": "integer"},
  "tok_s": {"type": "number"}, "generate_seconds": {"type": "number"}, "drafts": {}, "energy_j": {"type": "number"}, "avg_watts": {"type": "number"}}}"#;

const VOICE: &str = r#"{"type": "object", "properties": {"name": {"type": "string"}, "text": {"type": "string", "nullable": true, "description": "what the sample says"},
  "description": {"type": "string", "nullable": true}, "language": {"type": "string", "nullable": true}, "kind": {"type": "string", "enum": ["clone", "design"]},
  "seconds": {"type": "number", "description": "the sample's length (cut to 15 s)"}, "rate": {"type": "integer"}, "created": {"type": "integer"}, "from": {"type": "string"},
  "sample": {"type": "string", "description": "voices.list: the sample's URL (GET with the token)"},
  "owner": {"type": "string", "nullable": true, "description": "who it belongs to (voices.add / voices.design owner)"},
  "ready": {"type": "boolean", "description": "voices.list: it can be spoken now - its sample reads and an enabled model clones (models)"},
  "models": {"type": "array", "items": {"type": "string"}, "description": "voices.list: the enabled models that speak it"},
  "problem": {"type": "string", "description": "voices.list, not ready: why"}}}"#;

const MODEL_STATE: &str = r#"{"type": "object", "properties": {"id": {"type": "string"}, "kind": {"type": "string", "enum": ["llm", "image", "audio", "video"]},
  "title": {"type": "string"}, "summary": {"type": ["string", "null"], "description": "two sentences for people choosing a model: what it is against its base model or siblings, and what that buys or costs (its entry's, else its model card's summary); null: not stated"},
  "arch": {"type": "string"}, "enabled": {"type": "boolean"}, "gpus": {"type": "array", "items": {"type": "integer"}},
  "gpus_one_of": {"type": "boolean", "description": "a chat model whose gpus are a choice (card gpus '0|1'): it loads whole on one of them, the first with room (the first listed preferred); system.busy's slots show the card it is on"},
  "state": {"type": "string", "enum": ["disabled", "unloaded", "loading", "loaded", "busy", "ready", "not_downloaded"], "description": "busy: an image, audio or 3D model answering, or a video model making a clip; ready: a video model the daemon has, not loaded; not_downloaded: a card's model not here (system.models.pull)"},
  "downloaded": {"type": "boolean", "description": "false: a model a card offers that is not downloaded (enabled false; bytes, drive, folder, fits, pull say what fetching it takes)"},
  "bytes": {"type": "integer", "description": "not downloaded: its files' bytes"}, "fits": {"type": "boolean", "description": "not downloaded: the folder it would go to has the room"},
  "drive": {"type": "string"}, "folder": {"type": "string"}, "free": {"type": "integer"},
  "pull": {"description": "not downloaded: its download under way (as system.models.pulls lists it), else null"},
  "archived": {"type": ["object", "null"], "description": "not downloaded: a model no longer in service whose files were moved off this box (nextsycl models archive): path (the folder or file recorded), where they went, date (YYYY-MM-DD), note; a request for it is refused model_not_downloaded even with NS_AUTO_PULL (system.models.pull still downloads it again). null: not archived",
    "properties": {"path": {"type": "string"}, "where": {"type": "string"}, "date": {"type": "string"}, "note": {"type": ["string", "null"]}}},
  "vouch_mb": {"type": "object", "additionalProperties": {"type": "integer"}, "description": "VRAM it is counted for, by card"},
  "spans": {"type": "boolean", "description": "one copy over several cards: a chat model spread over every card (its model card: gpus all), or an image, audio or 3D model whose one copy spans its cards (its model card: spans) - its cards are not a choice"},
  "lockstep": {"type": "boolean", "description": "a live conversation in lockstep over /v1/realtime (capability realtime): every frame of audio in answered by a frame out (Haru-4B, 133 ms); its model card: speech lockstep"},
  "max_seconds": {"type": ["number", "null"], "description": "an audio model: the longest audio a request may ask (seconds), from its model card (max_seconds) - known before it loads; a request past it is refused. null: not an audio model, or its card states none (its server's status says, once loaded: defaults.max_seconds)"},
  "trained_resolution": {"type": ["object", "null"], "description": "an image, video or 3D model: what it was trained at or is best at, from its model card (model-cards/README.md, Trained resolution) - a page that picks a size shows it and warns (never refuses) below min_pixels, else below its smallest size or area. null: its card states none",
    "properties": {"sizes": {"type": "array", "items": {"type": "string"}, "description": "WxH it was trained at or tuned for"},
      "pixels": {"type": "array", "items": {"type": "integer"}, "description": "areas (width x height) it was trained around"},
      "min_pixels": {"type": "integer", "description": "below this area it is worse (a grid, soft detail, garbled lettering)"},
      "note": {"type": "string", "description": "where the figures come from and what is worse below them"}}},
  "stats_runs": {"type": "integer", "description": "runs kept in its statistics.db (the last 100; system.stats reads them); 0: none yet - the page shows its graph icon only above 0"},
  "family": {"type": ["string", "null"], "description": "the model's family (DeepSeek, Qwen, H3 ...), from its model card; null: not stated"},
  "released": {"type": ["string", "null"], "description": "the day its original model (not a quantization of it) was published, YYYY-MM-DD - its Hugging Face repository's createdAt, from its model card; null: not known"},
  "tags": {"type": "array", "items": {"type": "string"}, "description": "its functionality, as words for a filter: derived from its entry and model card (tools, tasks, the context's size class 1M ctx / 256K ctx ..., vision, draft, looped; generate, edit, few-step, describe, ocr, upscale, svg, cutout, depth, transparent; speech, clone, design, voices, direction, events, multi-speaker, realtime, transcribe, isolate, music; mesh, splats, texture, paint, rig, animate, refine; silo, streams, multi-gpu, commercial / non-commercial) and its card's own tags (code, uncensored)"},
  "speed": {"type": ["array", "null"], "description": "its measured speed: medians over its kept runs (statistics.db), its kind's figures it has, the first the one to sort by - llm tg then pp (tok/s, higher better), image seconds a megapixel, video seconds a frame, audio the real-time factor (higher better), 3D seconds a run; a figure's tier is its place in the kind's order (0: the kind's own figure; a model whose runs lack it falls back to the time a run). null: no runs that say",
    "items": {"type": "object", "properties": {"key": {"type": "string", "description": "the metrics key (tg_tok_s, pp_tok_s, s_per_mp, s_per_frame, realtime, took_s, seconds)"},
      "label": {"type": "string", "description": "tg, pp, time a megapixel ..."}, "unit": {"type": "string"}, "better": {"type": "string", "enum": ["higher", "lower"]},
      "value": {"type": "number", "description": "the median"}, "runs": {"type": "integer", "description": "the kept runs that have it"}, "tier": {"type": "integer"}}}},
  "measured": {"type": "boolean"}, "headroom_mb": {"type": "object", "additionalProperties": {"type": "integer"}}, "headroom_given": {"type": "boolean"},
  "license": {"type": ["string", "null"], "description": "SPDX id or the licence's name (its entry's, else its model card's); null: not stated"}, "commercial": {"type": ["boolean", "null"], "description": "whether its weights may be used commercially; null: not stated"}, "license_note": {"type": ["string", "null"]},
  "annotations": {"type": ["array", "null"], "description": "what it reads inline in its text (nextcuda's schema: model-cards/README.md, Annotations) - a client's legend where the text is written; its entry's, else its model card's; null: none stated",
    "items": {"type": "object", "required": ["syntax", "does", "tested"], "properties": {"syntax": {"type": "string", "description": "what to write"},
      "keep": {"type": "string", "description": "a regex of the spans the server's speech text pass leaves as written (absent: the server may rewrite them)"},
      "does": {"type": "string"}, "tested": {"type": "string", "description": "verified <date>: <what was measured>, or unverified: <why>"}}}},
  "annotations_note": {"type": ["string", "null"], "description": "said under the annotations' table"},
  "controls": {"type": ["object", "null"], "description": "a picture-making image model's request rules (schema 1, nextcuda's: model-cards/README.md, Image controls) - what it makes WELL, not all its engine accepts; its entry's, else its model card's. null: not a picture-making model (describers, OCR, upscalers, background removers), or no card states them. A client refuses a request outside them, and treats a version above its own as unknown rules",
    "required": ["version", "steps", "cfg", "negative", "size", "seed", "n", "loras", "edit", "transparent"],
    "properties": {"version": {"type": "integer", "description": "1"},
      "steps": {"type": "object", "properties": {"min": {"type": "integer"}, "max": {"type": "integer"}, "default": {"type": "integer"}}, "description": "min = max: a fixed count (leave steps out)"},
      "cfg": {"type": ["object", "null"], "properties": {"min": {"type": "number"}, "max": {"type": "number"}, "default": {"type": "number"}}, "description": "null: no guidance (cfg 1 only)"},
      "negative": {"type": "boolean", "description": "a negative prompt is read"},
      "size": {"type": "object", "properties": {"min_side": {"type": "integer"}, "max_side": {"type": "integer"}, "multiple": {"type": "integer", "description": "each side a multiple of this (refused otherwise; never rounded)"},
        "max_pixels": {"type": "integer", "description": "width x height at most (optional)"}, "default": {"type": "string", "description": "WxH"},
        "sizes": {"type": "array", "items": {"type": "string"}, "description": "optional: only these WxH"},
        "presets": {"type": "object", "properties": {"ratios": {"type": "array", "items": {"type": "string"}}, "pixels": {"type": "array", "items": {"type": "integer"}}}, "description": "optional: ratios x pixel budgets for a picker (capped by max_side / max_pixels)"}}},
      "seed": {"type": "boolean", "description": "honoured: picture i is made with seed + i"}, "n": {"type": "integer", "description": "pictures one request makes at most"},
      "loras": {"type": "boolean", "description": "per-request LoRAs are applied"}, "transparent": {"type": "boolean", "description": "background transparent gives a picture with real transparency (RGBA)"},
      "edit": {"type": ["object", "null"], "description": "null: text to image only", "properties": {"images": {"type": "integer", "description": "pictures one edit takes (the first is the one changed)"},
        "mask": {"type": "boolean"}, "strength": {"type": "boolean", "description": "img2img strength below 1"}, "reference": {"type": "boolean", "description": "the pictures condition the model (the instruction edit)"},
        "strength_with_reference": {"type": "boolean", "description": "a strength below 1 applies with reference true too (else it needs reference false)"}}},
      "sampler": {"type": "object", "properties": {"values": {"type": "array", "items": {"type": "string"}}, "default": {"type": "string"}}},
      "shift": {"type": "object", "properties": {"min": {"type": "number"}, "max": {"type": "number"}, "default": {"type": "number"}}, "description": "absent: its own (not set by a request)"},
      "options": {"type": "array", "description": "the engine's own per-request options (options: {name: value})", "items": {"type": "object", "properties": {"name": {"type": "string"}, "type": {"type": "string", "enum": ["number", "bool", "text"]},
        "min": {"type": "number"}, "max": {"type": "number"}, "default": {}, "help": {"type": "string"}}}},
      "note": {"type": "string"}}},
  "page": {"type": "integer", "description": "the port of its own page"},
  "loaded_at": {"type": "number", "nullable": true, "description": "when its longest-loaded copy finished loading, UTC Unix seconds; null: not loaded"},
  "last_request_at": {"type": "number", "nullable": true, "description": "the last moment a request was on any copy: now while one runs, else when the last ended; null: none since the load. A request is anything that uses the copy (an RPC, an OpenAI call, its page through /open/<id>, a /v1/realtime session while it lasts, chat through the switcher, a clip on the video daemon); keep-alive touches and health probes are not"},
  "loaded_s_ago": {"type": "integer", "nullable": true, "description": "whole seconds since loaded_at"},
  "idle_s": {"type": "integer", "nullable": true, "description": "whole seconds since last_request_at, the smallest of its copies': 0 while a request runs; null: none since the load"},
  "unload_in_s": {"type": "integer", "nullable": true, "description": "seconds until its first copy idle-unloads (counted from the last request, else from the load); null: pinned, held, busy, or idle unload off"},
  "instances": {"type": "array", "description": "one per loaded copy (empty: not loaded); the model's times above are its copies': loaded_at the earliest, last_request_at the latest, idle_s the smallest, unload_in_s the soonest", "items": {"type": "object", "properties": {
    "gpu": {"type": "integer", "nullable": true}, "gpus": {"type": "array", "items": {"type": "integer"}, "description": "a copy spanning cards: every card it is on"},
    "port": {"type": "integer", "nullable": true, "description": "its server's port (null: a video engine, on the daemon)"}, "busy": {"type": "boolean"},
    "loaded_at": {"type": "number", "nullable": true, "description": "when it finished loading, UTC Unix seconds; null: not loaded"},
    "last_request_at": {"type": "number", "nullable": true, "description": "the last moment a request was on it: now while one runs, else when the last ended; null: none since the load"},
    "loaded_s_ago": {"type": "integer", "nullable": true, "description": "whole seconds since loaded_at"},
    "idle_s": {"type": "integer", "nullable": true, "description": "whole seconds since last_request_at: 0 while a request runs; null: none since the load"},
    "unload_in_s": {"type": "integer", "nullable": true}}}},
  "capabilities": {"type": "array", "items": {"type": "string"}, "description": "what it does, in neutral words: chat, stream, tools, vision, describe; generate, edit, compose, img2img, loras, few_step, rgba (transparent pictures: rgba true); ocr, read_pages, pdf; song, lyrics, instrumental; speech, builtin_voices, clone, saved_voices, enrolled_voices, continue_from, voice_design, voice_direction, vocal_events; text_to_video, image_to_video, sound, chain, first_last_frame, voice_reference, controlnet, inpaint, reference_images, reference_videos"},
  "methods": {"type": "array", "items": {"type": "string"}, "description": "the /rpc methods that take it as model"}}}"#;

/// video.status (and video.wait)
fn status() -> String {
    format!(r#"{{"type": "object", "required": ["idle", "job", "queue", "queue_items", "version"],
  "description": "the first clip running, or the last one (idle: true then; no job at all after a restart with nothing made); with label, name or reentrant_id, that clip; every clip being made is in running_clips",
  "properties": {{"idle": {{"type": "boolean", "description": "no clip is being made (one may still wait in the queue: queue_items)"}},
    "version": {{"type": "string", "description": "changes whenever anything here does (video.wait)"}},
    "job": {{"allOf": [{JOB}], "nullable": true, "description": "null: nothing made since the studio started"}}, "stage": {{"type": "string", "description": "starting, text encoder, sampling N/M, video decoded, done, failed ..."}},
    "pct": {{"type": "integer"}}, "eta": {{"type": "integer", "description": "seconds left (estimate)"}}, "elapsed": {{"type": "integer"}},
    "done": {{"type": "boolean"}}, "error": {{"type": "string", "nullable": true, "description": "failed or cancelled, with the engine's last lines (text, as before; failure has it as data)"}},
    "failure": {{"type": "object", "nullable": true, "description": "failed or cancelled: what kind, and whether the same request again can help", "properties": {{
      "code": {{"type": "string", "enum": ["out_of_memory", "engine_lost", "invalid_input", "engine_error", "cancelled", "dependency_failed"]}},
      "retryable": {{"type": "boolean", "description": "true only for engine_lost (the engine process ended or stopped answering); out_of_memory needs fewer frames, a smaller canvas or engine"}},
      "message": {{"type": "string", "description": "the engine's error"}}, "hint": {{"type": "string"}}}}}},
    "gpu": {{"type": "integer", "nullable": true, "description": "the card the clip runs on (null when idle; while it waits for a card, the one it asked for or null)"}},
    "steps_done": {{"type": "integer"}}, "steps_total": {{"type": "integer"}}, "frames": {{"type": "integer"}},
    "times": {{"type": "object", "additionalProperties": {{"type": "number"}}, "description": "seconds by stage"}},
    "file": {{"type": "string", "nullable": true, "description": "done: the clip's URL (/v1/video/files/<name>.mp4)"}},
    "file_id": {{"type": "string", "description": "done: the clip's blob id (POST /rpc/blob.download {{id, offset, length}} is the MP4); also in running_clips[] and ended_clips[]"}},
    "preview": {{"type": "string", "nullable": true, "description": "while it samples: a picture of the shot so far (/v1/video/files/<name>.preview.png?t=<when>, PNG, 4x the latent grid: 320x176 for 1280x704) - the denoised estimate's middle frame after each step, its colours from a fitted latent-to-RGB map (close, not the decoder's). The URL changes with each step; null when idle or before the first step"}},
    "engine_log": {{"type": "array", "items": {{"type": "string"}}}},
    "running_clips": {{"type": "array", "description": "every clip being made, oldest first: its own stage, pct, eta, elapsed, gpu, energy_wh, waiting_for, preview, label, title, name, project, reentrant_id", "items": {{"type": "object", "additionalProperties": true}}}},
    "ended_clips": {{"type": "array", "description": "the latest that ended, newest first, with done, error, failure, file", "items": {{"type": "object", "additionalProperties": true}}}},
    "slots_total": {{"type": "integer", "description": "the cards the daemon serves"}}, "slots_free": {{"type": "integer", "description": "clips that can start now"}},
    "slots_why": {{"type": "string", "nullable": true, "description": "why fewer than the free cards (host memory)"}}, "accepts": {{"type": "boolean", "description": "one more clip can start, the queue served first"}},
    "queue": {{"type": "array", "items": {{"type": "string"}}, "description": "the queue's labels in run order"}},
    "queue_items": {{"type": "array", "items": {QUEUE_ITEM}}}, "queue_len": {{"type": "integer"}},
    "paused": {{"type": "boolean"}}, "paused_projects": {{"type": "array", "items": {{"type": "string"}}}}, "paused_batches": {{"type": "array", "items": {{"type": "string"}}}},
    "projects": {{"type": "array", "items": {PROJECT}}}, "all_projects": {{"type": "array", "items": {{"type": "string"}}}}}},
  "additionalProperties": true}}"#)
}

/// The answer of a method, as JSON Schema text (none: not described)
/// A move of a model's files (system.move, system.drives' move)
const PULL: &str = r#"{"type": "object", "properties": {"model": {"type": "string"}, "kind": {"type": "string"}, "title": {"type": "string"},
  "state": {"type": "string", "enum": ["queued", "downloading", "verifying", "done", "failed", "cancelled"], "description": "queued: behind another download to the same folder; verifying: its SHA-256 being checked"},
  "error": {"type": "string", "nullable": true}, "bytes_total": {"type": "integer"}, "bytes_done": {"type": "integer"}, "pct": {"type": "number"},
  "speed": {"type": "number", "description": "bytes a second"}, "eta_s": {"type": "number", "nullable": true}, "drive": {"type": "string"}, "folder": {"type": "string"},
  "started": {"type": "number"}, "ended": {"type": "number", "nullable": true}, "run": {"type": "integer", "description": "its run on the page (its output)"}}}"#;

const MOVE: &str =r#"{"type": "object", "properties": {"model": {"type": "string"}, "to": {"type": "string", "description": "the drive"}, "from": {"type": "array", "items": {"type": "string"}},
  "folder": {"type": "string"}, "state": {"type": "string", "enum": ["copying", "registry", "removing", "done", "failed", "cancelled"]}, "running": {"type": "boolean"},
  "files": {"type": "integer"}, "file_index": {"type": "integer"}, "file": {"type": "string", "nullable": true}, "file_to": {"type": "string", "nullable": true},
  "bytes": {"type": "integer", "description": "the files moved"}, "need": {"type": "integer", "description": "bytes written there (a file there already, the same bytes, is used)"},
  "done": {"type": "integer"}, "work": {"type": "integer", "description": "bytes read and written in all: each copied byte twice (copied, read back)"}, "pct": {"type": "number"},
  "rate_mb_s": {"type": "number"}, "eta_s": {"type": "number", "nullable": true}, "started": {"type": "number"}, "seconds": {"type": "number"},
  "result": {"type": "object", "nullable": true, "description": "done: renamed (old path: new), removed (the old files), kept (old files another model names, with those models)", "additionalProperties": true},
  "error": {"type": "string", "nullable": true}, "warning": {"type": "string", "nullable": true, "description": "a model that streams from the disk, to a slower drive"}}}"#;

pub fn result(method: &str) -> Option<String> {
    Some(match method {
        "system.ping" => r#"{"type": "object", "required": ["available", "maintenance"], "properties": {
  "available": {"type": "boolean", "description": "the control plane answered (always true in an answer: a client that gets none treats the box as away)"},
  "maintenance": {"type": "boolean", "description": "the box is set aside (system.maintenance): it takes no new work, running work finishes"},
  "reason": {"type": "string", "nullable": true, "description": "the maintenance notice's words; null when it is not in maintenance"},
  "retry_after_s": {"type": "integer", "nullable": true, "description": "when to ask again (the notice's end, else 15 minutes)"},
  "version": {"type": "string"}, "api": {"type": "integer"}, "at": {"type": "number", "description": "the box's clock, unix seconds"}}}"#.into(),
        "system.busy" => r#"{"type": "object", "required": ["busy"], "properties": {
  "busy": {"type": "boolean", "description": "anything below is true or non-empty"},
  "restart_pending": {"type": "boolean", "description": "system.restart_when_idle or system.drain_and_shutdown stands: serve ends at the first idle moment"},
  "draining": {"type": "boolean", "description": "system.drain_and_shutdown stands: new work is refused with code draining"},
  "reasons": {"type": "array", "items": {"type": "string"}, "description": "what is working, in words"},
  "loading": {"type": "array", "items": {"type": "string"}, "description": "models loading"},
  "working": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "kind": {"type": "string"}}}, "description": "picture and sound models answering a request"},
  "llm": {"type": "object", "properties": {"active": {"type": "integer", "description": "chat requests being answered"}, "parallel": {"type": "integer", "nullable": true, "description": "the chat requests the loaded chat model answers together (more wait in its queue); null: no chat model loaded. One chat model runs at a time"}}},
  "engines": {"type": "array", "description": "one per enabled model, for a dispatcher; every count is this backplane's, never a card's", "items": {"type": "object", "properties": {"id": {"type": "string"}, "kind": {"type": "string"}, "copies_now": {"type": "integer", "description": "copies loaded on this backplane now"}, "max_copies": {"type": "integer", "description": "copies this backplane can run at once (its cards, one a server; a chat model 1)"}, "recommended_copies": {"type": "integer", "description": "the copies worth running at once here (at most max_copies)"}, "at_once": {"type": "integer", "description": "its jobs this backplane runs together: clips, pictures, sounds, meshes (= recommended_copies), or a chat model's requests decoded together; more wait in its queue. Whether one starts now: system.eta"}, "mode": {"type": "string", "description": "shared or exclusive"}, "status": {"type": "string", "description": "measured or unmeasured (one copy a card, shared)"}}}},
  "jobs": {"type": "array", "description": "image and audio jobs not ended (held ones too; they are no reason for busy)", "items": {"type": "object", "properties": {"id": {"type": "string"}, "kind": {"type": "string"}, "label": {"type": "string"}, "title": {"type": "string", "nullable": true}, "model": {"type": "string", "nullable": true}, "state": {"type": "string"}, "held": {"type": "boolean"}, "stage": {"type": "string", "nullable": true, "description": "what a job started here waits for: cards_taken (a GPU run holds its cards), waiting, loading; null: none noted"}}}},
  "cards_taken": {"type": "string", "nullable": true, "description": "a GPU run (NS_GPU_LOCK) holds EVERY card: nothing loads on this box until it ends (what is loaded still answers). Null when at least one card is free, even while a run holds others (cards_taken_gpus)"},
  "cards_taken_gpus": {"type": "array", "items": {"type": "integer"}, "description": "the cards a GPU run holds now (empty: none): nothing loads there, nor a model that needs one of them (spans it, or a chat model spread over it); a model with another card of its loads there. A run that named no cards holds every card"},
  "video": {"type": "object", "nullable": true, "description": "null: no video model enabled", "properties": {
    "running": {"type": "boolean"}, "label": {"type": "string", "nullable": true}, "title": {"type": "string", "nullable": true}, "name": {"type": "string", "nullable": true},
    "stage": {"type": "string", "nullable": true}, "pct": {"type": "integer", "nullable": true}, "eta_s": {"type": "integer", "nullable": true}, "elapsed_s": {"type": "integer", "nullable": true},
    "gpu": {"type": "integer", "nullable": true, "description": "the card the clip is made on (null when nothing runs, or while the clip waits for a card the engine has not given it yet)"}, "energy_wh": {"type": "number", "nullable": true, "description": "the clip's energy so far"},
    "queued": {"type": "integer"}, "runnable": {"type": "integer", "description": "queued and not held"}, "held": {"type": "integer"},
    "accepts": {"type": "boolean", "description": "one more clip can start: video.generate without queue: true starts at once (a clip that carries on from its own series' running clip still waits for it)"},
    "slots": {"type": "integer", "description": "clips possible at once now: those running plus those that can start. One a usable card: a card a pin or hold has (GET /video/blocked) is not counted, nor one host memory could not take a further worker for (slots_why)"},
    "slots_why": {"type": "string", "nullable": true, "description": "why slots is short of the free cards"},
    "clips": {"type": "array", "description": "every clip being made; the fields above describe the first", "items": {"type": "object", "properties": {"label": {"type": "string"}, "title": {"type": "string", "nullable": true}, "name": {"type": "string"}, "stage": {"type": "string"}, "pct": {"type": "integer"}, "eta_s": {"type": "integer"}, "elapsed_s": {"type": "integer"}, "gpu": {"type": "integer", "nullable": true}, "energy_wh": {"type": "number", "nullable": true}, "waiting_for": {"type": "string", "nullable": true}}}},
    "cards": {"type": "integer", "description": "cards the video daemon can make a clip on"}}},
  "slots": {"type": "array", "description": "every place work runs: image and audio servers (two each: one per card), the video daemon's cards, the chat server", "items": {"type": "object", "properties": {
    "kind": {"type": "string", "enum": ["image", "audio", "video", "llm"]}, "slot": {}, "port": {"type": "integer"}, "gpu": {"type": "integer", "nullable": true, "description": "its card (null: not running)"},
    "gpus": {"type": "array", "items": {"type": "integer"}, "description": "llm, or a server whose one copy spans cards: every card it is on"}, "model": {"type": "string", "nullable": true},
    "up": {"type": "boolean", "description": "a server or engine holds a model there"}, "loading": {"type": "boolean"}, "busy": {"type": "boolean"},
    "loaded_at": {"type": "number", "nullable": true, "description": "when it finished loading, UTC Unix seconds; null: not loaded"},
    "last_request_at": {"type": "number", "nullable": true, "description": "the last moment a request was on it: now while one runs, else when the last ended; null: none since the load"},
    "loaded_s_ago": {"type": "integer", "nullable": true, "description": "whole seconds since loaded_at"},
    "idle_s": {"type": "integer", "nullable": true, "description": "whole seconds since last_request_at: 0 while a request runs; null: none since the load"}}}},
  "cards": {"type": "array", "description": "each GPU and the work on it", "items": {"type": "object", "properties": {
    "gpu": {"type": "integer"}, "name": {"type": "string"}, "vram_total_mb": {"type": "integer"}, "vram_used_mb": {"type": "integer"}, "busy_pct": {"type": "number"}, "power_w": {"type": "number"},
    "models": {"type": "array", "items": {"type": "string"}, "description": "registered models whose processes hold memory there"}, "busy": {"type": "boolean"},
    "work": {"type": "array", "items": {"type": "object", "properties": {"kind": {"type": "string"}, "model": {"type": "string", "nullable": true}}}},
    "jobs": {"type": "array", "description": "what is being made there", "items": {"type": "object", "properties": {"kind": {"type": "string"}, "label": {"type": "string"}, "title": {"type": "string", "nullable": true}}}},
    "taken": {"type": "string", "nullable": true, "description": "a GPU run holds this card (cards taken: ...): nothing loads here until it ends; null: free"}}}},
  "parallel": {"type": "object", "description": "how many image / audio / 3D / video jobs this backplane runs at the same time (models[id] = that engine's at_once; video: servers = its worker cards, one clip a card). Jobs of one model run side by side up to models[id]: a copy of the model a card it is enabled on, at most servers. The first copy takes the first job; a second job finds it busy and starts a second copy on the other card when that card has the room (else it waits for the first). So a long book can submit two audio.speak at once (wait: false) and keep both busy. Jobs of two different models run side by side when each has a server", "properties": {
    "image": {"type": "object", "properties": {"servers": {"type": "integer", "description": "the kind's servers (2)"}, "models": {"type": "object", "additionalProperties": {"type": "integer"}, "description": "enabled model id: its jobs that run at once"}}}, "audio": {"type": "object", "properties": {"servers": {"type": "integer", "description": "the kind's servers (2)"}, "models": {"type": "object", "additionalProperties": {"type": "integer"}, "description": "enabled model id: its jobs that run at once"}}}, "video": {"type": "object", "properties": {"servers": {"type": "integer", "description": "the video worker cards: one clip a card (0: the studio does not answer); free now: video.slots, video.accepts"}, "models": {"type": "object", "additionalProperties": {"type": "integer"}, "description": "enabled model id: its clips that run at once"}}}}}}}"#.into(),
        "system.version" => r#"{"type": "object", "properties": {"version": {"type": "string", "description": "the release (yy.mmdd.###)"}, "api": {"type": "integer", "description": "raised when an answer changes incompatibly"},
  "kinds": {"type": "array", "items": {"type": "string"}, "description": "kinds with an enabled model"}, "features": {"type": "array", "items": {"type": "string"}, "description": "what this build does (names stay; new ones are added)"},
  "methods": {"type": "array", "items": {"type": "string"}, "description": "the methods callable now"}}}"#.into(),
        "system.files.stat" => r#"{"type": "object", "properties": {"name": {"type": "string"}, "bytes": {"type": "integer"}, "sha256": {"type": "string", "description": "hex, of the whole file"},
  "mtime": {"type": "number"}, "url": {"type": "string", "description": "where to GET it (with the token)"}}}"#.into(),
        "system.files.get" => r#"{"type": "object", "properties": {"kind": {"type": "string"}, "name": {"type": "string"},
  "size": {"type": "integer", "description": "the whole file's bytes"}, "sha256": {"type": "string", "nullable": true, "description": "hex, of the whole file: with the first chunk (offset 0) only; null after, and for a clip's stills and live parts"},
  "content_type": {"type": "string"}, "offset": {"type": "integer", "description": "where this chunk starts"}, "length": {"type": "integer", "description": "this chunk's bytes (16 MiB at most)"},
  "data_base64": {"type": "string", "description": "this chunk, base64"}, "done": {"type": "boolean", "description": "true when this chunk reaches the end; else ask again from offset + length"}}}"#.into(),
        "blob.stat" => r#"{"type": "object", "required": ["id", "exists"], "properties": {"id": {"type": "string"}, "exists": {"type": "boolean"},
  "type": {"type": "string", "nullable": true, "description": "the media type; null when the store has none"}, "size": {"type": "integer", "nullable": true},
  "name": {"type": "string", "nullable": true}, "created": {"type": "number", "nullable": true}}}"#.into(),
        "blob.delete" => r#"{"type": "object", "properties": {"deleted": {"type": "array", "items": {"type": "string"}, "description": "[id]"}}}"#.into(),
        "system.files.delete" => r#"{"type": "object", "properties": {"deleted": {"type": "array", "items": {"type": "string"}, "description": "the files removed (a clip: its mp4, record, last frame, latents, sound tail)"}}}"#.into(),
        "image.canvases.list" => r#"{"type": "object", "properties": {"rule": {"type": "string"}, "canvases": {"type": "array", "items": {"type": "object", "properties": {
  "size": {"type": "string", "description": "WxH, as image.generate's size takes it"}, "width": {"type": "integer"}, "height": {"type": "integer"}, "aspect": {"type": "string"},
  "mpx": {"type": "number"}, "note": {"type": "string"}, "default": {"type": "boolean"},
  "seconds": {"type": "number", "nullable": true, "description": "measured: the mean time of a picture of this size made here (the pictures kept), per step"},
  "made": {"type": "integer", "description": "pictures of this size it is measured on"}}}}}}"#.into(),
        m if m.ends_with(".describePromptGuideMD") => r#"{"type": "object", "properties": {"model": {"type": "string"}, "arch": {"type": "string"},
  "kind": {"type": "string"}, "markdown": {"type": "string", "description": "the model card's prompt guide: the form the model was trained on, with rules and an example"}}}"#.into(),
        "system.state" => format!(r#"{{"type": "object", "description": "the box, as the page shows it", "properties": {{"ts": {{"type": "number"}},
  "host": {{"type": "object", "description": "memory (meminfo)", "additionalProperties": true}},
  "cards": {{"type": "array", "items": {{"type": "object", "description": "a GPU: memory, the processes on it with their models and what they are making (job_label, job_title); vouched[]: the enabled models counted on it, each with loaded_at, last_request_at, loaded_s_ago and idle_s for its copy on this card (null: not loaded here)", "additionalProperties": true}}}},
  "models": {{"type": "array", "items": {MODEL_STATE}}}, "services": {{"type": "object", "additionalProperties": true}},
  "runs": {{"type": "array", "items": {{"type": "object", "properties": {{"id": {{"type": "integer"}}, "label": {{"type": "string"}}, "started": {{"type": "number"}}, "rc": {{"type": "integer", "nullable": true}}, "out": {{"type": "string"}}}}}}}},
  "idle_minutes": {{"type": "integer"}}, "ports": {{"type": "object", "additionalProperties": {{"type": "integer"}}}}}}}}"#),
        "system.stats" => r#"{"type": "object", "required": ["model", "kind", "keep", "runs", "chart"], "properties": {
  "model": {"type": "string"}, "kind": {"type": "string"}, "keep": {"type": "integer", "description": "runs kept for a model (100)"},
  "runs": {"type": "array", "description": "newest first", "items": {"type": "object", "properties": {
    "id": {"type": "integer"}, "at": {"type": "number", "description": "its end, unix seconds"}, "started": {"type": ["number", "null"]},
    "method": {"type": "string", "description": "image.generate, /v1/chat/completions, llm.chat, video.generate ..."},
    "schema": {"type": "integer", "description": "the metrics' version (1); a reader takes the keys it knows"},
    "metrics": {"type": "object", "additionalProperties": true, "description": "by kind (docs/architecture.md, Run statistics): llm pp_tok_s, tg_tok_s, prompt_tokens, reused, generated, ttft_s, context_tokens; image seconds, width, height, n, megapixels, megapixels_total, steps, s_per_mp; video seconds, video_s, frames, resolution, megapixels, s_per_frame; audio took_s, audio_s, realtime; model3d took_s, resolution; every door run run_s and wait_s"},
    "system": {"type": ["object", "null"], "additionalProperties": true, "description": "the box at the run: jobs {running: [{kind, model}], queued}, loaded (other models), gpus [{gpu, busy_pct, vram_used_mb, vram_total_mb, models}], mem_avail_mb, load [1, 5, 15 min], cpus, at, samples; null: no sample of its time"},
    "outlier": {"type": "boolean"}, "why": {"type": "array", "items": {"type": "string"}}}}},
  "chart": {"type": "object", "properties": {"title": {"type": "string"}, "mark": {"type": "string", "enum": ["scatter"]},
    "x": {"type": "object", "properties": {"key": {"type": "string", "description": "a metrics key, or at (the run's time)"}, "label": {"type": "string"}, "unit": {"type": "string"}}},
    "y": {"type": "array", "items": {"type": "object", "properties": {"key": {"type": "string"}, "label": {"type": "string"}, "unit": {"type": "string"}}}},
    "better": {"type": "string", "enum": ["higher", "lower"]}}}}}"#.into(),
        "system.models" => format!(r#"{{"type": "object", "properties": {{"models": {{"type": "array", "items": {MODEL_STATE}}}}}}}"#),
        "system.enable" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "title": {"type": "string"}, "enabled": {"type": "boolean", "enum": [true]}}}"#.into(),
        "system.disable" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "enabled": {"type": "boolean", "enum": [false]}}}"#.into(),
        "system.gpus" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "gpus": {"type": "array", "items": {"type": "integer"}}, "changed": {"type": "boolean"},
  "was": {"type": "array", "items": {"type": "integer"}}}}"#.into(),
        "system.load" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "loaded": {"type": "boolean", "description": "wait: true"}, "loading": {"type": "boolean", "description": "without wait: it loads in the background (system.busy / system.models)"}}}"#.into(),
        "system.pin" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "pinned": {"type": "boolean", "enum": [true]}, "loading": {"type": "boolean", "enum": [true], "description": "it loads in the background; a load that fails leaves the pin set and is tried again"}}}"#.into(),
        "system.unpin" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "pinned": {"type": "boolean", "enum": [false]}}}"#.into(),
        "system.eta" => r#"{"type": "object", "properties": {"method": {"type": "string"}, "would_accept": {"type": "boolean"}, "max_willing_to_wait_s": {"type": "number", "nullable": true}, "eta": {"type": "object", "properties": {"wait_s": {"type": "number", "nullable": true, "description": "time to start: 0 for a loaded model with a free server; null when a part has no history"}, "run_s": {"type": "number", "nullable": true}, "total_s": {"type": "number", "nullable": true}, "samples": {"type": "integer"}, "basis": {"type": "string", "enum": ["shape", "model", "estimate", "none"], "description": "estimate: no history yet, a first figure from measured timings (a 2K regeneration)"}, "spread": {"type": "array", "nullable": true, "items": {"type": "number"}, "description": "[low, high] seconds of its runs: the quartiles from 4 runs, else the extremes"}, "shape": {"type": "string"}}}}}"#.into(),
        "system.unload" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "loaded": {"type": "boolean", "enum": [false]}, "was_loaded": {"type": "boolean", "description": "force_when_idle: false when it was not loaded (there): nothing was done"}, "gpu": {"type": "integer", "nullable": true, "description": "force_when_idle: the card whose copy went (null: every copy)"}, "unpinned": {"type": "boolean", "description": "force_when_idle: it was pinned, and is not now"}, "hold_ended": {"type": "boolean", "description": "force_when_idle: an rsvp_s or keep hold was ended"}}}"#.into(),
        "system.config" => r#"{"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"},
  "settings": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "group": {"type": "string"}, "value": {}, "default": {}, "what": {"type": "string"}, "readers": {"type": "array", "items": {"type": "string"}}}, "additionalProperties": true}},
  "other": {"type": "array", "items": {"type": "object", "additionalProperties": true}, "description": "lines of the file the program does not read"}}, "additionalProperties": true}"#.into(),
        "system.configSet" => r#"{"type": "object", "properties": {"changed": {"type": "array", "items": {"type": "string"}}, "restart": {"type": "array", "items": {"type": "string"}, "description": "what system.restart must restart to see it"}, "path": {"type": "string"}}, "additionalProperties": true}"#.into(),
        "system.restart" => r#"{"type": "object", "properties": {"restarting": {"type": "string"}}}"#.into(),
        "system.drives" => format!(r#"{{"type": "object", "properties": {{
  "drives": {{"type": "array", "items": {{"type": "object", "properties": {{
    "id": {{"type": "string", "description": "the device's name (nvme1n1, nvme0n1p3): what drive takes"}}, "disk": {{"type": "string"}}, "model": {{"type": "string", "description": "the disk's model (sysfs)"}},
    "link": {{"type": "string", "nullable": true, "description": "an NVMe's PCIe link now: PCIe 4.0 x4"}}, "link_gb_s": {{"type": "number", "nullable": true}},
    "device": {{"type": "string"}}, "fstype": {{"type": "string"}}, "mount": {{"type": "string"}}, "folder": {{"type": "string", "description": "where models moved here go (a models folder set on it, else <mount>/nextsycl-models)"}},
    "size": {{"type": "integer"}}, "free": {{"type": "integer"}}, "margin": {{"type": "integer", "description": "bytes a move leaves free (1%, at least 4 GiB)"}},
    "models_bytes": {{"type": "integer", "description": "the registered models' files on it (a file once)"}}, "models": {{"type": "array", "items": {{"type": "string"}}}},
    "measured": {{"type": "object", "nullable": true, "properties": {{"mb_s": {{"type": "number", "description": "MB/s read past the page cache"}}, "bytes": {{"type": "integer"}}, "seconds": {{"type": "number"}}, "at": {{"type": "number", "description": "unix seconds"}}, "file": {{"type": "string"}}}}}},
    "measuring": {{"type": "boolean"}}, "rate_gb_s": {{"type": "number", "nullable": true, "description": "as measured, else its link's"}}}}}}}},
  "models": {{"type": "object", "description": "model id: its files' place", "additionalProperties": {{"type": "object", "properties": {{
    "bytes": {{"type": "integer"}}, "files": {{"type": "integer"}}, "missing": {{"type": "integer"}}, "drives": {{"type": "object", "additionalProperties": {{"type": "integer"}}, "description": "drive id: its bytes there"}},
    "streams": {{"type": "boolean", "description": "reads its weights from the disk while it serves (its model card's streams): its drive's speed is its speed"}},
    "moving": {{"type": "boolean"}}, "move": {{"type": "object", "description": "each drive it could move to: {{need: bytes to write}}, with why when it cannot now", "additionalProperties": {{"type": "object", "properties": {{"need": {{"type": "integer"}}, "why": {{"type": "string"}}}}}}}}}}}}}},
  "move": {{"nullable": true, "allOf": [{MOVE}]}}, "measuring": {{"type": "string", "nullable": true}}, "folders": {{"type": "array", "items": {{"type": "string"}}, "description": "the models folders set (NS_MODELS, NS_MODEL_DIRS)"}}}}}}"#),
        "system.drive.measure" => r#"{"type": "object", "properties": {"drive": {"type": "string"}, "measuring": {"type": "boolean"}, "reads_up_to": {"type": "integer"}}}"#.into(),
        "system.move" => format!(r#"{{"type": "object", "properties": {{"move": {MOVE}}}}}"#),
        "system.move.cancel" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "cancelling": {"type": "boolean"}}}"#.into(),
        "system.models.pull" => format!(r#"{{"type": "object", "properties": {{"pull": {PULL}}}}}"#),
        "system.models.pulls" => format!(r#"{{"type": "object", "properties": {{"pulls": {{"type": "array", "items": {PULL}}}, "auto_pull": {{"type": "boolean", "description": "NS_AUTO_PULL: a request for a model not downloaded fetches it"}}}}}}"#),
        "system.models.pull.cancel" => r#"{"type": "object", "properties": {"model": {"type": "string"}, "cancelling": {"type": "boolean"}}}"#.into(),
        "system.maintenance" => r#"{"type": "object", "required": ["on"], "properties": {
  "on": {"type": "boolean"},
  "maintenance": {"type": "object", "nullable": true, "description": "the notice while on", "properties": {"message": {"type": "string"}, "notice": {"type": "string", "description": "the sentence refused callers read"}, "since": {"type": "number"}, "until": {"type": "number", "nullable": true}, "retry_after_s": {"type": "integer"}}},
  "bypass": {"type": "string", "description": "turning it on: the X-Maintenance-Bypass key that lets a request through"},
  "unloading": {"type": "array", "items": {"type": "string"}, "description": "models being unloaded (unload: true)"},
  "draining": {"type": "array", "items": {"type": "string"}, "description": "work still running, as system.busy's reasons"}}}"#.into(),
        "system.restart_when_idle" | "system.drain_and_shutdown" => r#"{"type": "object", "required": ["pending"], "properties": {
  "pending": {"type": "boolean", "description": "serve will end at the first idle moment (false after cancel)"},
  "draining": {"type": "boolean", "description": "new work is refused (system.drain_and_shutdown)"},
  "busy": {"type": "boolean", "description": "something is running now"},
  "reasons": {"type": "array", "items": {"type": "string"}, "description": "what is running, as system.busy's"}}}"#.into(),
        "llm.chat" => r#"{"type": "object", "description": "OpenAI's chat.completion", "properties": {"id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"}, "model": {"type": "string"},
  "choices": {"type": "array", "items": {"type": "object", "properties": {"index": {"type": "integer"}, "finish_reason": {"type": "string"},
    "message": {"type": "object", "properties": {"role": {"type": "string"}, "content": {"type": "string", "nullable": true}, "reasoning_content": {"type": "string", "nullable": true}, "tool_calls": {"type": "array", "items": {"type": "object"}}}}}}},
  "usage": {"type": "object", "properties": {"prompt_tokens": {"type": "integer"}, "completion_tokens": {"type": "integer"}, "total_tokens": {"type": "integer"}}}}, "additionalProperties": true}"#.into(),
        "llm.requests" => format!(r#"{{"type": "object", "properties": {{"active": {{"type": "array", "items": {CHAT_REQUEST}}}, "done": {{"type": "array", "description": "the last 10", "items": {CHAT_REQUEST}}}}}}}"#),
        "llm.models" => r#"{"type": "object", "properties": {"models": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "title": {"type": "string"}, "gpus": {"type": "array", "items": {"type": "integer"}}, "gpus_one_of": {"type": "boolean", "description": "its gpus are a choice: it loads on one of them"}, "loaded": {"type": "boolean"}}}}}}"#.into(),
        "image.generate" | "image.edit" => format!(r#"{{"oneOf": [{{"allOf": [{PICTURES}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the pictures, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (image.status {{label}} for the rest)"}}]}}"#),
        "image.vectorize" | "image.svg" => format!(r#"{{"oneOf": [{{"allOf": [{VECTORIZED}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the SVG, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (image.status {{label}} for the rest)"}}]}}"#),
        "image.remove_background" => format!(r#"{{"oneOf": [{{"allOf": [{CUT_OUT}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the cut-out picture (and mask), and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (image.status {{label}} for the rest)"}}]}}"#),
        "image.layers" => format!(r#"{{"oneOf": [{{"allOf": [{LAYERS}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the layers (blob ids), and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (image.status {{label}} for the rest)"}}]}}"#),
        "image.upscale" | "video.upscale" => format!(r#"{{"oneOf": [{{"allOf": [{UPSCALED}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the upscaled picture or clip, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (image.status {{label}} for the rest)"}}]}}"#),
        "model3d.generate" | "model3d.rig" | "model3d.refine" => format!(r#"{{"oneOf": [{{"allOf": [{}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the mesh, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (model3d.status {{label}} for the rest)"}}]}}"#, meshes()),
        "model3d.tool" => format!(r#"{{"type": "object", "properties": {{"created": {{"type": "integer"}}, "data": {{"type": "array", "items": {MESH_ITEM}}}}}}}"#),
        "model3d.history" => format!(r#"{{"type": "object", "properties": {{"data": {{"type": "array", "description": "newest first (200 at most); url server-relative (/v1/model3d/files/<file>, the same route here)", "items": {MESH_ITEM}}}}}}}"#),
        "model3d.progress" => r#"{"type": "object", "properties": {"busy": {"type": "boolean"}, "waiting": {"type": "integer"}, "loaded": {"type": "boolean"}, "prompt": {"type": "string", "description": "what it works on: N picture(s), or the motion"},
  "phase": {"type": "string", "description": "image, structure, shape, texture, decode, mesh, bake, skeleton, skin, motion"}, "at": {"type": "integer"}, "of": {"type": "integer"}, "seconds": {"type": "number"}}}"#.into(),
        "image.status" | "audio.status" | "model3d.status" => JOB_VIEW.into(),
        "image.jobs" | "audio.jobs" | "model3d.jobs" => JOB_LIST.into(),
        "image.queue.list" | "audio.queue.list" | "model3d.queue.list" => format!(r#"{{"type": "object", "properties": {{"queue": {{"type": "array", "items": {JOB_VIEW}, "description": "in run order"}},
  "paused": {{"type": "object", "additionalProperties": true}}}}}}"#),
        "image.queue.move" | "audio.queue.move" | "model3d.queue.move" => r#"{"type": "object", "properties": {"label": {"type": "string"}, "position": {"type": "integer"}, "queue": {"type": "array", "items": {"type": "string"}, "description": "the waiting labels in run order"}}}"#.into(),
        "image.queue.pause" | "image.queue.resume" | "audio.queue.pause" | "audio.queue.resume" | "model3d.queue.pause" | "model3d.queue.resume" => r#"{"type": "object", "properties": {"paused": {"type": "string", "description": "pause: queue | project <p> | batch <b> | N job(s)"},
  "resumed": {"type": "string", "description": "resume: the same"}, "queued": {"type": "integer"}, "held": {"type": "integer"}, "paused_state": {"type": "object", "additionalProperties": true}}}"#.into(),
        "image.upload" | "audio.upload" | "model3d.upload" => r#"{"type": "object", "properties": {"name": {"type": "string", "description": "up_<unix>_<name> (audio: .wav)"}, "ref": {"type": "string", "description": "upload:<name> (deprecated: POST /rpc/blob.upload takes the raw bytes): what image / images / ref_audio / sample take in place of base64"},
  "bytes": {"type": "integer"}, "sha256": {"type": "string"}, "mtime": {"type": "number"}}}"#.into(),
        "system.cards" => r#"{"type": "object", "properties": {"cards": {"type": "array", "items": {"type": "object", "properties": {
  "gpu": {"type": "integer"}, "name": {"type": "string"}, "bus": {"type": "string", "description": "its PCI address"},
  "vram_total_mb": {"type": "integer"}, "vram_used_mb": {"type": "integer"}, "vram_free_mb": {"type": "integer"},
  "busy_pct": {"type": "number"}, "power_w": {"type": "number", "nullable": true}, "power_cap_w": {"type": "number", "nullable": true}, "temp_c": {"type": "number", "nullable": true}, "temp_vram_c": {"type": "number", "nullable": true},
  "models": {"type": "array", "items": {"type": "string"}, "description": "registered models whose processes hold memory there"},
  "processes": {"type": "array", "items": {"type": "object", "properties": {"pid": {"type": "integer"}, "program": {"type": "string"}, "kind": {"type": "string", "nullable": true}, "model": {"type": "string", "nullable": true}, "vram_mb": {"type": "integer"}}}},
  "enabled_models": {"type": "array", "items": {"type": "string"}, "description": "the enabled models counted on it"}, "vouched_mb": {"type": "integer", "description": "what they are counted for"},
  "overbooked": {"type": "boolean", "description": "they are counted for more than it holds (the first to load holds it)"}}}}}}"#.into(),
        "image.cancel" | "audio.cancel" | "model3d.cancel" => r#"{"type": "object", "properties": {"cancelled": {"description": "label: how many jobs; none: whether anything was stopped"}, "stopped": {"type": "integer", "description": "requests stopped while running"},
  "label": {"type": "string"}, "reentrant_id": {"type": "string", "nullable": true}, "jobs": {"type": "array", "items": {"type": "string"}},
  "already_ended": {"type": "boolean", "description": "the job named had ended before the cancel (nothing stopped; state says how it ended) - a cancel is safe to repeat"},
  "state": {"type": "string", "description": "already_ended: done, failed or cancelled"}}}"#.into(),
        "image.describe" => format!(r#"{{"oneOf": [{{"allOf": [{DESCRIBED}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the prompt, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (image.status {{label}} for the rest)"}}]}}"#),
        "image.describers" => r#"{"type": "object", "properties": {"default": {"type": "string", "description": "best: what image.describe uses without a describer"},
  "best": {"type": "string", "nullable": true, "description": "the describer best runs now (the loaded chat model when it reads pictures, else the enabled one that takes the least memory); null: none enabled"},
  "describers": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string", "description": "describer: <id>"}, "name": {"type": "string"},
    "base_model": {"type": "string", "description": "the language model it is (Qwen3.8-27B, Qwen3-VL-8B-Instruct ...)"}, "kind": {"type": "string", "description": "chat (a chat model that reads pictures) or native (an image model's text encoder)"},
    "size_gb": {"type": "number", "nullable": true, "description": "its files, GB (10^9 bytes); a native describer's are its image models' own"}, "vram_gib": {"type": "number", "nullable": true, "description": "its memory on a card when it runs (the card's figure)"},
    "image_models": {"type": "array", "items": {"type": "string"}, "description": "native: the image models whose text encoder it is (registered or a card's) - describer native for them runs it; chat: empty"},
    "downloaded": {"type": "boolean", "description": "registered here; false: a card's (describe answers model_not_downloaded until system.models.pull)"}, "enabled": {"type": "boolean"},
    "best": {"type": "boolean", "description": "the one best runs now"},
    "available": {"type": "boolean", "description": "image.describe can run it now: downloaded and enabled (nextcuda's name)"},
    "why": {"type": "string", "nullable": true, "description": "why it is not available (disabled (system.enable <id>), not downloaded (system.models.pull <id>)); null when it is"},
    "default": {"type": "boolean", "description": "= best: describer best's pick now (nextcuda's name)"},
    "base": {"type": "string", "description": "= base_model (nextcuda's name)"},
    "own": {"type": "string", "description": "whose it is: a chat model, or the image model's whose text encoder it is (Qwen-Image 2.1's own)"}}}}}}"#.into(),
        "image.ocr" => r#"{"type": "object", "properties": {"created": {"type": "integer"}, "model": {"type": "string"}, "text": {"type": "string", "description": "the reading: Markdown, tables as HTML, LaTeX; pages after a <PAGE> mark each"},
  "prompt": {"type": "string", "description": "the instruction used"}, "pages": {"type": "integer"}, "tokens": {"type": "integer", "description": "tokens written"}, "prompt_tokens": {"type": "integer"},
  "prompt_seconds": {"type": "number"}, "read_tok_s": {"type": "number"}, "write_seconds": {"type": "number"}, "tok_s": {"type": "number"}, "seconds": {"type": "number"}, "wh": {"type": "number", "nullable": true}}}"#.into(),
        "image.info" | "audio.info" | "model3d.info" => r#"{"type": "object", "properties": {"loaded": {"type": "boolean"},
  "info": {"type": "object", "description": "loaded: the server's own - model, arch, defaults, samplers, schedules, options, loras; image: edits, reads (an OCR model), prompts (its instructions), max_pictures 8, max_pages 24; audio: lyrics, speech (voices, languages, design, clone ...)", "additionalProperties": true},
  "model": {"type": "string"}, "title": {"type": "string", "description": "not loaded"}, "defaults": {"type": "object", "additionalProperties": true, "description": "not loaded: the registry's"}, "note": {"type": "string"},
  "steps": {"type": "object", "description": "image, loaded or not: the steps a request may send", "properties": {"default": {"type": "integer"}, "locked": {"type": "boolean", "description": "true: a few-step model (turbo) runs only allowed"},
    "allowed": {"type": "array", "nullable": true, "items": {"type": "integer"}, "description": "locked: the only count (6 for turbo); null: any from min to max"}, "min": {"type": "integer"}, "max": {"type": "integer"}, "note": {"type": "string"}}},
  "max_pictures": {"type": "integer", "description": "image.edit: pictures a request (8)"}, "max_picture_pixels": {"type": "integer", "description": "each picture sent: at most this many pixels (40 MP; it is resized to about 1 MP anyway, so 2048 px on the long side is plenty)"},
  "max_request_bytes": {"type": "integer", "description": "the whole request body (256 MiB: about 190 MiB of pictures as base64)"}, "size_multiple": {"type": "integer", "description": "size: both sides a multiple of this"}}}"#.into(),
        "image.progress" => r#"{"type": "object", "properties": {"busy": {"type": "boolean"}, "waiting": {"type": "integer", "description": "requests queued behind it"},
  "loaded": {"type": "boolean", "description": "false: no server running (then busy is false)"}, "prompt": {"type": "string"}, "loading": {"type": "boolean"},
  "picture": {"type": "integer"}, "pictures": {"type": "integer"}, "at": {"type": "integer", "description": "step"}, "of": {"type": "integer"}, "seconds": {"type": "number"},
  "reading": {"type": "boolean", "description": "an OCR reading: text so far in text, tokens"}, "pages": {"type": "integer"}, "text": {"type": "string"}, "tokens": {"type": "integer"}}}"#.into(),
        "audio.progress" => r#"{"type": "object", "properties": {"busy": {"type": "boolean"}, "waiting": {"type": "integer"}, "loaded": {"type": "boolean"}, "prompt": {"type": "string"},
  "phase": {"type": "string"}, "at": {"type": "integer"}, "of": {"type": "integer"}, "seconds": {"type": "number"}, "want": {"type": "number", "description": "seconds asked for"}}}"#.into(),
        "image.history" => r#"{"type": "object", "properties": {"data": {"type": "array", "description": "newest first (200 at most; OCR readings 50)", "items": {"type": "object", "properties": {
  "url": {"type": "string", "description": "a server-relative /v1/images/files/<file> (the same route here)"}, "kind": {"type": "string", "description": "ocr for a reading"}, "prompt": {"type": "string"}, "seed": {"type": "integer"}, "steps": {"type": "integer"},
  "width": {"type": "integer"}, "height": {"type": "integer"}, "loras": {"type": "array", "items": {"type": "string"}}, "seconds": {"type": "number"}, "wh": {"type": "number", "nullable": true},
  "text": {"type": "string"}, "pages": {"type": "integer"}, "created": {"type": "integer"}}}}}}"#.into(),
        "audio.history" => format!(r#"{{"type": "object", "properties": {{"data": {{"type": "array", "description": "newest first (200 at most); url server-relative (/v1/audio/files/<file>, the same route here)", "items": {SOUND_ITEM}}}}}}}"#),
        "audio.generate" | "audio.speak" => format!(r#"{{"oneOf": [{{"allOf": [{}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the sound, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (audio.status {{label}} for the rest)"}}]}}"#, sound()),
        "audio.transcribe" => format!(r#"{{"oneOf": [{{"allOf": [{}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the transcript, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (audio.status {{label}} for the rest)"}}]}}"#, transcript()),
        "audio.edit" => format!(r#"{{"oneOf": [{{"allOf": [{}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the edited recording, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (audio.status {{label}} for the rest)"}}]}}"#, edited()),
        "audio.isolate" => format!(r#"{{"oneOf": [{{"allOf": [{}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the voice and the background, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (audio.status {{label}} for the rest)"}}]}}"#, isolated()),
        "audio.styletransfer" => format!(r#"{{"oneOf": [{{"allOf": [{}, {{"type": "object", "properties": {{"job": {JOB_VIEW}}}}}], "description": "wait (default): the converted recording, and the job"}},
  {{"allOf": [{JOB_VIEW}], "description": "wait: false - the job at once (audio.status {{label}} for the rest)"}}]}}"#, converted()),
        "audio.voices.list" => format!(r#"{{"type": "object", "properties": {{"voices": {{"type": "array", "items": {VOICE}}}}}}}"#),
        "audio.voices.add" | "audio.voices.design" => format!(r#"{{"type": "object", "properties": {{"voice": {VOICE}, "sample": {{"type": "string", "description": "the sample's URL"}},
  "seed": {{"type": "integer", "description": "design: the seed it was read with"}}}}}}"#),
        "audio.voices.remove" => r#"{"type": "object", "properties": {"removed": {"type": "string"}}}"#.into(),
        "audio.voices.enroll" => r#"{"type": "object", "description": "wait: false - the job (as audio.status answers it, voice: the saved voice); else when it ends:", "properties": {
  "voice": {"type": "string"}, "model": {"type": "string", "description": "the model it is enrolled for"}, "arch": {"type": "string"},
  "gpu": {"type": "integer", "description": "the card the fit ran on"}, "steps": {"type": "integer"}, "seconds": {"type": "number"},
  "enrolled": {"type": "array", "items": {"type": "string"}, "description": "the architectures the voice is enrolled for now"},
  "already": {"type": "boolean", "description": "it was enrolled before (replace: true fits it again)"},
  "report": {"type": "object", "description": "the fit's report: its likeness and loss"}}}"#.into(),
        "video.generate" => {
            let common = r#""frames": {"type": "integer", "description": "the clip's frames as made (17k + 5)"}, "seconds": {"type": "number", "description": "frames / 24"},
    "ignored": {"type": "array", "items": {"type": "string"}, "description": "keys given that the box does nothing with (negative_prompt, cfg, unknown chain keys)"},
    "reentered": {"type": "boolean", "description": "its reentrant_id named a clip already queued, running or made: that one is answered, nothing new started"},
    "state": {"type": "string", "enum": ["queued", "held", "running", "done"], "description": "reentered: where that clip is"}"#;
            format!(r#"{{"oneOf": [
  {{"type": "object", "description": "queued", "properties": {{"queued": {{"type": "boolean", "enum": [true]}}, "position": {{"type": "integer", "description": "1: made next"}},
    "label": {{"type": "string"}}, "title": {{"type": "string", "nullable": true}}, "project": {{"type": "string"}}, "batch": {{"type": "string"}}, "held": {{"type": "boolean"}}, {common}}}}},
  {{"type": "object", "description": "started (or reentered: running, or done with name and file)", "properties": {{"queued": {{"type": "boolean", "enum": [false]}}, "job": {JOB},
    "name": {{"type": "string", "description": "reentered, done: the clip"}}, "file": {{"type": "string", "description": "reentered, done: its URL"}}, {common}}}}}]}}"#)
        }
        // a film: video.generate's answer (its events taken)
        "video.roll" => result("video.generate")?,
        "video.rollAppend" | "video.rollEnd" => r#"{"type": "object", "properties": {"state": {"type": "string", "enum": ["running", "queued", "removed"], "description": "where the film is: running (it reads the change between chunks), queued (it takes it before it starts), removed (rollEnd on a queued film: it left the queue)"},
  "name": {"type": "string", "description": "running: the film"}, "label": {"type": "string"}, "added": {"type": "integer", "description": "events added now"},
  "ended": {"type": "boolean", "description": "rollEnd: no chunk is started after this"}, "events": {"type": "integer", "description": "the events it has been sent since it was started (running) or in all (queued)"}}}"#.into(),
        "video.status" => status(),
        "video.wait" => status().replacen(r#""required": ["idle","#, r#""required": ["changed", "idle","#, 1)
            .replacen(r#""properties": {"idle""#, r#""properties": {"changed": {"type": "boolean", "description": "false: the timeout passed"}, "idle""#, 1),
        "video.cancel" => r#"{"type": "object", "properties": {"stopped": {"type": "boolean", "description": "a running clip was stopped (at its next step)"},
  "removed": {"type": "integer", "description": "queued clips dropped"}, "label": {"type": "string"}}}"#.into(),
        "video.queue.list" => format!(r#"{{"type": "object", "properties": {{"queue": {{"type": "array", "items": {ITEM}}}}}}}"#),
        "video.queue.move" => r#"{"type": "object", "properties": {"label": {"type": "string"}, "position": {"type": "integer"}, "queue": {"type": "array", "items": {"type": "string"}, "description": "the labels in run order"}}}"#.into(),
        "video.queue.remove" => r#"{"type": "object", "properties": {"removed": {"type": "integer"}, "label": {"type": "string"}}}"#.into(),
        "video.queue.clear" => r#"{"type": "object", "properties": {"cleared": {"type": "integer"}}}"#.into(),
        "video.queue.pause" | "video.queue.resume" => r#"{"type": "object", "properties": {"paused": {"type": "string", "description": "pause: queue | project <p> | batch <b>"},
  "resumed": {"type": "string", "description": "resume: the same"}, "queued": {"type": "integer"}, "held": {"type": "integer"}, "paused_all": {"type": "boolean"},
  "paused_projects": {"type": "array", "items": {"type": "string"}}, "paused_batches": {"type": "array", "items": {"type": "string"}}}}"#.into(),
        "video.projects.list" => format!(r#"{{"type": "object", "properties": {{"projects": {{"type": "array", "items": {PROJECT}}}, "paused_all": {{"type": "boolean"}}}}}}"#),
        "video.timeline" => r#"{"type": "object", "properties": {"clips": {"type": "array", "description": "by n; for each n the newest finished clip, else the running / queued one", "items": {"type": "object", "properties": {
  "n": {"type": "integer", "description": "the request's clip; else the NN of the label, else the reentrant_id's #N (0: none)"}, "name": {"type": "string", "nullable": true, "description": "the clip (done or running)"},
  "state": {"type": "string", "enum": ["done", "running", "held", "queued"]}, "seconds": {"type": "number"}, "camera": {"type": "string", "nullable": true},
  "label": {"type": "string"}, "title": {"type": "string", "nullable": true}, "dialogue": {"type": "string", "description": "the spoken lines"},
  "file": {"type": "string", "nullable": true, "description": "done: the clip's URL"}, "thumb": {"type": "string", "nullable": true, "description": "done: a 240-pixel still's URL (webp)"}}}}}}"#.into(),
        "video.jobs.list" => r#"{"type": "object", "properties": {"jobs": {"type": "array", "description": "every mp4 in the clips directory, newest first", "items": {"type": "object", "properties": {
  "file": {"type": "string", "description": "<name>.mp4 (GET /v1/video/files/<file>)"}, "mtime": {"type": "integer"},
  "size": {"type": "integer", "description": "bytes"}, "canvas": {"type": "string", "nullable": true, "description": "WxH; null for an mp4 without a record"},
  "label": {"type": "string"}, "project": {"type": "string"}, "seconds": {"type": "number"}, "steps": {"type": "integer"}, "engine": {"type": "string"},
  "total": {"type": "number", "description": "seconds it took"}, "energy_wh": {"type": "number", "nullable": true}, "camera": {"type": "string", "nullable": true},
  "speech_pct": {"type": "number", "nullable": true}, "te": {"type": "string"}}}}}}"#.into(),
        "video.jobs.get" => format!(r#"{{"type": "object", "description": "a clip's record: made (<name>.json beside the mp4), or running, queued, held, failed or cancelled with its progress or failure as video.status shows them (a queued clip has no name yet: send name \"\" with its label or reentrant_id)", "properties": {{
  "state": {{"type": "string", "enum": ["done", "running", "queued", "held", "failed", "cancelled"]}}, "name": {{"type": "string", "nullable": true}},
  "job": {JOB}, "times": {{"type": "object", "additionalProperties": {{"type": "number"}}, "description": "seconds by stage; TOTAL the whole"}},
  "frames": {{"type": "integer"}}, "wall": {{"type": "number", "nullable": true, "description": "seconds from start to its end; null while it runs"}}, "energy_wh": {{"type": "number", "nullable": true}},
  "stage": {{"type": "string", "description": "not made: as video.status"}}, "pct": {{"type": "integer"}}, "eta": {{"type": "integer", "nullable": true}}, "elapsed": {{"type": "number"}},
  "position": {{"type": "integer", "nullable": true, "description": "queued: its place"}}, "error": {{"type": "string", "nullable": true}},
  "failure": {{"type": "object", "nullable": true, "description": "failed or cancelled: {{code, retryable, message, hint}}"}}}}}}"#),
        "video.upload" => r#"{"type": "object", "properties": {"name": {"type": "string", "description": "the file's name in the clips directory (ref_<unix>_<name>): what first_frame, ref_images ... take"}}}"#.into(),
        "video.control" => r#"{"type": "object", "properties": {"name": {"type": "string", "description": "the control video in the clips directory (ref_<unix>_<stem>-<control>.mp4): what video.generate's control_video takes"},
  "file": {"type": "string", "description": "its URL (GET /v1/video/files/<name>)"}, "control": {"type": "string"}, "width": {"type": "integer"}, "height": {"type": "integer"},
  "frames": {"type": "integer", "description": "as asked: 17k + 5 at 24 fps"}, "fps": {"type": "integer"}, "seconds": {"type": "number"},
  "source_frames": {"type": "integer", "description": "the frames the source gave; fewer than frames: its last one held"}, "source_seconds": {"type": "number"},
  "start_s": {"type": "number"}, "low": {"type": "number"}, "high": {"type": "number"}, "took_s": {"type": "number"},
  "levels": {"type": "array", "nullable": true, "items": {"type": "number"}, "description": "canny, normalized: the brightness stretched to 0 and 255"},
  "model": {"type": "string", "description": "depth: the depth model that made it"}, "range": {"type": "array", "items": {"type": "number"}, "description": "depth: the clip's relative inverse depth made black to white (the 0.5th and 99.5th percentiles of every frame's values; one range for the clip, so the grey does not pump)"},
  "frame_seconds": {"type": "number", "description": "depth: the model's seconds a frame"}, "job": {"type": "object", "description": "depth: the image-queue job it ran as"}}}"#.into(),
        "video.engines.list" => r#"{"type": "object", "properties": {"engines": {"type": "array", "items": {"type": "object", "properties": {
  "quant": {"type": "string", "description": "the name video.generate's engine takes"}, "file": {"type": "string"}, "path": {"type": "string"},
  "gib": {"type": "number"}, "ready": {"type": "boolean"}, "default": {"type": "boolean"},
  "inputs": {"type": "object", "description": "the video.generate keys it reads and the ones it does not", "properties": {"takes": {"type": "array", "items": {"type": "string"}},
    "not": {"type": "array", "items": {"type": "string"}, "description": "refused with this engine (a 400)"}, "chosen": {"type": "string", "description": "when it is used"},
    "ignored": {"type": "array", "items": {"type": "string"}, "description": "accepted but read by nothing (negative_prompt, cfg: H3 runs one pass a step at cfg 1; chain.pin_renorm): echoed back in video.generate's ignored"}}}}}}}}"#.into(),
        "video.canvases.list" => r#"{"type": "object", "properties": {"canvases": {"type": "array", "items": {"type": "object", "properties": {
  "width": {"type": "integer"}, "height": {"type": "integer"}, "aspect": {"type": "string"}, "note": {"type": "string"}, "mpx": {"type": "number"},
  "cost": {"type": "number", "description": "time relative to 640 x 480"}, "default": {"type": "boolean"}}}}}}"#.into(),
        "video.films.list" => r#"{"type": "object", "properties": {"films": {"type": "array", "items": {"type": "object", "properties": {
  "file": {"type": "string"}, "mb": {"type": "number"}, "seconds": {"type": "number", "nullable": true}, "mtime": {"type": "number"}}}}}}"#.into(),
        "video.templates.list" => r#"{"type": "object", "properties": {"templates": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "text": {"type": "string"}}}}}}"#.into(),
        "video.summary" => r#"{"type": "object", "properties": {"rate_wall_per_video_s": {"type": "number"}, "rate_wh_per_video_s": {"type": "number"},
  "running": {"type": "boolean"}, "current_eta_s": {"type": "number"}, "queued": {"type": "integer"}, "queued_video_s": {"type": "number"},
  "remaining_wall_s": {"type": "number"}, "eta_ts": {"type": "number", "nullable": true}, "remaining_kwh": {"type": "number"}}, "additionalProperties": true}"#.into(),
        _ => return None,
    })
}

/// The errors a method gives beyond every call's (401, 400 for a bad body, 409 when its kind has no model enabled):
/// (status, code, when)
pub fn errors(method: &str) -> &'static [(u16, &'static str, &'static str)] {
    match method {
        "video.generate" => &[(400, "invalid_params", "a value outside its limits (the message names it), frames not 17k + 5 (the message names the nearest), an unknown engine or sampler, more references than allowed, references with a ControlNet, a bad chain"),
                              (404, "not_found", "a file named (first_frame, ref_images, control_video ...) is not in the clips directory"),
                              (409, "busy", "a clip is being made or a runnable one waits, and queue is not true")],
        "video.cancel" => &[(404, "not_found", "label: no running or queued clip with it"), (409, "ambiguous", "no clip named and two running: name one"), (409, "not_running", "no label and no clip is being made")],
        "video.roll" => &[(400, "invalid_params", "not a MovieRoll model, no events or more than 64, an event's prompt empty or its seconds outside 0.67-60, a size not 864 x 480 or 480 x 864"),
                          (404, "not_found", "first_frame is not in the clips directory"),
                          (409, "busy", "no card is free and queue is false")],
        "video.rollAppend" | "video.rollEnd" => &[(400, "invalid_params", "neither label nor name; rollAppend: an event's prompt empty or its seconds outside 0.67-60"),
                                                  (404, "not_found", "no running or queued film by that label or name"),
                                                  (409, "not_a_roll", "that clip was not made by video.roll")],
        "video.queue.move" | "video.queue.remove" => &[(404, "not_found", "no queued clip with that label")],
        "video.jobs.get" => &[(404, "not_found", "no clip by that name: not running, queued, made, failed or cancelled")],
        "video.upload" => &[(400, "invalid_params", "not a picture, clip or sound (png jpg jpeg webp mp4 mov webm mkv wav mp3 flac m4a ogg), or empty")],
        "video.control" => &[(400, "invalid_params", "a control this box does not make (its features video.control.<control> say which), a side not a multiple of 32, frames not 17k + 5, a source shorter than 22 frames from start_s, or not a clip; depth: a model named that does not estimate depth"),
                             (404, "not_found", "file is not in the clips directory"),
                             (409, "conflict", "depth: no depth model is enabled (system.enable depth-anything-v2-small)"),
                             (499, "cancelled", "depth: stopped by image.cancel"), (502, "unavailable", "the studio (canny, gray) or the depth model's server did not answer"),
                             (503, "no_room", "depth: the depth model's card has no room for it now (retryable)")],
        "system.pin" => &[(404, "not_found", "no such model"), (409, "conflict", "disabled, or its files are moving"), (503, "cards_taken", "a GPU run holds the cards; the pin stays set")],
        "system.eta" => &[(400, "invalid_params", "not a method that runs a model")],
        "system.load" => &[(404, "not_found", "no such model"), (503, "no_room", "its cards are held by other models now (retryable)")],
        "system.unload" => &[(404, "not_found", "no such model"), (409, "busy", "force_when_idle: the model is answering a request, running a job or loading - nothing is stopped; try when idle (retryable)")],
        "system.enable" | "system.disable" | "system.gpus" => &[(404, "not_found", "no such model"), (409, "conflict", "enable: the model's files are moving (system.move)")],
        "system.drive.measure" => &[(404, "not_found", "no such drive (system.drives)"), (409, "busy", "a model loads from it, a move uses it, or another drive is being measured")],
        "system.move" => &[(400, "invalid_params", "its files are on that drive already, missing, or one would land on another file"), (404, "not_found", "no such model or drive"),
                           (409, "conflict", "the model is loaded or loading (stop it first), a process has its files open, or the drive lacks the room"),
                           (409, "busy", "another move runs, or a drive is being measured")],
        "system.move.cancel" => &[(409, "conflict", "no move is under way")],
        "system.models.pull" => &[(404, "not_found", "no model card of that id"), (409, "conflict", "it is downloaded already"),
                                  (503, "no_room", "no models folder has the room for it (with 1% of the drive, at least 4 GiB, kept free)")],
        "system.models.pull.cancel" => &[(409, "conflict", "no download of that model is under way")],
        "image.generate" | "image.edit" | "image.ocr" | "image.upscale" | "image.vectorize" | "image.svg" | "image.remove_background" | "image.layers" | "image.describe" | "video.upscale" | "audio.generate" | "audio.speak" | "audio.transcribe" | "audio.edit" | "audio.isolate" | "audio.styletransfer" | "audio.voices.design" | "audio.voices.enroll" | "model3d.generate" | "model3d.rig" | "model3d.refine" =>
            &[(400, "invalid_params", "a value refused, when the job is submitted (wait false too): steps a few-step model does not run, a size, a sampler, a picture that does not decode, a voice or language the speech model does not have, a model that cannot do it (image.remove_background: \"<id> does not remove backgrounds (birefnet, isnet-general-use do)\"; image.layers: \"<id> does not decompose pictures into layers (qwen-image-layered-q8 does)\"), layers outside 2..10, a resolution that is not 640 or 1024, a priority outside -9..9 ..."),
              (404, "not_found", "no such model; a continue_from or upload:<name> that is not here (error.field names which)"), (409, "conflict", "the model is disabled, or none that can do it is enabled (never retry as is)"),
              (409, "busy", "queue: false and the job would not start at once (retryable)"),
              NOT_DOWNLOADED,
              (499, "cancelled", "stopped by <kind>.cancel"), (502, "unavailable", "the kind's server did not start or answer"),
              (503, "no_room", "the model's cards have no room for it (other work that is not idle holds them; idle models there are stopped for it at once). A job waits for the room up to 30 minutes first - stage waiting, waiting_for says who holds the card - then fails with this; image.ocr and voices.design wait 90 s. Also a loaded engine whose card another process holds too much of for this request (video.upscale on SeedVR2 or FlashVSR: \"needs N GiB more on <card> and it has M free\" - idle models on its card are stopped for it and the request sent once more first; a size more than the card has in all is invalid_params). A job the card runs out of memory for while it runs (the runtime's out of device memory: another engine's work grew there, or the request needs more than the room beside the model, e.g. a 2048 x 2048 picture) is no_room too: it runs once more after 10 s, then fails. Retryable (another box may have the room)"),
              (504, "timeout", "wait: still running after an hour (the job goes on: <kind>.status {label})")],
        "llm.chat" => &[(400, "invalid_params", "the chat server refused the request"), NOT_DOWNLOADED, (502, "unavailable", "the chat server does not answer"),
                        (503, "no_room", "the model is not loaded and its cards have no room for it (work that is not idle holds them; idle picture, sound and video work is stopped for it at once): retryable")],
        "audio.voices.add" => &[(400, "invalid_params", "a bad name, a recording shorter than 3 s or not decodable"), (409, "conflict", "replace over a voice another owner has")],
        "audio.voices.remove" => &[(404, "not_found", "no saved voice of that name"), (409, "conflict", "the voice has an owner and the request names another")],
        "image.status" | "audio.status" | "model3d.status" => &[(400, "invalid_params", "neither label nor reentrant_id (<kind>.jobs lists them)"), (404, "not_found", "no job by that label or reentrant_id")],
        "image.queue.move" | "audio.queue.move" | "image.queue.pause" | "image.queue.resume" | "audio.queue.pause" | "audio.queue.resume"
        | "model3d.queue.move" | "model3d.queue.pause" | "model3d.queue.resume" => &[(404, "not_found", "label / reentrant_id: no waiting job by it")],
        "model3d.tool" => &[(400, "invalid_params", "an op it does not know, faces missing for decimate, or a mesh that does not read"), (404, "not_found", "file: no GLB of that name here")],
        "image.upload" | "audio.upload" | "model3d.upload" => &[(400, "invalid_params", "a name of another type, data not base64, empty, or not a picture / recording / mesh that decodes (a picture over 40 MP)")],
        "image.cancel" | "audio.cancel" | "model3d.cancel" => &[(404, "not_found", "no job with that label or reentrant_id at all (the message names which); an ended one answers 200 already_ended")],
        "system.files.stat" => &[(400, "invalid_params", "kind is not image, audio, video, model3d, voice or blob, or name is not a plain file name"), (404, "not_found", "no such file")],
        "system.files.get" => &[(400, "invalid_params", "kind is not image, audio, video, model3d, voice or blob, name is not a plain file name, or offset is past the end"),
                                (404, "not_found", "no such file (gone: a retry of the request that made it may bring it back)"), (409, "conflict", "a clip's file while no video model is enabled")],
        "blob.stat" => &[(400, "invalid_params", "id is not 32 lowercase hex digits")],
        "blob.delete" => &[(400, "invalid_params", "id is not 32 lowercase hex digits"), (404, "not_found", "no such blob")],
        "system.files.delete" => &[(400, "invalid_params", "kind, or a name that is not a clip, upload, picture or sound"), (404, "not_found", "no such file"),
                                   (409, "busy", "video: the clip is being made (video.cancel first)")],
        _ => &[],
    }
}

/// A request naming a model a card offers that is not downloaded (pulls.rs), with NS_AUTO_PULL off
pub const NOT_DOWNLOADED: (u16, &str, &str) = (409, "model_not_downloaded",
    "the model named is one a card offers but is not downloaded: error.model, error.bytes, error.fits (the room on the folder it would go to), error.pull (system.models.pull fetches it). With NS_AUTO_PULL on the request downloads it and waits instead (a job's stage downloading)");

/// The error every method that starts work may give besides its own (maint.rs's starts_work)
pub const MAINTENANCE: (u16, &str, &str) = (503, "maintenance", "maintenance mode is on (system.maintenance): refused with the notice (error.maintenance) and error.retry_after_s; retryable");

pub const DRAINING: (u16, &str, &str) = (503, "draining", "the server is draining for a restart (system.drain_and_shutdown): new work refused, error.retry_after_s (60); retryable");

/// What every answer's error code means
pub const CODES: &str = "Every /rpc answer is the envelope: {\"ok\": true, \"result\": ...} or {\"ok\": false, \"error\": {code, message, retryable, status, method, field}}, \
always with HTTP 200 - errors too (401, an unknown method, a body too large to read). Read ok and error.code: error.status is the code's number by convention, \
in the body so another transport carries the same envelope. Only the file routes (/v1/.../files/..., the OpenAI routes) answer with HTTP statuses. \
A job's failure (image/audio status, a failed submit replayed) has the same error object. \
Error codes (error.code, error.status by convention): invalid_request 400 (not POST, a query string, the body is not a JSON object), request_too_large 400 (over 256 MiB), invalid_params 400, \
unauthorized 401, not_found 404 (also an unknown method), conflict 409 (a model disabled, none of the kind enabled, a name taken), \
busy 409 (video.generate while a clip is made, or an image / audio job that would wait, without queue: true), not_running 409 (video.cancel with nothing running), \
model_not_downloaded 409 (the model named is a card's that is not downloaded: error.model, error.bytes, error.fits, error.pull = system.models.pull; NS_AUTO_PULL fetches it instead), \
cancelled 499 (image.cancel / audio.cancel stopped it), unavailable 502 (the kind's server does not answer), \
no_room 503 (the model's cards are held by work that is not idle, by a pin or by a hold; idle models neither pinned nor held are stopped for it first; the message names each card and holder, \"pinned: X (unpin to free the room)\", \"held by rsvp_s: X (until its hold ends: X N s)\"), \
wait_too_long 503 (max_willing_to_wait_s: error.eta, error.max_willing_to_wait_s, and error.waited_s when it was withdrawn at the limit; retryable), \
maintenance 503 (system.maintenance is on: what starts work - chat, generation, edits, speech, system.load / enable - is refused; error.maintenance has the notice, \
error.retry_after_s when to try again; status, listings and cancels answer as always), \
draining 503 (system.drain_and_shutdown stands: the same work is refused while what runs finishes and serve restarts; error.retry_after_s 60), timeout 504, internal 500. \
Every error has retryable: true for no_room, wait_too_long, maintenance, draining, unavailable, timeout and video's busy (the same call may work later), false otherwise \
(change the request: a bad value, a disabled or missing model, a cancel).";

/// The label convention the video methods share
pub const LABELS: &str = "Every job-making request takes a title (120 characters at most): a name for people, shown in the lists in place of the label and answered as title; never matched on.\n\n\
Video labels: \"<series> NN/MM: text\" (\"Harbour 03/12: the lamp\"). NN orders video.timeline (the edit order); \
the series (the text before NN) is where the anchors prev / prev_cam / first / first_cam look, and the project when the request names none. \
video.cancel, video.queue.move and video.queue.remove name clips by label.\n\n\
Jobs: image.generate, image.edit, image.upscale, image.vectorize, image.svg, image.remove_background, image.layers, image.describe, video.upscale and video.control with control depth (in the image queue), audio.generate, audio.speak, audio.transcribe, audio.edit, audio.isolate and audio.styletransfer run as jobs here - the call can drop and the job goes on; \
label one (else its id is its label), read it with <kind>.status {label} (stage and waiting_for say what it waits for), list them with <kind>.jobs, \
stop it with <kind>.cancel {label}; wait: false answers at once. A kind makes as many jobs at once as it has servers (one a card); the rest wait \
in a queue as video's: priority, held, project and batch on submit, <kind>.queue.list / move / pause / resume. \
Pictures, recordings and meshes used again (an init picture, edit references, a voice sample) are sent once as raw bytes (POST /rpc/blob.upload, no base64) \
and named as \"blob:<id>\" after (the id is the XXH3-128 hash of the bytes; <kind>.upload and \"upload:<name>\" still work, deprecated). Every file an \
answer links also has its blob id, data[].id: POST /rpc/blob.download {id} is its bytes. response_format \"blob\" asks for ids only (no base64); b64_json and wav are deprecated. \
A video method's pictures, clips and sounds (first_frame, ref_images, control_video, ref_audios ...) take \"blob:<id>\" too, and a finished clip's answer has file_id (POST /rpc/blob.download {id, offset, length}). \
reentrant_id (every generate, video's too): a submit naming the id of a job queued, running or done gets that job back, nothing new is started, past any max_willing_to_wait_s \
(a failed or cancelled one is made again).";

/// The two non-JSON methods' paths for the document (blob.rs): raw bytes in (blob.upload) and out (blob.download), both POST.
/// blob.stat and blob.delete are ordinary methods (methods.rs) and are made like the rest
pub fn blob_paths(token: &str, host: &str, https: bool) -> Vec<(String, Value)> {
    let k = if https { "k" } else { "" };
    let scheme = if https { "https" } else { "http" };
    let hdr = |d: &str| json!({"description": d, "schema": {"type": "string"}});
    let envelope = |ok: Value| json!({"type": "object", "properties": {"ok": {"type": "boolean"}, "result": ok,
        "error": {"type": "object", "properties": {"code": {"type": "string"}, "message": {"type": "string"}, "retryable": {"type": "boolean"}, "status": {"type": "integer"}, "method": {"type": "string"}}}}});
    let meta = envelope(json!({"type": "object", "properties": {
        "id": {"type": "string"}, "type": {"type": "string", "description": "image/png, image/jpeg, image/webp, audio/wav, audio/mpeg, audio/flac, audio/ogg, audio/mp4, model/gltf-binary, model/obj, video/mp4"},
        "size": {"type": "integer"}, "name": {"type": "string"}, "created": {"type": "number"}, "ref": {"type": "string", "description": "blob:<id>: what a request field takes"},
        "new": {"type": "boolean", "description": "false: the store already had these bytes"}}}));
    let up = json!({"tags": ["blob"], "operationId": "blob.upload", "summary": "Keep a file: its raw bytes in the body (no base64, no JSON), its id back",
        "description": "Body: the file's bytes. Content-Type: its media type (application/octet-stream or none: sniffed from the bytes). X-Blob-Name: a file name for people (optional). \
The bytes are checked as the type says (a picture decodes, a recording decodes, a mesh reads). The id is the XXH3-128 hash of the bytes: the same bytes are one blob - \
a second upload answers new: false with the same id and writes nothing. Request fields that take a picture, recording or mesh take blob:<id> (or the bare id). \
One of the two /rpc methods whose body or answer is not JSON; it is POST like the rest and answers HTTP 200 with the /rpc envelope: ok true, with the id also in the X-Blob-Id header, or ok false with error.status (400 an empty body, bytes that are not what Content-Type says or do not decode; 401; 415 a type a blob cannot be).",
        "requestBody": {"required": true, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
                                                      "image/png": {"schema": {"type": "string", "format": "binary"}}, "audio/wav": {"schema": {"type": "string", "format": "binary"}}}},
        "parameters": [{"name": "X-Blob-Name", "in": "header", "required": false, "schema": {"type": "string"}, "description": "a file name for people (the last path part is kept, 120 characters)"}],
        "responses": {"200": {"description": "{\"ok\": true, \"result\": {id, type, size, name, created, ref, new}} with X-Blob-Id: <id>; or {\"ok\": false, \"error\": ...} (no X-Blob-Id)",
                              "headers": {"X-Blob-Id": hdr("the id (only when ok is true)")}, "content": {"application/json": {"schema": meta}}}},
        "x-errors": [{"status": 400, "code": "invalid_request", "when": "empty body, bytes that are not what Content-Type says, or that do not decode"},
                     {"status": 401, "code": "unauthorized", "when": "no or a wrong token"}, {"status": 415, "code": "unsupported_media_type", "when": "a type a blob cannot be, or bytes of none"}],
        "security": [{"bearer": []}],
        "x-curl": format!("curl -s{k} -X POST {scheme}://{host}/rpc/blob.upload -H 'Authorization: Bearer {token}' -H 'Content-Type: image/png' -H 'X-Blob-Name: hero.png' --data-binary @hero.png -i")});
    let down = json!({"tags": ["blob"], "operationId": "blob.download", "summary": "A blob's raw bytes (all of them, or offset and length of them)",
        "description": "Success: HTTP 200 and the file's raw bytes - Content-Type is the file's type, Content-Length the bytes sent, X-Blob-Id its id, X-Blob-Size the whole file's size, \
X-Blob-Offset where these bytes start, X-Blob-Name its name when ASCII. offset (default 0) and length (default: to the end) replace HTTP Range; an offset at or past the end is an error. \
Failure: the /rpc envelope as JSON (Content-Type: application/json, no X-Blob-Id): a client tells success by the X-Blob-Id header (blobs are never JSON types).",
        "requestBody": {"required": true, "content": {"application/json": {"schema": {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "string", "pattern": "^[0-9a-f]{32}$", "description": "the blob's id: the XXH3-128 hash of its bytes, 32 lowercase hex digits"},
            "offset": {"type": "integer", "minimum": 0, "description": "the first byte (default 0)"},
            "length": {"type": "integer", "minimum": 1, "description": "how many bytes (default: to the end)"}}}, "example": {"id": "0123456789abcdef0123456789abcdef", "offset": 0, "length": 1048576}}}},
        "responses": {"200": {"description": "the bytes; or, on an error, {\"ok\": false, \"error\": ...} as application/json without X-Blob-Id",
                              "headers": {"X-Blob-Id": hdr("the id"), "X-Blob-Size": hdr("the whole file's size in bytes"), "X-Blob-Offset": hdr("the offset of the first byte sent"),
                                          "X-Blob-Name": hdr("the name, when ASCII"), "Content-Length": hdr("the bytes sent")},
                              "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}, "application/json": {"schema": envelope(json!({}))}}}},
        "x-errors": [{"status": 400, "code": "invalid_params", "when": "id is not 32 lowercase hex digits, or offset is at or past the end, or length is under 1"},
                     {"status": 401, "code": "unauthorized", "when": "no or a wrong token"}, {"status": 404, "code": "not_found", "when": "no such blob (never kept, deleted, or its file was)"}],
        "security": [{"bearer": []}],
        "x-curl": format!("curl -s{k} -X POST {scheme}://{host}/rpc/blob.download -H 'Authorization: Bearer {token}' -H 'Content-Type: application/json' -d '{{\"id\": \"<id>\"}}' -o out.wav")});
    vec![("/rpc/blob.upload".into(), json!({"post": up})), ("/rpc/blob.download".into(), json!({"post": down}))]
}

#[cfg(test)]
mod tests {
    use super::super::methods::methods;

    #[test]
    fn every_schema_parses() {
        // every method's answer is described here (its request is its struct's, methods.rs)
        for m in methods() {
            let op = m.full();
            let r = super::result(op).unwrap_or_else(|| panic!("{op}: no answer described"));
            serde_json::from_str::<serde_json::Value>(&r).unwrap_or_else(|e| panic!("{op} result: {e}"));
        }
        let w: serde_json::Value = serde_json::from_str(&super::result("video.wait").unwrap()).unwrap();
        assert!(w["properties"]["changed"].is_object() && w["required"][0] == "changed");
    }

    #[test]
    fn layers_answer_its_run_as_run() {
        // a job's answer comes through jobs::neutral, which names the server's `nextsycl` block `run`: the schema (and
        // docs/api/image-layers.md) say what the caller gets
        let v: serde_json::Value = serde_json::from_str(super::LAYERS).unwrap();
        let p = &v["properties"];
        assert!(p.get("nextsycl").is_none(), "image.layers: /rpc answers `run`, not `nextsycl`");
        for k in ["seconds", "wh", "steps", "seed"] {
            assert!(p["run"]["properties"][k].is_object(), "image.layers run.{k}");
        }
        let doc = include_str!("../../../../docs/api/image-layers.md");
        assert!(doc.contains(r#""run": {"seconds""#) && !doc.contains(r#""nextsycl": {"seconds""#), "docs/api/image-layers.md: the answer's run block");
    }
}
