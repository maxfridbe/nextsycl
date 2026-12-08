//! The front door's OpenAI-compatible routes (`/v1/...`, behind the token, rpcgen `#[route]`): each to the switcher or
//! the kind's server for the model the request names, a file from where it is kept. The table is what `api` serves
//! after the token and maintenance checks, what the OpenAPI document (`openapi`) lists of the enabled kinds and what
//! docs/api/v1.openapi.yml is. The bodies are the kinds' servers' own (a route here passes the request on as it came:
//! `Given`, read as before) and the answers theirs too, typed with the `nextsycl` block they carry.

use std::sync::Arc;

use rpcgen::{route, routes, RouteError, RouteReply, Rpc, Sent};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::super::{registry, Home};
use super::{file_type, vectorizes, Fail};
use crate::audio::routes::{AudioSpeechBody, AudioTranscriptionsBody, Sound, Transcript};
use crate::http::{self, Request};
use crate::image::routes::{ImageEditsBody, ImageGenerationsBody, Pictures};
use crate::page::{Cx, FileName, Given};
use crate::serve::routes::{ChatBody, ChatCompletion};

/// An enabled model, as OpenAI lists them (with its kind and title)
#[derive(Serialize, Deserialize, Rpc)]
pub struct DoorModel {
    pub id: String,
    /// model
    pub object: String,
    pub owned_by: String,
    pub created: i64,
    /// llm, image or audio
    pub kind: String,
    /// its title
    pub name: Option<String>,
}

/// OpenAI's list: the enabled chat, image and audio models
#[derive(Serialize, Deserialize, Rpc)]
pub struct DoorModels {
    /// list
    pub object: String,
    pub data: Vec<DoorModel>,
}

/// The model a live conversation is with (OpenAI Realtime's query)
#[derive(Serialize, Deserialize, Rpc)]
pub struct RealtimeQuery {
    /// a full-duplex speech model (a card whose speech list says realtime); none: the loaded or first enabled one
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// Whether a kind has a model enabled (409 otherwise)
fn need(h: &Arc<Home>, k: &str) -> Result<(), Fail> {
    if h.kinds_on(&h.models()).contains(&k) { Ok(()) } else { Err((409, format!("no {k} model is enabled"))) }
}

/// The image and audio servers answer OpenAI's routes under /internal_api/ (only this door calls them)
fn pass_inside(cx: &mut Cx, t: &http::Target) -> Result<(), Fail> {
    let target = format!("/internal_api{}", cx.req.target);
    http::forward_to(&mut cx.s, t, &cx.req, &target).map_err(|e| (502, e))
}

/// The enabled chat, image and audio models
#[route(get = "/v1/models", tags = "openai")]
fn models(h: &Arc<Home>, _cx: &mut Cx) -> Result<DoorModels, Fail> {
    let data = h.models().iter().filter(|m| m["enabled"] != false && matches!(registry::kind_of(m), "llm" | "image" | "audio")).map(|m| DoorModel {
        id: m["id"].as_str().unwrap_or("").into(), object: "model".into(), owned_by: "nextsycl".into(), created: 0,
        kind: registry::kind_of(m).into(), name: m["title"].as_str().map(str::to_string),
    }).collect();
    Ok(DoorModels { object: "list".into(), data })
}

/// Chat (stream: true for server-sent events; tools), to the chat model named (its X-Keep-Up-S header keeps it loaded that long after); a picture-to-SVG model (unlimited-svg): the picture an image_url part of the last user message (a data: URL or upload:<name>), the SVG the answer
#[route(post = "/v1/chat/completions", tags = "openai", produces = "application/json, text/event-stream",
        example = r#"{"messages": [{"role": "user", "content": "Hello"}], "stream": false}"#)]
fn chat(h: &Arc<Home>, cx: &mut Cx, req: Given<ChatBody>) -> Result<Sent<ChatCompletion>, Fail> {
    let all = h.models();
    let model = req.0["model"].as_str().map(str::to_string);
    // a picture-to-SVG model (unlimited-svg): its image server answers OpenAI's chat itself (the picture an image_url
    // part; "upload:<name>" read in here as a data: URL), streamed or whole
    if let Some(id) = model.as_deref().filter(|m| all.iter().any(|x| x["id"] == *m && registry::kind_of(x) == "image" && vectorizes(x))) {
        let mut body: Value = serde_json::from_slice(&cx.req.body).map_err(|e| (400u16, format!("the body is not JSON: {e}")))?;
        for m in body["messages"].as_array_mut().into_iter().flatten() {
            for p in m["content"].as_array_mut().into_iter().flatten() {
                let up = p["image_url"]["url"].as_str().and_then(|u| u.strip_prefix("upload:")).map(str::to_string);
                if let Some(n) = up {
                    // the file the upload is, read here (this one's server takes a data: URL in a chat message)
                    let named = h.uploads_in("image.svg", &json!({"image": format!("upload:{n}")}))?.map(|v| v["image"].clone()).unwrap_or_default();
                    let bytes = crate::media::bytes(named.as_str().unwrap_or("")).map_err(|e| (400u16, format!("image_url: {e}")))?;
                    p["image_url"]["url"] = json!(format!("data:application/octet-stream;base64,{}", http::base64(&bytes)));
                }
            }
        }
        let t = h.ensure(id)?;
        let fwd = http::with_body(&cx.req, serde_json::to_vec(&body).unwrap_or_default());
        // the image server's own chat route, internal (only this door calls it)
        http::forward_to(&mut cx.s, &t, &fwd, "/internal_api/v1/chat/completions").map_err(|e| (502, e))?;
        return Ok(Sent::new());
    }
    // a card's model not downloaded is said as such (chat_target refuses or fetches it), not "none enabled"
    if !model.as_deref().is_some_and(|m| h.not_downloaded(m).is_some()) {
        need(h, "llm")?;
    }
    let t = h.chat_target(model.as_deref())?;
    let r = http::forward(&mut cx.s, &t, &cx.req).map_err(|e| (502, e));
    if let Some(secs) = crate::switch::keep_up_s(&cx.req.head) {
        if let Some(id) = h.chat_loaded(&h.models()) {
            h.keep_chat(&id, secs);
        }
    }
    r.map(|_| Sent::new())
}

/// A picture, an edit or a sound's request to the kind's server for the model it names (a JSON field, or a multipart
/// part): a card's model not downloaded refused (409 model_not_downloaded) or, with NS_AUTO_PULL, fetched first;
/// OpenAI's own names (dall-e-3, tts-1 ...) mean "the kind's model"; speech with a voice, a recording or speakers and
/// no model of ours named: the speech model for it
fn to_kind(h: &Arc<Home>, cx: &mut Cx, kind: &str) -> Result<(), Fail> {
    let req: &Request = &cx.req;
    let ctype = http::header(&req.head, "content-type").unwrap_or_default();
    let named = if let Some(b) = ctype.split("boundary=").nth(1) {
        http::multipart(&req.body, b.trim_matches('"')).ok()
            .and_then(|ps| ps.into_iter().find(|p| p.name == "model").map(|p| String::from_utf8_lossy(&p.data).trim().to_string()))
    } else {
        serde_json::from_slice::<Value>(&req.body).ok().and_then(|v| v["model"].as_str().map(str::to_string))
    };
    let fetched = named.as_deref().filter(|n| h.not_downloaded(n).is_some()).map(str::to_string);
    if let Some(n) = &fetched {
        h.need_downloaded(n, None, true)?;
    }
    if fetched.is_none() {
        need(h, kind)?;
    }
    let all = h.models();
    let named = named.filter(|n| all.iter().any(|m| m["id"] == n.as_str()));
    let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
    let has = |k: &str| body[k].as_str().is_some_and(|v| !v.is_empty());
    let many = ["speakers", "voices", "ref_audios"].iter().any(|k| body[*k].as_array().is_some_and(|a| !a.is_empty()));
    let id = if kind == "audio" && named.is_none() && (has("voice") || has("ref_audio") || many) {
        h.speech_model(&body, &all)?
    } else {
        h.pick(kind, &json!({"model": named}), &all)?
    };
    let t = h.ensure(&id)?;
    pass_inside(cx, &t)
}

/// Pictures (OpenAI's images API, and ours: steps, seed, sampler, schedule, cfg, negative_prompt, loras, options), to the image model named
#[route(post = "/v1/images/generations", tags = "openai", example = r#"{"prompt": "a lighthouse at dusk", "size": "1024x1024"}"#)]
fn generations(h: &Arc<Home>, cx: &mut Cx, _req: Given<ImageGenerationsBody>) -> Result<Sent<Pictures>, Fail> {
    to_kind(h, cx, "image").map(|_| Sent::new())
}

/// Edits: multipart (image, image[] ...) or JSON images, to the image model named
#[route(post = "/v1/images/edits", tags = "openai", body = "json, multipart", form = "ImageEditsBody",
        example = r#"{"prompt": "make it night", "images": ["data:image/png;base64,..."]}"#)]
fn edits(h: &Arc<Home>, cx: &mut Cx) -> Result<Sent<Pictures>, Fail> {
    to_kind(h, cx, "image").map(|_| Sent::new())
}

/// A song (input: the lyrics, instructions: the music) or speech (input: the text; voice, language, instructions, ref_audio, ref_text, speakers): response_format wav, pcm (16-bit mono 24 kHz), mp3, opus, aac, flac or url; pcm and the encoded formats are sent as the sound is made (Transfer-Encoding: chunked, as OpenAI's), wav with stream: true; speed 0.25-4; input may be a list of texts, said in turn as one stream (gap seconds between); stream_format sse sends speech.audio.delta events
#[route(post = "/v1/audio/speech", tags = "openai",
        produces = "application/json, audio/wav, audio/mpeg, audio/ogg, audio/aac, audio/flac, audio/L16, text/event-stream",
        example = r#"{"instructions": "warm folk", "input": "[verse]\nRiver runs slow", "response_format": "url"}"#)]
fn speech(h: &Arc<Home>, cx: &mut Cx, _req: Given<AudioSpeechBody>) -> Result<Sent<Sound>, Fail> {
    to_kind(h, cx, "audio").map(|_| Sent::new())
}

/// A recording written down, to the recogniser (OpenAI's whisper-1, or no name: the one here); JSON only, no multipart form
#[route(post = "/v1/audio/transcriptions", tags = "openai")]
fn transcriptions(h: &Arc<Home>, cx: &mut Cx, req: Given<AudioTranscriptionsBody>) -> Result<Sent<Transcript>, Fail> {
    need(h, "audio")?;
    let all = h.models();
    // OpenAI's whisper-1 (or no name): the recogniser here
    let named = req.0["model"].as_str().filter(|n| all.iter().any(|m| m["id"] == *n));
    let id = h.recogniser(&json!({"model": named}), &all)?;
    let t = h.ensure(&id)?;
    pass_inside(cx, &t).map(|_| Sent::new())
}

/// A live voice conversation: a WebSocket (Upgrade: websocket) of OpenAI Realtime's events - session.update, input_audio_buffer.append (pcm16 24 kHz, g711, or pcm_f32le), response.* with the model's speech and text as made; barge-in, tool calls; the token as Authorization or the sub-protocol openai-insecure-api-key.<token> (docs/api/realtime.md)
#[route(get = "/v1/realtime", tags = "openai")]
fn realtime(h: &Arc<Home>, cx: &mut Cx, _req: Given<RealtimeQuery>) -> Result<Sent, Fail> {
    if !http::is_upgrade(&cx.req.head) {
        return Err((400, "/v1/realtime is a WebSocket: connect with Upgrade: websocket".into()));
    }
    need(h, "audio")?;
    let all = h.models();
    let query = cx.req.target.split_once('?').map_or("", |(_, q)| q).to_string();
    let named = query.split('&').find_map(|kv| kv.strip_prefix("model=")).map(str::to_string).filter(|n| all.iter().any(|m| m["id"] == n.as_str()));
    let live: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "audio" && m["enabled"] != false
        && m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == "realtime"))).collect();
    let id = match named {
        Some(n) => h.pick("audio", &json!({"model": n}), &all)?,
        None => h.loaded_of("audio").into_iter().find(|l| live.iter().any(|m| m["id"] == l.as_str()))
            .or_else(|| live.first().and_then(|m| m["id"].as_str().map(str::to_string)))
            .ok_or((409, "no full-duplex speech model is enabled (a card whose speech list says realtime: sophon-realtime-32b-flash, haru-4b)".to_string()))?,
    };
    let t = h.ensure(&id)?;
    let target = if query.is_empty() { "/internal_api/v1/realtime".to_string() } else { format!("/internal_api/v1/realtime?{query}") };
    http::splice(&cx.s, &t, &cx.req, &target).map_err(|e| (502, e))?;
    Ok(Sent::new())
}

/// A picture or a song from the directory, by the door itself (no server need run); gone: a 404 that says a retry of
/// the request that made it may bring it back
fn kept_file(h: &Arc<Home>, cx: &mut Cx, kind: &str, name: &str) -> Result<Sent, Fail> {
    let name = name.split('?').next().unwrap_or("");
    let found = crate::files::plain(name).and_then(|n| file_type(kind, n).map(|t| (n, t)))
        .and_then(|(n, t)| std::fs::read(h.out_dir(kind).join(n)).ok().map(|b| (b, t)));
    let Some((b, t)) = found else {
        http::respond(&mut cx.s, 404, &json!({"error": format!("no file {name}"), "code": "not_found", "retryable": true}));
        return Ok(Sent::new());
    };
    let cache = "Cache-Control: max-age=31536000, immutable\r\nAccept-Ranges: bytes\r\n";
    match crate::audio::range(&cx.req.head, b.len()) {
        Some((a, z)) => http::respond_bytes(&mut cx.s, 206, t, &b[a..=z], &format!("{cache}Content-Range: bytes {a}-{z}/{}\r\n", b.len())),
        None => http::respond_bytes(&mut cx.s, 200, t, &b, cache),
    }
    Ok(Sent::new())
}

/// A picture an answer links (data[].url of image.generate / image.edit); deprecated: system.files.get
#[route(get = "/v1/images/files/{name}", tags = "files", produces = "image/png, video/mp4", ranges = true)]
fn image_file(h: &Arc<Home>, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    kept_file(h, cx, "image", &req.name)
}

/// A song or speech an answer links (data[].url of audio.generate / audio.speak); deprecated: system.files.get
#[route(get = "/v1/audio/files/{name}", tags = "files", produces = "audio/wav", ranges = true)]
fn audio_file(h: &Arc<Home>, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    kept_file(h, cx, "audio", &req.name)
}

/// A mesh an answer links (data[].url of model3d.generate / model3d.rig; a splatting model's: 3D Gaussian splats, <file>.ply), or its picture (.png) or record (.json); deprecated: system.files.get
#[route(get = "/v1/model3d/files/{name}", tags = "files", produces = "model/gltf-binary, application/octet-stream, image/png, application/json")]
fn model3d_file(h: &Arc<Home>, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    // from the directory (a tool's result needs no 3D server running)
    let name = req.name.as_str();
    let kind = match name.rsplit('.').next() {
        Some("glb") => "model/gltf-binary",
        Some("ply") => "application/octet-stream",
        Some("png") => "image/png",
        Some("json") => "application/json",
        _ => return Err((404, format!("no file {name}"))),
    };
    let plain = crate::files::plain(name).ok_or_else(|| (404, format!("no file {name}")))?;
    let b = std::fs::read(h.out_dir("model3d").join(plain)).map_err(|_| (404, format!("no file {name}")))?;
    http::respond_bytes(&mut cx.s, 200, kind, &b, "Cache-Control: max-age=31536000, immutable\r\n");
    Ok(Sent::new())
}

/// A finished clip: <clip>.mp4 (video.jobs.list's file, video.status's and video.timeline's file URLs); also <clip>.preview.png (video.status's preview while it samples), <clip>.last.png (a clip's last frame) and a film's live HLS playlist and segments; byte ranges; deprecated: system.files.get
#[route(get = "/v1/video/files/{name}", tags = "files", produces = "video/mp4, image/png", ranges = true)]
fn video_file(h: &Arc<Home>, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    // a clip in the studio's output (its /out/ route; a Range header passed on for seeking)
    need(h, "video")?;
    let name = req.name.as_str();
    let still = name.ends_with(".preview.png") || name.ends_with(".last.png");
    // a film's live HLS playlist and its segments (video.roll)
    let live = name.contains(".live.") && (name.ends_with(".m3u8") || name.ends_with(".m4s"));
    if name.is_empty() || name.contains('/') || !(name.ends_with(".mp4") || still || live) {
        return Err((404, format!("no clip {name}")));
    }
    let head = String::from_utf8_lossy(&cx.req.head).into_owned();
    let range = head.split("\r\n").find(|l| l.split(':').next().is_some_and(|k| k.trim().eq_ignore_ascii_case("range")));
    let up = format!("GET /internal_api/out/{name} HTTP/1.1\r\nHost: studio\r\n{}Connection: close\r\n\r\n", range.map(|r| format!("{r}\r\n")).unwrap_or_default());
    let req = Request { method: "GET".into(), path: format!("/internal_api/out/{name}"), target: format!("/internal_api/out/{name}"), head: up.into_bytes(),
                        origin: None, host: None, scheme: "http", body: Vec::new() };
    http::forward(&mut cx.s, &h.target("video"), &req).map_err(|e| (502, e))?;
    Ok(Sent::new())
}

/// A finished clip's 240-pixel still, 5 s in (video.timeline's thumb); deprecated: system.files.get
#[route(get = "/v1/video/thumbs/{name}", tags = "files", produces = "image/webp")]
fn video_thumb(h: &Arc<Home>, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    need(h, "video")?;
    let name = req.name.as_str();
    if name.is_empty() || name.contains('/') || !name.ends_with(".webp") {
        return Err((404, format!("no still {name}")));
    }
    let req = Request { method: "GET".into(), path: format!("/internal_api/thumb/{name}"), target: format!("/internal_api/thumb/{name}"),
                        head: format!("GET /internal_api/thumb/{name} HTTP/1.1\r\nHost: studio\r\nConnection: close\r\n\r\n").into_bytes(),
                        origin: None, host: None, scheme: "http", body: Vec::new() };
    http::forward(&mut cx.s, &h.target("video"), &req).map_err(|e| (502, e))?;
    Ok(Sent::new())
}

/// A saved voice's sample (audio.voices.list's sample); deprecated: system.files.get
#[route(get = "/v1/audio/voices/{name}", tags = "files", produces = "audio/wav")]
fn voice_sample(h: &Arc<Home>, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    let name = req.name.trim_end_matches(".wav");
    let b = h.voices().sample_path(name).and_then(|f| std::fs::read(f).ok()).ok_or_else(|| (404, format!("no saved voice {name}")))?;
    http::respond_bytes(&mut cx.s, 200, "audio/wav", &b, "Cache-Control: no-cache\r\n");
    Ok(Sent::new())
}

routes![sync Arc<Home>, Cx, Fail; models, chat, generations, edits, speech, transcriptions, realtime, image_file, audio_file, model3d_file,
        video_file, video_thumb, voice_sample];

/// The table, made once
pub(crate) fn table() -> &'static [rpcgen::SyncRoute<Arc<Home>, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<Arc<Home>, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described
pub(crate) fn infos() -> Vec<rpcgen::RouteInfo> {
    crate::page::infos(table())
}

/// The kind a route is for (the live document lists a kind's routes while a model of it is enabled); none: always listed
pub(crate) fn kind_of(path: &str) -> Option<&'static str> {
    [("/v1/chat/", "llm"), ("/v1/images/", "image"), ("/v1/audio/", "audio"), ("/v1/realtime", "audio"), ("/v1/model3d/", "model3d"), ("/v1/video/", "video")]
        .iter().find(|(p, _)| path.starts_with(p)).map(|(_, k)| *k)
}

/// Serves an OpenAI-compatible request: Err with the status and words when it fails (the caller words it as OpenAI
/// does), a route not here among them. A body is passed on as it came.
pub(crate) fn serve(h: &Arc<Home>, cx: &mut Cx) -> Result<(), Fail> {
    let Some((r, params)) = rpcgen::find_route(table(), &cx.req.method, &cx.req.path) else {
        return Err((404, format!("no route {} {} (GET /openapi.yml)", cx.req.method, cx.req.path)));
    };
    let query = cx.req.target.split_once('?').map(|q| q.1.to_string()).unwrap_or_default();
    // a body that is no JSON object is the kind's server's to refuse (it was passed on before the table)
    let body = if r.info.body == rpcgen::Body::Json && serde_json::from_slice::<Value>(&cx.req.body).is_ok_and(|v| v.is_object()) { cx.req.body.clone() } else { Vec::new() };
    match r.call(h, cx, params, &query, &body) {
        Ok(RouteReply::Json(v)) => {
            http::respond(&mut cx.s, 200, &v);
            Ok(())
        }
        Ok(RouteReply::Sent) => Ok(()),
        Err(RouteError::Payload(b)) => Err((400, b.0)),
        Err(RouteError::Answer(m)) => Err((500, m)),
        Err(RouteError::Handler(f)) => Err(f),
    }
}
