//! The audio server's routes (rpcgen `#[route]`): what it serves, what wfe/audio calls (`src/gen/routes.ts`) and
//! what docs/api/audio.openapi.yml lists, all from this table. Every route but /health is internal
//! (docs/api-standard.md). The bodies the front door relays are its methods' requests (home/methods.rs: audio.edit's,
//! audio.isolate's, audio.transcribe's), taken as they came (`Given`: the handlers read and check them as before);
//! /internal_api/v1/audio/speech makes a song or speech, as the model is, so it takes both (AudioSpeechBody). A route
//! that may end the server after its answer (a GPU error, memory grown: maybe_retire) writes the answer itself first.

use std::sync::atomic::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

use rpcgen::{route, routes, Checked, Rpc, Sent, Untyped};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::{err, streamed, AudioServer, Out};
use crate::home::methods::{AudioEditReq, AudioIsolateReq, AudioStyletransferReq};
use crate::page::{CancelReq, Cancelled, Cx, Fail, FileName, Given, Gpu, Health, ModelList};

/// What /internal_api/v1/audio/speech takes: a song (a song model: input the lyrics, instructions the music) or speech
/// (a speech model: input the text; voice, language, instructions, ref_audio, ref_text, speakers ...), as the model this
/// server runs is
#[derive(Serialize, Deserialize, Rpc)]
pub struct AudioSpeechBody {
    /// a song: the lyrics ([verse] / [chorus] tags on lines of their own; empty: instrumental; also as lyrics); speech: the text to say (required; also as text), or a list of texts said in turn as one stream (the same voice and seed, `gap` seconds between)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Value>,
    /// a list of texts: the silence between them in seconds, 0-5 (0.3 by default)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0.0, max = 5.0, default = 0.3)]
    pub gap: Option<f64>,
    /// the rate of the sound in Hz, 8000-96000 (pcm: 24000 by default, OpenAI's; else the engine's), said in X-Sample-Rate
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 8000, max = 96000)]
    pub sample_rate: Option<i64>,
    /// true (or stream_format) sends a wav as it is made (unknown lengths)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// audio (the audio bytes, streamed) or sse (speech.audio.delta events, then speech.audio.done with the file's link)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_format: Option<String>,
    /// a song: the music - genre, mood, tempo, instruments, voice (required unless a recording is given; also as prompt or description); speech: how to say it, the voice to make up, or a cloned voice's direction
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// guidance (also as guidance_scale)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    /// a song: the lyrics' language as a code; speech: the language spoken (auto by default)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// this server's model (another: 404)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the engine's own options, {NAME: value} (/internal_api/info lists them)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Map<String, Value>>,
    /// a song: its length; speech: the most to make (also as duration, or max_new_tokens: frames)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    /// also as num_inference_steps
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub steps: Option<i64>,
    /// wav (a song's default: the file), pcm (16-bit mono, 24 kHz), mp3, opus, aac, flac (streamed as made), or url (JSON with its link; needs an output directory)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// how fast it is said, 0.25-4 (OpenAI's), over the whole answer
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0.25, max = 4.0, default = 1.0)]
    pub speed: Option<f64>,
    /// speech: false says the text as written (default: symbols as words, no markdown)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize: Option<bool>,
    /// speech: a built-in voice or a saved one
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// speech: a recording of the voice to clone (base64 or a data: URL)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_audio: Option<String>,
    /// speech: what the recording says
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
    /// speech: a script's speakers, Speaker 1's first - a saved voice's name, a recording, or {ref_audio | voice, ref_text}
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 4)]
    pub speakers: Option<Vec<Value>>,
    /// speakers' older forms (saved voices' names; recordings), folded into speakers
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voices: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_audios: Option<Vec<String>>,
    /// speech: carry on from a speech file made here (its name or url)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continue_from: Option<String>,
    /// a song made from a recording (a cover, a repaint, an extension): base64 or a data: URL
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<String>,
    /// the front door's job id (POST /internal_api/cancel {id} stops it)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// what else the caller sent: the other names a field is taken by, a song's own options as fields of their own
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// What OpenAI's transcriptions take here (JSON only, no multipart form): the recording and how to write it down
#[derive(Serialize, Deserialize, Rpc)]
pub struct AudioTranscriptionsBody {
    /// the recording: WAV, MP3, FLAC, Ogg or M4A as base64 or a data: URL (also as file)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<String>,
    /// the recogniser's id (OpenAI's whisper-1, or none: the one here)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the language spoken: a code or a name (none: detected)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// each word timed (default true; OpenAI's timestamp_granularities ["word"] asks for them too)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub words: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_granularities: Option<Vec<String>>,
    /// into English (also as task: translate)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translate: Option<bool>,
    /// text leading the first window
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// the spoken stretches too, split at pauses at least this many seconds long (the answer's spoken)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_s: Option<f64>,
    /// the engine's own options, {NAME: value}
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Map<String, Value>>,
    /// what else the caller sent (file, task, request_id)
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// A song or speech made here (response_format url): its link and what it was made from (the WAV's own tags)
#[derive(Serialize, Deserialize, Rpc)]
pub struct SoundItem {
    /// the WAV (GET it with the token; byte ranges)
    pub url: String,
    /// a song: its description; speech: the text said
    pub prompt: String,
    /// a song's lyrics ("" none)
    pub lyrics: String,
    /// seconds of sound
    pub seconds: f64,
    /// unix seconds
    pub created: i64,
    /// the settings the file records (model, seed, steps, cfg, took, wh; speech: voice, language, instructions, cloned ...)
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// How a sound was made
#[derive(Serialize, Deserialize, Rpc)]
pub struct SoundRun {
    pub took: f64,
    /// seconds of sound
    pub seconds: f64,
    pub seed: i64,
    pub steps: i64,
    pub cfg: f64,
    pub wh: Option<f64>,
    /// what else the engine reports (a song's score ...)
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// A sound made (response_format url): its link and settings, and how it was made
#[derive(Serialize, Deserialize, Rpc)]
pub struct Sound {
    pub created: i64,
    pub data: Vec<SoundItem>,
    pub nextsycl: SoundRun,
}

/// A stretch or a word of a transcript, timed
#[derive(Serialize, Deserialize, Rpc)]
pub struct Timed {
    /// seconds from the recording's start
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// a word: the model's mean probability of its tokens
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
}

/// A stretch where words are spoken (gap_s: pauses at least that long split them)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Span {
    pub start: f64,
    pub end: f64,
}

/// How a transcript was made
#[derive(Serialize, Deserialize, Rpc)]
pub struct TranscriptRun {
    pub took: f64,
    pub wh: Option<f64>,
    /// seconds of recording
    pub seconds: f64,
}

/// A recording written down
#[derive(Serialize, Deserialize, Rpc)]
pub struct Transcript {
    pub model: String,
    /// the whole transcript
    pub text: String,
    /// the language written down (a code: en), detected or as asked
    pub language: String,
    /// seconds of recording
    pub duration: f64,
    /// stretches timed by the model's timestamp tokens
    pub segments: Vec<Timed>,
    /// each word timed (empty with words: false)
    pub words: Vec<Timed>,
    pub created: i64,
    pub nextsycl: TranscriptRun,
    /// gap_s: the spoken stretches
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spoken: Option<Vec<Span>>,
}

/// A voice to save: a recording sent, or a file made here
#[derive(Serialize, Deserialize, Rpc)]
pub struct VoiceAdd {
    /// lowercase letters, digits, - and _ (a letter first, at most 40)
    pub name: String,
    /// the recording: any format, base64 or a data: URL
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample: Option<String>,
    /// or a WAV made here (its name or url): what it says, its voice's description and language come with it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// what the recording says (else a file's own)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// over a voice of that name
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace: Option<bool>,
}

/// A voice to remove
#[derive(Serialize, Deserialize, Rpc)]
pub struct VoiceRemove {
    pub name: String,
}

/// A voice removed
#[derive(Serialize, Deserialize, Rpc)]
pub struct VoiceRemoved {
    pub removed: String,
}

/// The card: its name, memory, power and temperatures
#[route(get = "/internal_api/gpu", tags = "page")]
fn gpu(s: &AudioServer, _cx: &mut Cx) -> Result<Checked<Gpu>, Fail> {
    Ok(Checked::new(s.gpu_json()))
}

/// Whether the server answers
#[route(get = "/health", tags = "page")]
fn health(_s: &AudioServer, _cx: &mut Cx) -> Result<Health, Fail> {
    Ok(Health { status: "ok".into() })
}

/// The model served, as OpenAI lists models
#[route(get = "/internal_api/v1/models", tags = "openai")]
fn models(s: &AudioServer, _cx: &mut Cx) -> Result<ModelList, Fail> {
    Ok(ModelList::of(&s.model))
}

/// The model and what it takes: its defaults and limits, its voices, its options (while a request runs: the model and busy)
#[route(get = "/internal_api/info", tags = "page")]
fn info(s: &AudioServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut info = s.info();
    crate::idle::stamp(&mut info, s.loaded_at, s.idle);
    Ok(Untyped(info))
}

/// A live conversation with a full-duplex speech model: the request upgraded to a WebSocket of OpenAI Realtime's events (crate::realtime)
#[route(get = "/internal_api/v1/realtime", tags = "openai")]
fn realtime(s: &AudioServer, cx: &mut Cx) -> Result<Sent, Fail> {
    if !crate::http::is_upgrade(&cx.req.head) {
        return Err((404, format!("no route {} {}", cx.req.method, cx.req.path)));
    }
    let conn = cx.s.try_clone().map_err(|e| (500, format!("the connection: {e}")))?;
    s.realtime(conn, &cx.req);
    Ok(Sent::new())
}

/// What the server is doing now (the page polls it): the request running, its phase and how far; live conversations count as busy
#[route(get = "/internal_api/progress", tags = "page")]
fn progress(s: &AudioServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut p = s.progress.lock().unwrap().clone();
    p["waiting"] = json!(s.waiting.load(Ordering::Relaxed));
    // a live conversation is running work (the front door neither stops nor counts it idle)
    let live = s.sessions.load(Ordering::Relaxed);
    p["realtime_sessions"] = json!(live);
    if live > 0 && p["busy"] != true {
        p["busy"] = json!(true);
        p["phase"] = json!("conversation");
    }
    p["request_id"] = json!(s.cancel.current());
    Ok(Untyped(p))
}

/// The songs and speech in the output directory, newest first ({data: [...]}; files deleted since drop out)
#[route(get = "/internal_api/history", tags = "page")]
fn history(s: &AudioServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut h = s.history.lock().unwrap();
    if let Some(d) = &s.out_dir {
        h.retain(|e| e["url"].as_str().and_then(|u| u.rsplit('/').next()).is_none_or(|f| d.join(f).exists()));
    }
    Ok(Untyped(json!({"data": h.iter().collect::<Vec<_>>()})))
}

/// Stops a request: the one named (the front door's job, running or waiting), else the one running (between frames or steps)
#[route(post = "/internal_api/cancel", tags = "page")]
fn cancel(s: &AudioServer, _cx: &mut Cx, req: Given<CancelReq>) -> Result<Cancelled, Fail> {
    let busy = s.progress.lock().unwrap()["busy"] == true;
    let id = req.0["id"].as_str().map(str::to_string);
    let running = s.cancel.request(id.as_deref(), busy);
    Ok(Cancelled { cancelled: running, id })
}

/// A song or speech made here, by the name its answer's link ends in; byte ranges for seeking
#[route(get = "/internal_api/files/{name}", tags = "files", produces = "audio/wav", ranges = true)]
fn file(s: &AudioServer, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    s.file(&mut cx.s, &req.name, &cx.req.head, &cx.cors);
    Ok(Sent::new())
}

/// The saved voices ({data: [...]}: the library beside the output directory)
#[route(get = "/internal_api/voices", tags = "voices")]
fn voices(s: &AudioServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    Ok(Untyped(json!({"data": s.voices().map(|l| l.list()).unwrap_or_default()})))
}

/// A saved voice's sample (its name, with or without .wav)
#[route(get = "/internal_api/voices/{name}", tags = "voices", produces = "audio/wav")]
fn voice_sample(s: &AudioServer, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    let name = req.name.trim_end_matches(".wav");
    let b = s.voices().and_then(|l| l.sample_path(name)).and_then(|p| std::fs::read(p).ok()).ok_or_else(|| (404, format!("no saved voice {name}")))?;
    cx.bytes(200, "audio/wav", &b, "Cache-Control: no-cache\r\n");
    Ok(Sent::new())
}

/// Saves a voice: a recording sent (sample) or a file made here (file), what it says, its description and language
#[route(post = "/internal_api/voices/add", tags = "voices")]
fn voice_add(s: &AudioServer, cx: &mut Cx, req: Given<VoiceAdd>) -> Result<Untyped, Fail> {
    s.voice_op(&cx.req.path, &req.0).map(Untyped).map_err(|m| (400, m))
}

/// Removes a saved voice
#[route(post = "/internal_api/voices/remove", tags = "voices")]
fn voice_remove(s: &AudioServer, cx: &mut Cx, req: Given<VoiceRemove>) -> Result<Checked<VoiceRemoved>, Fail> {
    s.voice_op(&cx.req.path, &req.0).map(Checked::new).map_err(|m| (400, m))
}

/// An answer that is JSON or a WAV (response_format wav), written here, then the server ends if it should
fn json_or_wav(s: &AudioServer, cx: &mut Cx, r: Result<(Option<Value>, Vec<u8>), Fail>) -> Result<Sent<Untyped>, Fail> {
    match r {
        Ok((Some(v), _)) => cx.json(200, &v),
        Ok((None, wav)) => cx.bytes(200, "audio/wav", &wav, ""),
        Err((code, m)) => cx.json(code, &err(m)),
    }
    s.maybe_retire();
    Ok(Sent::new())
}

/// Speech editing (an engine that edits: zonos3-mini): the recording with the words the target changes said anew in its voice - JSON with its link and the regions, or (response_format wav) the file
#[route(post = "/internal_api/audio/edit", tags = "internal", produces = "application/json, audio/wav")]
fn edit(s: &AudioServer, cx: &mut Cx, req: Given<AudioEditReq>) -> Result<Sent<Untyped>, Fail> {
    let base = cx.base();
    let r = s.edit_speech(&req.0, &base);
    json_or_wav(s, cx, r)
}

/// A recording's voice and background (a voice isolator): JSON with the files' links (url, the default), or the voice's float WAV (wav); rate resamples the answer; lookahead_ms 0, 20 or 40 (a streaming model's)
#[route(post = "/internal_api/audio/isolate", tags = "internal", produces = "application/json, audio/wav")]
fn isolate(s: &AudioServer, cx: &mut Cx, req: Given<AudioIsolateReq>) -> Result<Sent<Untyped>, Fail> {
    let base = cx.base();
    let r = s.isolate_voice(&req.0, &base);
    json_or_wav(s, cx, r)
}

/// A recording re-spoken in another voice (a voice converter: cosyvoice3-vc): JSON with the file's link (url, the default), or the float WAV (wav); the voice is a recording (target) or a saved voice (voice); rate resamples the answer
#[route(post = "/internal_api/audio/styletransfer", tags = "internal", produces = "application/json, audio/wav")]
fn styletransfer(s: &AudioServer, cx: &mut Cx, req: Given<AudioStyletransferReq>) -> Result<Sent<Untyped>, Fail> {
    let base = cx.base();
    let r = s.style_transfer(&req.0, &base);
    json_or_wav(s, cx, r)
}

/// A recording written down (a recogniser: whisper): the text, its language, timed segments and words (JSON only, no multipart form)
#[route(post = "/internal_api/v1/audio/transcriptions", tags = "openai")]
fn transcriptions(s: &AudioServer, cx: &mut Cx, req: Given<AudioTranscriptionsBody>) -> Result<Sent<Transcript>, Fail> {
    match s.transcribe(&req.0) {
        Ok(v) => cx.json(200, &v),
        Err((code, m)) => cx.json(code, &err(m)),
    }
    s.maybe_retire();
    Ok(Sent::new())
}

/// A song or speech (OpenAI's speech request and ours): wav (a song's file), url (JSON with its link), or OpenAI's formats sent as the sound is made (chunked); input as a list: said in turn as one stream; stream_format sse: speech.audio.delta events
#[route(post = "/internal_api/v1/audio/speech", tags = "openai",
        produces = "application/json, audio/wav, audio/mpeg, audio/ogg, audio/aac, audio/flac, audio/L16, text/event-stream")]
fn speech(s: &AudioServer, cx: &mut Cx, req: Given<AudioSpeechBody>) -> Result<Sent<Sound>, Fail> {
    let body = req.0;
    let base = cx.base();
    let plan = match streamed(&body) {
        Ok(p) => p,
        Err(m) => {
            cx.json(400, &err(m));
            return Ok(Sent::new());
        }
    };
    match plan {
        Some(plan) => {
            let Cx { s: conn, cors, .. } = cx;
            let mut out = Out::new(conn, plan.how, cors, plan.speed, plan.rate);
            // one voice over the parts: a seed they share
            let mut part = body.clone();
            if !part["seed"].is_u64() {
                part["seed"] = json!(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 % 1_000_000).unwrap_or(7));
            }
            let mut r = Ok((None, Vec::new()));
            for (i, text) in plan.parts.iter().enumerate() {
                // the parts as one stream: a pause between them
                if i > 0 && out.silence(plan.gap).is_err() {
                    return Ok(Sent::new());
                }
                part["input"] = json!(text);
                r = s.generate(&part, &base, Some(&mut out));
                if r.is_err() {
                    break;
                }
            }
            out.finish(r);
        }
        None => match s.generate(&body, &base, None) {
            Ok((Some(v), _)) => cx.json(200, &v),
            Ok((None, wav)) => cx.bytes(200, "audio/wav", &wav, ""),
            Err((code, m)) => cx.json(code, &err(m)),
        },
    }
    s.maybe_retire();
    Ok(Sent::new())
}

routes![sync AudioServer, Cx, Fail; gpu, health, models, info, realtime, progress, history, cancel, file, voices, voice_sample, voice_add, voice_remove,
        edit, isolate, styletransfer, transcriptions, speech];

/// The table, made once
pub fn table() -> &'static [rpcgen::SyncRoute<AudioServer, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<AudioServer, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (the page's client, the document)
pub fn infos() -> Vec<rpcgen::RouteInfo> {
    crate::page::infos(table())
}

/// An error in OpenAI's shape (what the routes answer)
pub(super) fn fail(m: String) -> Value {
    err(m)
}
